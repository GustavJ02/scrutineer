"""Setups. A system config (``configs/systems/*.yaml``) names a ``type`` registered here, a prompt file and its
parameters. New models and new parameterisations of an existing type need only a config file."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..llm.base import LLM, AssistantMessage, Message, ToolResult, Usage, UserMessage
from ..retrieval.index import RuleIndex
from ..retrieval.tools import RuleTools
from ..verdicts import DEFINITIONS, Verdict, prompt_block
from .answer import Answer
from .loop import AgentRun, Channel, run_agent
from .review import SUBMIT_REVIEW, Review, parse_review, review_from_text


class SystemConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: str  # closed_book | single | single_verifier | single_orchestrator | single_self_consistency
    prompt: str  # file in agents/prompts/
    max_steps: int = 12
    tools: list[str] = []
    # single_verifier only
    verifier_prompt: str | None = None
    verifier_max_steps: int = 8
    verifier_tools: list[str] = ["get_rule", "follow_refs"]  # never search_rules
    revision_max_steps: int = 8
    max_pool_rules: int = 25  # cap on rule texts handed to the verifier (or the merger) up front
    # single_orchestrator only (``prompt`` is then the specialist prompt template)
    orchestrator_prompt: str | None = None  # the router
    merger_prompt: str | None = None
    max_parts: int = 4  # a router choosing more is truncated (and flagged)
    router_max_steps: int = 1
    merger_max_steps: int = 1
    skip_merge_when_single: bool = False  # with one specialist answer, use it as is (no merger call)
    parallel_specialists: bool = True  # run the specialists of one question concurrently (threads)
    # single_self_consistency only: k independent runs of the single agent, majority vote
    samples: int = 3
    parallel_samples: bool = True  # run the k samples of one question concurrently (threads)


def load_prompt(name: str, extra: dict[str, str] | None = None) -> str:
    """A prompt file with the shared verdict definitions (and any ``extra`` placeholders) filled in."""
    text = resources.files("scrutineer.agents.prompts").joinpath(name).read_text()
    text = text.replace("{{VERDICTS}}", prompt_block()).replace("{{NOT_SPECIFIED}}", DEFINITIONS[Verdict.NOT_SPECIFIED])
    for key, value in (extra or {}).items():
        text = text.replace("{{" + key + "}}", value)
    return text


def parts_overview(index: RuleIndex) -> tuple[str, dict[str, str]]:
    """The router's map of the rulebook (part titles and their chapters), read from the DB, and the part titles."""
    titles = {r[0]: r[1] for r in index.q("SELECT id, title FROM nodes WHERE kind='part' ORDER BY ord")}
    lines = []
    for part in ("A", "T", "CV", "EV", "IN", "S", "D"):
        chapters = "; ".join(f"{cid} {t}" for cid, t in index.q(
            "SELECT id, title FROM nodes WHERE kind='chapter' AND part=? ORDER BY ord", (part,)))
        lines.append(f"- {part}: {titles.get(part, '')}. Chapters: {chapters}")
    return "\n".join(lines), titles


def format_question(question: str, scenario: str | None) -> str:
    return f"Question: {question}" + (f"\n\nScenario: {scenario}" if scenario else "")


@dataclass
class RunResult:
    run: AgentRun  # for single_verifier: the combined view (final answer, all steps, summed usage)
    retrieved_ids: list[str]  # rule ids whose text was returned to the answering agent (incl. its revision)
    tool_log: list[dict[str, Any]]
    has_retrieval: bool = False
    verification: dict[str, Any] | None = None  # single_verifier: decision, reason, initial answer, ...
    agent_usage: dict[str, Usage] | None = None  # tokens per agent: agent | verifier | revision, or router | specialist:<P> | merger
    orchestration: dict[str, Any] | None = None  # single_orchestrator: routing, specialist reports, merge info
    consistency: dict[str, Any] | None = None  # single_self_consistency: all samples, the vote, ties, agreement
    agent_runs: dict[str, AgentRun] | None = None  # every agent's own run (conversation included), for the run directory


def usage_dict(u: Usage) -> dict[str, int]:
    return {"input": u.input_tokens, "output": u.output_tokens, "cache_read": u.cache_read_tokens,
            "cache_write": u.cache_write_tokens}


def build_review_prompt(question: str, scenario: str | None, ans: Answer, pool: str, missing: list[str],
                        sections: list[str]) -> str:
    cited = ", ".join(ans.cited_rule_ids) or "(none)"
    parts = [format_question(question, scenario), "", "Submitted answer:", f"- verdict: {ans.verdict.value if ans.verdict else '(none)'}",
             f"- answer: {ans.answer}", f"- short_answer: {ans.short_answer or '(empty)'}", f"- cited_rule_ids: {cited}", ""]
    if pool:
        parts += ["Rule text (the cited rules first, then the rules they cross-reference):", "", pool]
    else:
        parts += ["The answer cites no rule, so no rule text is attached; read what you need with the tools."]
    if missing:
        parts += ["", f"Cited ids that do not exist in the rulebook: {', '.join(missing)}"]
    if sections:
        parts += ["", f"Cited ids that are sections or chapters, not single rules (read them with get_rule): "
                      f"{', '.join(sections)}"]
    return "\n".join(parts)


def review_pool(tools: RuleTools, cited: list[str], cap: int) -> tuple[str, list[str], list[str], list[str]]:
    """Rendered text of the cited rules plus the rules they cross-reference.

    Returns (text, ids shown, cited ids that do not exist, cited ids that are sections or chapters)."""
    shown: list[str] = []
    missing: list[str] = []
    sections: list[str] = []
    refs: list[str] = []
    for cid in cited:
        node = tools._node(cid)
        if node is None:
            missing.append(cid)
        elif node[0] != "rule":
            sections.append(cid)
        else:
            shown.append(cid)
            for (dst,) in tools.index.q("SELECT dst FROM edges WHERE src=? AND resolved=1", (cid,)):
                n = tools._node(dst)
                if n and n[0] == "rule" and dst not in shown and dst not in refs:
                    refs.append(dst)
    ids = (shown + [r for r in refs if r not in shown])[:cap]
    text = "\n\n".join(tools._render_rule(i) for i in ids)
    if len(shown) + len(refs) > cap:
        text += f"\n\n[rule text capped at {cap} rules; read others with get_rule]"
    return text, ids, missing, sections


def resume_messages(prior: list[Message], feedback: str) -> list[Message]:
    """The conversation to continue after the answer was rejected. Every tool call of the last assistant turn
    needs a result: the submit_answer call gets the feedback, any other call an error result. If the answer came
    from the text fallback there is no pending submit call, so the feedback is a plain user message."""
    msgs = list(prior)
    last = msgs[-1] if msgs else None
    if isinstance(last, AssistantMessage) and last.tool_calls:
        for c in last.tool_calls:
            if c.name == "submit_answer":
                msgs.append(ToolResult(c.id, c.name, feedback))
            else:
                msgs.append(ToolResult(c.id, c.name, "Not executed: you submitted an answer in the same turn.", True))
    else:
        msgs.append(UserMessage(feedback))
    return msgs


REVISION_FEEDBACK = (
    "A reviewer checked your answer against the rule text and rejected it.\n"
    "Reason: {reason}\n\n"
    "Reconsider with the rulebook (your tools are still available). Then call submit_answer once more with your "
    "final answer. Change it if the reviewer is right; if you are confident the original is correct, submit it "
    "again and say in the answer why. This is your only chance to revise."
)


class System:
    def __init__(self, cfg: SystemConfig, llm: LLM, index: RuleIndex | None, *, debug_force_reject: str | None = None) -> None:
        self.cfg, self.llm, self.index = cfg, llm, index
        self.prompt = load_prompt(cfg.prompt)
        self.verifier_prompt = load_prompt(cfg.verifier_prompt) if cfg.verifier_prompt else None
        if cfg.type == "single_verifier" and not self.verifier_prompt:
            raise ValueError("system 'single_verifier' needs verifier_prompt")
        if "search_rules" in cfg.verifier_tools:
            raise ValueError("the verifier must not have search_rules")
        if cfg.type == "single_self_consistency" and cfg.samples < 1:
            raise ValueError("system 'single_self_consistency' needs samples >= 1")
        self.debug_force_reject = debug_force_reject  # debugging aid for scripts/ask.py only, never set by configs
        self.router_prompt: str | None = None
        self.merger_prompt: str | None = None
        self.part_titles: dict[str, str] = {}
        if cfg.type == "single_orchestrator":
            if not (cfg.orchestrator_prompt and cfg.merger_prompt):
                raise ValueError("system 'single_orchestrator' needs orchestrator_prompt and merger_prompt")
            if index is None:
                raise ValueError("system 'single_orchestrator' needs a rule index")
            overview, self.part_titles = parts_overview(index)
            self.router_prompt = load_prompt(cfg.orchestrator_prompt, {"PARTS": overview, "MAX_PARTS": str(cfg.max_parts)})
            self.merger_prompt = load_prompt(cfg.merger_prompt)

    @property
    def extra_prompts(self) -> dict[str, str]:
        """Rendered prompts other than the main one (they go into the run's config hash)."""
        return {k: v for k, v in (("verifier", self.verifier_prompt), ("router", self.router_prompt),
                                  ("merger", self.merger_prompt)) if v}

    def specialist_prompt(self, part: str) -> str:
        return self.prompt.replace("{{PART}}", part).replace("{{PART_TITLE}}", self.part_titles.get(part, part))

    def answer(self, question: str, scenario: str | None) -> RunResult:
        if self.cfg.type == "closed_book":
            run = run_agent(self.llm, self.prompt, format_question(question, scenario), None, self.cfg.max_steps)
            return RunResult(run, [], [], False, agent_runs={"agent": run})
        if self.cfg.type == "single_orchestrator":
            from .orchestrator import run_orchestrator

            return run_orchestrator(self, question, scenario)
        if self.cfg.type == "single_self_consistency":
            from .consistency import run_self_consistency

            if self.index is None:
                raise ValueError("system 'single_self_consistency' needs a rule index")
            return run_self_consistency(self, question, scenario)
        if self.cfg.type not in ("single", "single_verifier"):
            raise NotImplementedError(f"system type {self.cfg.type!r}")
        if self.index is None:
            raise ValueError(f"system {self.cfg.type!r} needs a rule index")
        tools = RuleTools(self.index, tuple(self.cfg.tools or ("search_rules", "get_rule", "follow_refs")))
        run = run_agent(self.llm, self.prompt, format_question(question, scenario), tools, self.cfg.max_steps)
        if self.cfg.type == "single":
            return RunResult(run, list(tools.seen), [vars(e) for e in tools.log], True, agent_runs={"agent": run})
        return self._verify(question, scenario, run, tools)

    # -- single_verifier ---------------------------------------------------------------------------
    def _verify(self, question: str, scenario: str | None, first: AgentRun, tools: RuleTools) -> RunResult:
        initial: Answer | None = first.answer
        v: dict[str, Any] = {
            "decision": "skipped", "reason": None, "initial_answer": dataclasses.asdict(initial) if initial else None,
            "initial_stop": first.stop, "revision_attempted": False, "revision_failed": False,
            "verdict_changed": False, "pool_ids": [], "missing_cited_ids": [], "section_cited_ids": [],
            "verifier_seen": [], "verifier_tool_log": [], "verifier_stop": None, "verifier_step_limit_forced": False,
        }
        usage = {"agent": first.usage, "verifier": Usage(), "revision": Usage()}
        verifier_run: AgentRun | None = None
        revision_run: AgentRun | None = None
        final = first

        if initial is not None:
            vtools = RuleTools(self.index, tuple(self.cfg.verifier_tools))  # type: ignore[arg-type]
            pool, ids, missing, sections = review_pool(vtools, initial.cited_rule_ids, self.cfg.max_pool_rules)
            vtools._mark_seen(ids)
            v.update(pool_ids=ids, missing_cited_ids=missing, section_cited_ids=sections)
            review: Review | None
            if self.debug_force_reject is not None:
                review, v["decision_forced"] = Review("reject", self.debug_force_reject), True
            else:
                channel = Channel(SUBMIT_REVIEW, parse_review, review_from_text,
                                  "Please submit your review now by calling submit_review.")
                verifier_run = run_agent(
                    self.llm, self.verifier_prompt or "",
                    build_review_prompt(question, scenario, initial, pool, missing, sections),
                    vtools, self.cfg.verifier_max_steps, channel=channel, agent="verifier",
                )
                usage["verifier"] = verifier_run.usage
                v.update(verifier_stop=verifier_run.stop, verifier_seen=list(vtools.seen),
                         verifier_tool_log=[vars(e) for e in vtools.log],
                         verifier_step_limit_forced=verifier_run.step_limit_forced)
                review = verifier_run.answer
                if review is None:
                    v.update(decision="error", reason=verifier_run.error or f"no valid review ({verifier_run.stop})")
            if review is not None:
                v.update(decision=review.decision, reason=review.reason)
                if review.decision == "reject":
                    v["revision_attempted"] = True
                    feedback = REVISION_FEEDBACK.format(reason=review.reason)
                    revision_run = run_agent(
                        self.llm, self.prompt, "", tools, self.cfg.revision_max_steps,
                        initial_messages=resume_messages(first.messages, feedback), agent="revision",
                    )
                    usage["revision"] = revision_run.usage
                    if revision_run.answer is not None:
                        final = revision_run
                        v["verdict_changed"] = revision_run.answer.verdict != initial.verdict
                    else:
                        v["revision_failed"] = True  # keep the original answer
        runs = [r for r in (first, verifier_run, revision_run) if r is not None]
        combined = AgentRun(
            answer=final.answer, format_error=final.format_error and final.answer is None, error=final.error,
            stop=final.stop if final.answer is not None or final is first else first.stop,
            steps=[st for r in runs for st in r.steps], system=self.prompt, messages=final.messages,
            llm_latency_s=sum(r.llm_latency_s for r in runs), models=[m for r in runs for m in r.models],
            step_limit_forced=first.step_limit_forced or bool(revision_run and revision_run.step_limit_forced),
            tool_rounds=first.tool_rounds + (revision_run.tool_rounds if revision_run else 0),
            invalid_submits=sum(r.invalid_submits for r in runs),  # every agent that ran: agent, verifier, revision
        )
        total = Usage()
        for u in usage.values():
            total.add(u)
        combined.usage = total
        log = [vars(e) for e in tools.log]
        every = {"agent": first, "verifier": verifier_run, "revision": revision_run}
        return RunResult(combined, list(tools.seen), log, True, v, usage,
                         agent_runs={k: r for k, r in every.items() if r is not None})
