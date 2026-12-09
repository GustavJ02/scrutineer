"""Per-question scoring.

Verdict: every predicted verdict (all four values) is compared with ``expected_verdict(gold)``; a format error or
API error counts as wrong. Rule ids: strict = exact match; lenient also accepts a cited id exactly one level
above a gold id (citing ``T 11.8`` for gold ``T 11.8.3`` is ok, ``T 11`` is not). Retrieval is scored twice:
standalone retriever recall@k on the raw question (same for every setup) and trajectory recall (gold ids whose
text the agent actually saw). Every recall and precision is undefined (None / absent) for a question without gold rule ids
(allowed only for not_specified) and is then excluded from averages rather than scored 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..agents.answer import Answer
from ..agents.systems import RunResult
from ..llm.base import Pricing
from ..rulebook.ids import parent_id
from ..verdicts import Verdict, expected_verdict
from .benchmark import Question
from .normalize import contains_match, exact_match

STATIC_KS = (5, 10, 20)


def score_verdict(pred: Verdict | None, gold: str | None, *, failed: bool = False) -> bool:
    """True iff the prediction equals the expected verdict. ``gold is None`` (tier 1) expects not_applicable;
    a missing prediction (format/API failure) is wrong."""
    return (not failed) and pred is not None and pred == expected_verdict(gold)


def id_match(cited: list[str], gold: list[str]) -> dict[str, float | None]:
    c, g = set(cited), set(gold)
    if not g:  # no reference rules (not_specified with empty gold): nothing to match against, all undefined
        return {"strict_precision": None, "strict_recall": None, "lenient_precision": None, "lenient_recall": None}
    gold_parents = {parent_id(x) for x in g}
    strict_hit_c = c & g
    len_hit_c = {x for x in c if x in g or x in gold_parents}
    len_hit_g = {x for x in g if x in c or parent_id(x) in c}
    return {
        "strict_precision": len(strict_hit_c) / len(c) if c else None,
        "strict_recall": len(strict_hit_c) / len(g) if g else None,
        "lenient_precision": len(len_hit_c) / len(c) if c else None,
        "lenient_recall": len(len_hit_g) / len(g) if g else None,
    }


@dataclass
class Score:
    id: str
    tier: int
    repeat: int
    failed: bool  # no usable answer (format error, refusal or API error)
    format_error: bool
    api_error: bool
    stop: str
    step_limit_forced: bool
    verdict_pred: str | None
    verdict_gold: str
    verdict_correct: bool
    cited: list[str]
    has_citation: bool
    n_hallucinated_ids: int
    split: str | None = None  # dev | test, from the question
    strict_precision: float | None = None
    strict_recall: float | None = None
    lenient_precision: float | None = None
    lenient_recall: float | None = None
    static_recall: dict[str, float] = field(default_factory=dict)
    trajectory_recall: float | None = None
    n_retrieved: int = 0
    em: bool | None = None
    contains: bool | None = None
    input_tokens: int = 0
    output_tokens: int = 0  # includes thinking tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    llm_calls: int = 0
    tool_rounds: int = 0
    invalid_submits: int = 0  # submissions rejected as invalid, summed over every agent of the setup
    latency_s: float = 0.0
    llm_latency_s: float = 0.0  # summed over LLM calls; exceeds wall time when agents run concurrently
    cost_usd: float = 0.0
    models: list[str] = field(default_factory=list)
    # tokens per agent (agent | verifier | revision); they sum to input_tokens / output_tokens
    agent_input_tokens: int = 0
    agent_output_tokens: int = 0
    verifier_input_tokens: int = 0
    verifier_output_tokens: int = 0
    revision_input_tokens: int = 0
    revision_output_tokens: int = 0
    router_input_tokens: int = 0
    router_output_tokens: int = 0
    specialist_input_tokens: int = 0  # summed over the specialists
    specialist_output_tokens: int = 0
    merger_input_tokens: int = 0
    merger_output_tokens: int = 0
    # single_verifier only (None for other setups): what the verifier decided and how the answer moved
    verifier_decision: str | None = None  # accept | reject | error | skipped
    verifier_reason: str | None = None
    revision_attempted: bool | None = None
    revision_failed: bool | None = None
    verdict_initial: str | None = None
    verdict_changed: bool | None = None
    initial_verdict_correct: bool | None = None
    initial_em: bool | None = None
    initial_strict_precision: float | None = None
    initial_strict_recall: float | None = None
    initial_lenient_precision: float | None = None
    initial_lenient_recall: float | None = None
    # single_orchestrator only (None for other setups)
    parts_selected: list[str] | None = None
    n_parts: int | None = None
    routing_recall: float | None = None  # share of the gold rules' parts that were routed to; None without gold
    routing_all_gold_parts: bool | None = None
    routing_failed: bool | None = None
    routing_truncated: bool | None = None
    n_specialists_failed: int | None = None
    n_specialists_no_relevant: int | None = None  # answered with relevant_rules_found = false (routing precision)
    retrieval_overlap_share: float | None = None  # share of retrieved rules that >1 specialist retrieved (>=2 specialists)
    redundant_retrieval_share: float | None = None  # share of all rule retrievals that repeated another specialist's
    # single_self_consistency only (None for other setups)
    sc_samples: int | None = None  # k
    sc_failed_samples: int | None = None  # samples without a usable answer (they do not vote)
    sc_tie: bool | None = None  # a verdict or short-answer vote was tied (the earliest tied sample was taken)
    sc_agreement: float | None = None  # share of voting samples on the winning vote key (verdict, or short answer)
    sc_verdict_agreement: float | None = None  # share of voting samples with the winning verdict
    sc_unanimous: bool | None = None  # all k samples answered and agreed on the vote key
    own_part_shares: list[float] | None = None  # per specialist with citations: share of cited rules in its own part
    specialists_wall_s: float | None = None  # wall-clock time of the specialist phase
    specialists_sum_s: float | None = None  # sum of the specialists' own times (a sequential run's duration)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _score_verification(s: Score, q: Question, v: dict[str, Any]) -> None:
    """Fill the verifier fields: the first answer is scored with the same scorer as the final one."""
    s.verifier_decision, s.verifier_reason = v["decision"], v["reason"]
    s.revision_attempted, s.revision_failed = v["revision_attempted"], v["revision_failed"]
    s.verdict_changed = bool(v["verdict_changed"])
    raw = v["initial_answer"]
    init = Answer(Verdict(raw["verdict"]), raw["answer"], raw["cited_rule_ids"], raw.get("short_answer", "")) if raw else None
    s.verdict_initial = init.verdict.value if init and init.verdict else None
    s.initial_verdict_correct = score_verdict(init.verdict if init else None, q.gold_verdict, failed=init is None)
    for k, val in id_match(init.cited_rule_ids if init else [], q.gold_rule_ids).items():
        setattr(s, f"initial_{k}", val)
    if q.tier == 1:
        s.initial_em = init is not None and exact_match(init.short_answer, q.gold_answer, q.accepted_answers)


def _score_orchestration(s: Score, q: Question, o: dict[str, Any]) -> None:
    """Routing metrics. The gold parts are the parts of the gold rule ids; routing recall is undefined (None) for a
    question without gold rules. Cross-references mean a missed part can still be reached by a specialist's
    get_rule/follow_refs, so routing recall is a diagnostic, not a hard ceiling."""
    r = o["routing"]
    s.parts_selected, s.n_parts = list(r["parts"]), len(r["parts"])
    s.routing_failed, s.routing_truncated = bool(r["routing_failed"]), bool(r["routing_truncated"])
    s.n_specialists_failed = len(o["specialists_failed"])
    s.n_specialists_no_relevant = len(o.get("specialists_no_relevant", []))
    s.retrieval_overlap_share, s.redundant_retrieval_share = o["overlap"]["share"], o["overlap"]["redundant_share"]
    s.specialists_wall_s, s.specialists_sum_s = o["timing"]["specialists_wall_s"], o["timing"]["specialists_sum_s"]
    s.own_part_shares = [v["own_part_share"] for v in o["specialists"].values() if v.get("own_part_share") is not None]
    gold_parts = {g.split(" ")[0] for g in q.gold_rule_ids}
    if gold_parts:
        hit = gold_parts & set(r["parts"])
        s.routing_recall = len(hit) / len(gold_parts)
        s.routing_all_gold_parts = hit == gold_parts


def _score_consistency(s: Score, c: dict[str, Any]) -> None:
    s.sc_samples, s.sc_failed_samples = c["k"], len(c["failed_samples"])
    s.sc_tie, s.sc_unanimous = bool(c["tie"]), bool(c["unanimous"])
    s.sc_agreement, s.sc_verdict_agreement = c["agreement"], c["verdict_agreement"]  # None when no sample voted


def score_run(
    q: Question,
    result: RunResult,
    *,
    repeat: int,
    wall_s: float,
    pricing: Pricing,
    known_rule_ids: set[str],
    static_recall: dict[int, float],
) -> Score:
    run = result.run
    ans = run.answer
    api_error = run.error is not None
    failed = ans is None
    cited = ans.cited_rule_ids if ans else []
    s = Score(
        id=q.id, tier=q.tier, repeat=repeat, failed=failed, format_error=run.format_error and not api_error,
        api_error=api_error, stop=run.stop, step_limit_forced=run.step_limit_forced,
        verdict_pred=ans.verdict.value if ans and ans.verdict else None,
        verdict_gold=expected_verdict(q.gold_verdict).value,
        verdict_correct=score_verdict(ans.verdict if ans else None, q.gold_verdict, failed=failed),
        cited=cited, has_citation=bool(cited), n_hallucinated_ids=sum(1 for c in cited if c not in known_rule_ids),
        static_recall={str(k): v for k, v in static_recall.items()},
        n_retrieved=len(result.retrieved_ids),
        input_tokens=run.usage.input_tokens, output_tokens=run.usage.output_tokens,
        cache_read_tokens=run.usage.cache_read_tokens, cache_write_tokens=run.usage.cache_write_tokens,
        llm_calls=run.n_calls, tool_rounds=run.tool_rounds, invalid_submits=run.invalid_submits, latency_s=wall_s, llm_latency_s=run.llm_latency_s,
        cost_usd=run.usage.cost_usd(pricing), models=sorted(set(run.models)),
    )
    s.split = q.effective_split
    for k, v in id_match(cited, q.gold_rule_ids).items():
        setattr(s, k, v)
    for name, u in (result.agent_usage or {"agent": run.usage}).items():
        group = "specialist" if name.startswith("specialist") else name  # specialist:T, specialist:EV, ...
        setattr(s, f"{group}_input_tokens", getattr(s, f"{group}_input_tokens") + u.input_tokens)
        setattr(s, f"{group}_output_tokens", getattr(s, f"{group}_output_tokens") + u.output_tokens)
    if result.verification is not None:
        _score_verification(s, q, result.verification)
    if result.orchestration is not None:
        _score_orchestration(s, q, result.orchestration)
    if result.consistency is not None:
        _score_consistency(s, result.consistency)
    if result.has_retrieval and q.gold_rule_ids:  # undefined without gold rules
        s.trajectory_recall = len(set(result.retrieved_ids) & set(q.gold_rule_ids)) / len(q.gold_rule_ids)
    if q.tier == 1:
        # Primary: exact match of the normalised short_answer against the gold or any accepted answer. Secondary: the gold value appears in either field.
        s.em = ans is not None and exact_match(ans.short_answer, q.gold_answer, q.accepted_answers)
        s.contains = ans is not None and (contains_match(ans.short_answer, q.gold_answer, q.accepted_answers)
                                    or contains_match(ans.answer, q.gold_answer, q.accepted_answers))
    return s
