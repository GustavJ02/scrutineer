"""Prompt freeze: the rendered prompts (and the tool schemas the models see) are fixed before the test split is run.

The prompts, the verdict definitions and the answer schemas were tuned while the seed (dev) questions were being looked
at. Before the test split is run they are *frozen*: ``scripts/freeze_prompts.py`` renders every prompt exactly as a run would
send it, hashes each one and the whole set, and records that together with the git commit in ``configs/prompt_freeze.json``.
The runner then refuses to run any experiment that includes test-split questions unless the prompts it would send match the
frozen ones; ``--allow-unfrozen`` overrides that, and the override is logged in the run's ``config.resolved.json`` and
shown by the report.

What is hashed, in two layers:
  * the global hash: every prompt file rendered with the default configs (the router with the real parts overview, the
    specialist once per part), plus the tool specs (answer, review, routing and retrieval tools): any change anywhere in them
    changes it, whichever setup a run uses;
  * the run's own prompts: what this particular run would send, checked against the frozen hash of the same prompt. This also
    catches an experiment that overrides something prompt-relevant (for example ``max_parts``, which is in the router prompt).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .agents.answer import SUBMIT_ANSWER, SUBMIT_SPECIALIST_ANSWER
from .agents.review import SUBMIT_REVIEW
from .agents.routing import PART_ORDER, SUBMIT_ROUTING
from .agents.systems import System, SystemConfig, load_prompt, parts_overview
from .config import CONFIGS, ROOT, load_named
from .llm.base import ToolSpec
from .retrieval.tools import TOOLS, RuleTools

FREEZE_PATH = CONFIGS / "prompt_freeze.json"
# Files whose content decides what a prompt or a tool schema looks like (an uncommitted change here means the recorded
# commit does not contain what was frozen).
SOURCES = ("src/scrutineer/agents/prompts", "src/scrutineer/verdicts.py", "src/scrutineer/agents/answer.py",
           "src/scrutineer/agents/review.py", "src/scrutineer/agents/routing.py", "src/scrutineer/agents/systems.py",
           "src/scrutineer/retrieval/tools.py")


class PromptsNotFrozen(RuntimeError):
    pass


class _Rules:
    """Just enough of an index to render the router's parts overview: reads the rule DB directly (no embeddings)."""

    def __init__(self, con: sqlite3.Connection) -> None:
        self.con = con

    def q(self, sql: str, params: tuple[object, ...] = ()) -> list[tuple[Any, ...]]:
        return self.con.execute(sql, params).fetchall()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _spec_json(sp: ToolSpec) -> str:
    return json.dumps({"name": sp.name, "description": sp.description, "parameters": sp.parameters, "strict": sp.strict}, sort_keys=True)


def prompt_key(file: str, part: str | None = None) -> str:
    stem = Path(file).stem
    return f"{stem}:{part}" if part else stem


def render_all(source: Any) -> tuple[dict[str, str], dict[str, str]]:
    """(prompts, tools) exactly as the default configs would send them. ``source`` offers ``q(sql, params)`` (a RuleIndex or a
    ``_Rules``): the router prompt contains the parts overview from the rule DB."""
    single = SystemConfig(**load_named("systems", "single"))
    verifier = SystemConfig(**load_named("systems", "single_verifier"))
    orch = SystemConfig(**load_named("systems", "single_orchestrator"))
    closed = SystemConfig(**load_named("systems", "closed_book"))
    overview, titles = parts_overview(source)
    prompts = {
        prompt_key(closed.prompt): load_prompt(closed.prompt),
        prompt_key(single.prompt): load_prompt(single.prompt),
        prompt_key(verifier.verifier_prompt or ""): load_prompt(verifier.verifier_prompt or ""),
        prompt_key(orch.orchestrator_prompt or ""): load_prompt(orch.orchestrator_prompt or "", {"PARTS": overview, "MAX_PARTS": str(orch.max_parts)}),
        prompt_key(orch.merger_prompt or ""): load_prompt(orch.merger_prompt or ""),
    }
    template = load_prompt(orch.prompt)
    for part in PART_ORDER:
        prompts[prompt_key(orch.prompt, part)] = template.replace("{{PART}}", part).replace("{{PART_TITLE}}", titles.get(part, part))
    tools = {"submit_answer": _spec_json(SUBMIT_ANSWER), "submit_answer:specialist": _spec_json(SUBMIT_SPECIALIST_ANSWER),
             "submit_review": _spec_json(SUBMIT_REVIEW), "submit_routing": _spec_json(SUBMIT_ROUTING)}
    for name, sp in TOOLS.items():
        tools[name] = _spec_json(sp)
    for part in PART_ORDER:
        tools[f"search_rules:restricted:{part}"] = _spec_json(next(s for s in RuleTools(source, part=part).specs() if s.name == "search_rules"))
    return prompts, tools


def compute(source: Any) -> dict[str, Any]:
    prompts, tools = render_all(source)
    p, t = {k: sha(v) for k, v in sorted(prompts.items())}, {k: sha(v) for k, v in sorted(tools.items())}
    return {"frozen_hash": sha(json.dumps({"prompts": p, "tools": t}, sort_keys=True)), "prompts": p, "tools": t}


def used_prompts(system: System) -> dict[str, str]:
    """The prompts this system would actually send, by the same keys as the frozen ones."""
    cfg, out = system.cfg, {}
    if cfg.type == "single_orchestrator":
        for part in PART_ORDER:
            out[prompt_key(cfg.prompt, part)] = system.specialist_prompt(part)
        out[prompt_key(cfg.orchestrator_prompt or "")] = system.router_prompt or ""
        out[prompt_key(cfg.merger_prompt or "")] = system.merger_prompt or ""
        return out
    out[prompt_key(cfg.prompt)] = system.prompt
    if system.verifier_prompt:
        out[prompt_key(cfg.verifier_prompt or "")] = system.verifier_prompt
    return out


@dataclass
class FreezeStatus:
    frozen: bool  # a freeze file exists
    ok: bool = False  # the global hash and every prompt this run uses match the frozen ones
    frozen_hash: str | None = None
    current_hash: str = ""
    frozen_commit: str | None = None
    global_changed: list[str] = field(default_factory=list)  # keys (prompts / tools) whose hash differs from the frozen one
    used_changed: list[str] = field(default_factory=list)  # prompts this run sends that differ from, or are missing in, the frozen set

    def explain(self) -> str:
        if not self.frozen:
            return "no configs/prompt_freeze.json: the prompts have not been frozen (run scripts/freeze_prompts.py)"
        parts = []
        if self.global_changed:
            parts.append(f"changed since the freeze: {', '.join(self.global_changed)}")
        if self.used_changed:
            parts.append(f"this run's prompts differ from the frozen ones: {', '.join(self.used_changed)}")
        return "; ".join(parts) or "matches the freeze"


def load_freeze(path: Path = FREEZE_PATH) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def check(system: System | None, source: Any, path: Path = FREEZE_PATH) -> FreezeStatus:
    """Compare the current prompts (and this system's own) with the frozen ones."""
    frozen = load_freeze(path)
    current = compute(source)
    if frozen is None:
        return FreezeStatus(False, False, None, current["frozen_hash"])
    changed = [f"{layer}:{k}" for layer in ("prompts", "tools") for k in sorted(set(frozen[layer]) | set(current[layer]))
               if frozen[layer].get(k) != current[layer].get(k)]
    used_changed = []
    if system is not None:
        for k, text in used_prompts(system).items():
            if frozen["prompts"].get(k) != sha(text):
                used_changed.append(k)
    return FreezeStatus(True, current["frozen_hash"] == frozen["frozen_hash"] and not changed and not used_changed, frozen["frozen_hash"],
                        current["frozen_hash"], frozen.get("commit"), changed, used_changed)


def git_commit() -> str | None:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return out or None


def dirty_sources() -> list[str]:
    out = subprocess.run(["git", "status", "--porcelain", "--", *SOURCES], cwd=ROOT, capture_output=True, text=True).stdout
    return [line[3:] for line in out.splitlines() if line.strip()]


def write_freeze(source: Any, path: Path = FREEZE_PATH, *, commit: str | None = None) -> dict[str, Any]:
    import datetime

    doc = {"frozen_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "commit": commit or git_commit(),
           **compute(source), "note": ("Hash of every rendered prompt and tool schema. The runner refuses to run test-split questions "
                                         "when the prompts it would send differ from these (override: --allow-unfrozen, logged).")}
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def open_rules(db: Path | None = None) -> _Rules:
    return _Rules(sqlite3.connect(db or ROOT / "data" / "rulebook.db"))


def status_dict(s: FreezeStatus) -> dict[str, Any]:
    return asdict(s)
