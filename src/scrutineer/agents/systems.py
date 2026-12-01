"""Setups. A system config (``configs/systems/*.yaml``) names a ``type`` registered here, a prompt file and its
parameters. New models and new parameterisations of an existing type need only a config file."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..llm.base import LLM
from ..retrieval.index import RuleIndex
from ..retrieval.tools import RuleTools
from ..verdicts import DEFINITIONS, Verdict, prompt_block
from .loop import AgentRun, run_agent


class SystemConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: str  # closed_book | single (verifier, orchestrator come later)
    prompt: str  # file in agents/prompts/
    max_steps: int = 12
    tools: list[str] = []


def load_prompt(name: str) -> str:
    text = resources.files("scrutineer.agents.prompts").joinpath(name).read_text()
    return text.replace("{{VERDICTS}}", prompt_block()).replace(
        "{{NOT_SPECIFIED}}", DEFINITIONS[Verdict.NOT_SPECIFIED]
    )


def format_question(question: str, scenario: str | None) -> str:
    return f"Question: {question}" + (f"\n\nScenario: {scenario}" if scenario else "")


@dataclass
class RunResult:
    run: AgentRun
    retrieved_ids: list[str]  # rule ids whose text was returned to the model (trajectory retrieval)
    tool_log: list[dict[str, Any]]
    has_retrieval: bool = False


class System:
    def __init__(self, cfg: SystemConfig, llm: LLM, index: RuleIndex | None) -> None:
        self.cfg, self.llm, self.index = cfg, llm, index
        self.prompt = load_prompt(cfg.prompt)

    def answer(self, question: str, scenario: str | None) -> RunResult:
        tools: RuleTools | None = None
        if self.cfg.type == "single":
            if self.index is None:
                raise ValueError("system 'single' needs a rule index")
            tools = RuleTools(self.index, tuple(self.cfg.tools or ("search_rules", "get_rule", "follow_refs")))
        elif self.cfg.type != "closed_book":
            raise NotImplementedError(f"system type {self.cfg.type!r}")
        run = run_agent(self.llm, self.prompt, format_question(question, scenario), tools, self.cfg.max_steps)
        log = [vars(entry) for entry in tools.log] if tools else []
        return RunResult(run, list(tools.seen) if tools else [], log, tools is not None)
