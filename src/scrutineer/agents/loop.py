"""The agent loop, identical for every provider and setup.

Each step calls the LLM; tool calls are executed and fed back; ``submit_answer`` ends the run. If the model
stops without submitting, it is asked once to submit; if it runs out of steps, one final step is offered with
only ``submit_answer`` available (forced tool choice is not supported by current Claude models).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from ..llm.base import (
    LLM,
    AssistantMessage,
    Message,
    ToolResult,
    ToolSpec,
    Usage,
    UserMessage,
)
from .answer import SUBMIT_ANSWER, Answer, answer_from_text, parse_answer


class Toolbox(Protocol):
    def specs(self) -> list[ToolSpec]: ...
    def execute(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]: ...


@dataclass
class Step:
    index: int
    text: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    usage: Usage
    latency_s: float
    stop_reason: str
    model: str
    request_id: str | None
    params: dict[str, Any]
    content_blocks: Any  # provider content incl. thinking blocks, as JSON


@dataclass
class AgentRun:
    answer: Answer | None = None
    format_error: bool = False
    error: str | None = None  # LLM/API failure
    stop: str = ""  # submitted | text_fallback | max_steps | format_error | error | refusal
    steps: list[Step] = field(default_factory=list)
    system: str = ""
    messages: list[Message] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    llm_latency_s: float = 0.0
    models: list[str] = field(default_factory=list)
    step_limit_forced: bool = False  # the tool budget ran out and the final submit was forced
    tool_rounds: int = 0

    @property
    def n_calls(self) -> int:
        return len(self.steps)


def run_agent(
    llm: LLM, system: str, user_prompt: str, tools: Toolbox | None, max_steps: int
) -> AgentRun:
    from ..llm.base import LLMError

    run = AgentRun(system=system, messages=[UserMessage(user_prompt)])
    base_specs = tools.specs() if tools else []
    nudged = False
    step_no = 0
    while True:
        step_no += 1
        last_chance = step_no > max_steps
        specs = [SUBMIT_ANSWER] if last_chance else [*base_specs, SUBMIT_ANSWER]
        if last_chance and base_specs:
            run.step_limit_forced = True
        try:
            resp = llm.complete(system, run.messages, specs)
        except LLMError as e:
            run.error, run.stop = str(e), "error"
            return run
        run.usage.add(resp.usage)
        run.llm_latency_s += resp.latency_s
        run.models.append(resp.model)
        run.messages.append(AssistantMessage(resp.text, resp.tool_calls, resp.raw))
        step = Step(
            step_no, resp.text, [asdict(c) for c in resp.tool_calls], [], resp.usage, resp.latency_s,
            resp.stop_reason, resp.model, resp.request_id, resp.params, resp.raw_json,
        )
        run.steps.append(step)

        if resp.stop_reason == "refusal":
            run.stop = "refusal"
            run.format_error = True
            return run

        submit = next((c for c in resp.tool_calls if c.name == SUBMIT_ANSWER.name), None)
        if submit is not None:
            parsed = parse_answer(submit.arguments)
            if parsed is not None:
                run.answer, run.stop = parsed, "submitted"
                return run
            run.format_error, run.stop = True, "format_error"
            return run

        other = [c for c in resp.tool_calls if c.name != SUBMIT_ANSWER.name]
        if other and tools is not None and not last_chance:
            run.tool_rounds += 1
            for c in other:
                text, is_error = tools.execute(c.name, c.arguments)
                run.messages.append(ToolResult(c.id, c.name, text, is_error))
                step.tool_results.append({"id": c.id, "name": c.name, "is_error": is_error, "content": text})
            continue

        # Tool calls we will not run still need a result, or the next request would be invalid.
        for c in other:
            run.messages.append(ToolResult(c.id, c.name, "This tool is not available now; call submit_answer.", True))
        # No usable tool call: try the JSON-in-text fallback, then nudge once.
        if (fallback := answer_from_text(resp.text)) is not None:
            run.answer, run.stop = fallback, "text_fallback"
            return run
        if not nudged and not last_chance:
            nudged = True
            run.messages.append(UserMessage("Please submit your final answer now by calling submit_answer."))
            continue
        run.format_error, run.stop = True, "format_error" if not last_chance else "max_steps"
        return run
