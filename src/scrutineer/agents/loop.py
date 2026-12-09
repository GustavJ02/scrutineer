"""The agent loop, identical for every provider and setup.

Each step calls the LLM; tool calls are executed and fed back; ``submit_answer`` ends the run. If the model
stops without submitting, it is asked once to submit; if it runs out of steps, one final step is offered with
a notice that the answer must be submitted now (forced tool choice is not supported by current Claude models).

The tool list is the same on every call of a conversation, including that last one. Anthropic binds the thinking blocks it
replays to the tool list they were created with and answers 400 when it changes (observed on the real API: the old
"offer only submit_answer on the last step" failed this way and the whole agent was lost), so the last step is enforced by
the notice, and any other tool call at that point is not executed.
"""

from __future__ import annotations

from collections.abc import Callable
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
from .answer import SUBMIT_ANSWER, answer_from_text, parse_answer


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
    agent: str = "agent"  # which agent made this call: agent | verifier | revision


@dataclass
class AgentRun:
    answer: Any = None  # the channel's result: an Answer (agents) or a Review (verifier)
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
    invalid_submits: int = 0  # submissions rejected as invalid (the model gets one chance to correct it)
    tool_rounds: int = 0

    @property
    def n_calls(self) -> int:
        return len(self.steps)


@dataclass
class Channel:
    """How a run ends: the final tool, how to validate its arguments, the JSON-in-text fallback, the nudge."""

    spec: ToolSpec
    parse: Callable[[dict[str, Any]], Any | None]
    from_text: Callable[[str], Any | None]
    nudge: str
    explain: Callable[[dict[str, Any]], str] | None = None  # why a submission was invalid (told to the model)

    @property
    def step_limit_notice(self) -> str:
        return (f"You have used all the tool steps you were given. Do not call any other tool: submit your final answer "
                f"now by calling {self.spec.name}.")


ANSWER_CHANNEL = Channel(SUBMIT_ANSWER, parse_answer, answer_from_text,
                         "Please submit your final answer now by calling submit_answer.")


def run_agent(
    llm: LLM,
    system: str,
    user_prompt: str,
    tools: Toolbox | None,
    max_steps: int,
    *,
    channel: Channel = ANSWER_CHANNEL,
    initial_messages: list[Message] | None = None,
    agent: str = "agent",
) -> AgentRun:
    """Run one agent to its final tool. ``initial_messages`` resumes an earlier conversation (append-only: the
    provider-native assistant blocks in it are replayed unchanged); otherwise it starts from ``user_prompt``."""
    from ..llm.base import LLMError

    run = AgentRun(system=system, messages=list(initial_messages) if initial_messages else [UserMessage(user_prompt)])
    base_specs = tools.specs() if tools else []
    nudged = False
    step_no = 0
    while True:
        step_no += 1
        last_chance = step_no > max_steps
        specs = [*base_specs, channel.spec]  # never changes within a conversation (see the module docstring)
        if last_chance and base_specs:
            run.step_limit_forced = True
            run.messages.append(UserMessage(channel.step_limit_notice))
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
            resp.stop_reason, resp.model, resp.request_id, resp.params, resp.raw_json, agent,
        )
        run.steps.append(step)

        if resp.stop_reason == "refusal":
            run.stop = "refusal"
            run.format_error = True
            return run

        submit = next((c for c in resp.tool_calls if c.name == channel.spec.name), None)
        if submit is not None:
            parsed = channel.parse(submit.arguments)
            if parsed is not None:
                run.answer, run.stop = parsed, "submitted"
                return run
            if run.invalid_submits == 0:  # tell the model what was wrong and let it submit once more
                run.invalid_submits += 1
                problem = channel.explain(submit.arguments) if channel.explain else "the arguments are not valid"
                for c in resp.tool_calls:
                    msg = (f"Invalid submission: {problem}. Call {channel.spec.name} again with a corrected submission."
                           if c is submit else f"Not executed: {channel.spec.name} was called in the same turn.")
                    run.messages.append(ToolResult(c.id, c.name, msg, True))
                    step.tool_results.append({"id": c.id, "name": c.name, "is_error": True, "content": msg})
                continue
            run.format_error, run.stop = True, "format_error"
            return run

        other = [c for c in resp.tool_calls if c.name != channel.spec.name]
        if other and tools is not None and not last_chance:
            run.tool_rounds += 1
            for c in other:
                text, is_error = tools.execute(c.name, c.arguments)
                run.messages.append(ToolResult(c.id, c.name, text, is_error))
                step.tool_results.append({"id": c.id, "name": c.name, "is_error": is_error, "content": text})
            continue

        # Tool calls we will not run still need a result, or the next request would be invalid.
        for c in other:
            run.messages.append(ToolResult(c.id, c.name, f"This tool is not available now; call {channel.spec.name}.", True))
        # No usable tool call: try the JSON-in-text fallback, then nudge once.
        if (fallback := channel.from_text(resp.text)) is not None:
            run.answer, run.stop = fallback, "text_fallback"
            return run
        if not nudged and not last_chance:
            nudged = True
            run.messages.append(UserMessage(channel.nudge))
            continue
        run.format_error, run.stop = True, "format_error" if not last_chance else "max_steps"
        return run
