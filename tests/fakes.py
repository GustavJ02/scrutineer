"""Scripted fake LLM for tests."""

from __future__ import annotations

from scrutineer.llm.base import LLM, LLMResponse, Message, ModelConfig, ToolCall, ToolSpec, Usage


class FakeLLM(LLM):
    """Replays scripted (text, tool_calls) responses and records what it was sent."""

    def __init__(self, script: list[tuple[str, list[ToolCall]]]) -> None:
        super().__init__(ModelConfig(name="fake", provider="anthropic", model_id="fake"))
        self.script = list(script)
        self.seen_tools: list[list[str]] = []
        self.seen_messages: list[int] = []
        self.calls: list[tuple[str, list[Message], list[str]]] = []  # (system, messages, tool names) per call
        self.specs: list[list[ToolSpec]] = []  # the tool specs offered on each call

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        self.seen_tools.append([t.name for t in tools])
        self.calls.append((system, list(messages), [t.name for t in tools]))
        self.specs.append(list(tools))
        self.seen_messages.append(len(messages))
        text, calls = self.script.pop(0)
        return LLMResponse(text, calls, Usage(10, 5), "tool_use" if calls else "end_turn", "fake", 0.01)


def submit(verdict: str = "allowed", ids: list[str] | None = None, cid: str = "s") -> ToolCall:
    return ToolCall(cid, "submit_answer", {"verdict": verdict, "answer": "ok", "short_answer": "", "cited_rule_ids": ids or ["a1.1.1"]})


def review(decision: str = "accept", reason: str = "ok", cid: str = "r") -> ToolCall:
    return ToolCall(cid, "submit_review", {"decision": decision, "reason": reason})


def routing(parts: list[str], reason: str = "because", cid: str = "ro") -> ToolCall:
    return ToolCall(cid, "submit_routing", {"parts": parts, "reason": reason})


def found_nothing(cid: str = "sn", note: str = "This part has nothing relevant.") -> ToolCall:
    """A specialist's submit_answer saying its part has nothing to add (no verdict)."""
    return ToolCall(cid, "submit_answer", {"relevant_rules_found": False, "verdict": None, "answer": note, "short_answer": "",
                                           "cited_rule_ids": []})
