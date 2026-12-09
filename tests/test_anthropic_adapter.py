from __future__ import annotations

from scrutineer.llm.anthropic import to_api_messages, to_api_tools
from scrutineer.llm.base import AssistantMessage, ToolCall, ToolResult, ToolSpec, UserMessage


def test_consecutive_tool_results_share_one_user_message() -> None:
    msgs = [
        UserMessage("q"),
        AssistantMessage("", [ToolCall("a", "get_rule", {"rule_id": "T 1"}), ToolCall("b", "get_rule", {})], raw=["RAW"]),
        ToolResult("a", "get_rule", "text"),
        ToolResult("b", "get_rule", "bad", is_error=True),
    ]
    api = to_api_messages(msgs)
    assert api[1] == {"role": "assistant", "content": ["RAW"]}  # provider blocks replayed unchanged
    assert [b["tool_use_id"] for b in api[2]["content"]] == ["a", "b"] and api[2]["content"][1]["is_error"]
    assert len(api) == 3


def test_rebuild_assistant_without_raw_and_strict_flag() -> None:
    api = to_api_messages([UserMessage("q"), AssistantMessage("hi", [ToolCall("a", "x", {"k": 1})])])
    assert api[1]["content"][1] == {"type": "tool_use", "id": "a", "name": "x", "input": {"k": 1}}
    spec = ToolSpec("s", "d", {"type": "object"}, strict=True)
    assert to_api_tools([spec], True)[0]["strict"] is True and "strict" not in to_api_tools([spec], False)[0]


def test_text_right_after_tool_results_joins_the_same_user_turn() -> None:
    msgs = [UserMessage("q"), AssistantMessage("", [ToolCall("a", "get_rule", {})], raw=["RAW"]), ToolResult("a", "get_rule", "t"),
            UserMessage("Submit now.")]
    api = to_api_messages(msgs)
    assert len(api) == 3 and api[2]["role"] == "user"  # one user turn, not two consecutive ones
    assert [b["type"] for b in api[2]["content"]] == ["tool_result", "text"] and api[2]["content"][1]["text"] == "Submit now."
    plain = to_api_messages([UserMessage("q"), AssistantMessage("hi"), UserMessage("again")])
    assert plain[2] == {"role": "user", "content": "again"}  # without pending tool results nothing changes
