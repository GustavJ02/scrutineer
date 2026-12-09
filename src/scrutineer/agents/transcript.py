"""Full, replayable records of what every agent saw and said, for the run directory (``traces.jsonl`` / ``prompts.json``).

A transcript lists the conversation of one agent in order: the user prompt, every assistant reply (text and tool calls),
every tool result and every message the loop or a system injected (the step-limit notice, a revision's feedback, a
reviewer's prompt). The provider-native content blocks (thinking included) are in the steps of the trace; the system
prompt of each agent is stored once per distinct text in ``prompts.json`` and referenced by hash.
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..llm.base import AssistantMessage, Message, ToolResult, UserMessage


def serialize_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if isinstance(m, UserMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AssistantMessage):
            out.append({"role": "assistant", "text": m.text,
                        "tool_calls": [{"id": c.id, "name": c.name, "arguments": c.arguments} for c in m.tool_calls]})
        elif isinstance(m, ToolResult):
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "name": m.name, "content": m.content,
                        "is_error": m.is_error})
    return out


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
