"""The orchestrator's routing channel: a ``submit_routing`` tool choosing rulebook parts, with a reason."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..llm.base import ToolSpec
from ..rulebook.ids import PARTS

PART_ORDER = ("A", "T", "CV", "EV", "IN", "S", "D")  # the order the rulebook (and the prompts) list them in
assert set(PART_ORDER) == set(PARTS)

SUBMIT_ROUTING = ToolSpec(
    "submit_routing",
    "Choose the rulebook parts whose specialists should work on the question. Call this exactly once.",
    {
        "type": "object",
        "properties": {
            "parts": {"type": "array", "items": {"type": "string", "enum": list(PART_ORDER)},
                      "description": "One or more part letters."},
            "reason": {"type": "string", "description": "One or two sentences on why these parts."},
        },
        "required": ["parts", "reason"],
        "additionalProperties": False,
    },
    strict=True,
)


@dataclass
class Routing:
    parts: list[str]
    reason: str


def parse_routing(data: dict[str, Any]) -> Routing | None:
    parts, reason = data.get("parts"), data.get("reason")
    if not isinstance(parts, list) or not isinstance(reason, str):
        return None
    clean = list(dict.fromkeys(str(p).strip().upper() for p in parts))
    if not clean or any(p not in PART_ORDER for p in clean):
        return None
    return Routing(clean, reason.strip())


def routing_from_text(text: str) -> Routing | None:
    """Fallback: the last JSON object in free text that looks like a routing decision."""
    for start in reversed([m.start() for m in re.finditer(r"\{", text)]):
        depth = 0
        for j in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                try:
                    data = json.loads(text[start : j + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(data, dict) and (r := parse_routing(data)):
                    return r
                break
    return None
