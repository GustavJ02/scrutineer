"""The verifier's final channel: a ``submit_review`` tool (accept or reject, with a reason)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..llm.base import ToolSpec

DECISIONS = ("accept", "reject")

SUBMIT_REVIEW = ToolSpec(
    "submit_review",
    "Submit your review of the answer. Call this exactly once, when you are done.",
    {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": list(DECISIONS)},
            "reason": {
                "type": "string",
                "description": "One or two sentences. For a reject: the rule id(s) and the concrete discrepancy.",
            },
        },
        "required": ["decision", "reason"],
        "additionalProperties": False,
    },
    strict=True,
)


@dataclass
class Review:
    decision: str  # accept | reject
    reason: str


def parse_review(data: dict[str, Any]) -> Review | None:
    decision, reason = data.get("decision"), data.get("reason")
    if decision not in DECISIONS or not isinstance(reason, str):
        return None
    if decision == "reject" and not reason.strip():
        return None  # a reject without a reason cannot be acted on
    return Review(str(decision), reason.strip())


def review_from_text(text: str) -> Review | None:
    """Fallback: the last JSON object in free text that looks like a review."""
    for start in reversed([m.start() for m in re.finditer(r"\{", text)]):
        depth = 0
        for j in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                try:
                    data = json.loads(text[start : j + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(data, dict) and (r := parse_review(data)):
                    return r
                break
    return None
