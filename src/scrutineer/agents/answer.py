"""The final-answer channel shared by every setup: a ``submit_answer`` tool with a JSON-in-text fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..llm.base import ToolSpec
from ..rulebook.ids import normalize_rule_id
from ..verdicts import Verdict

SUBMIT_ANSWER = ToolSpec(
    "submit_answer",
    "Submit the final answer. Call this exactly once, when you are done.",
    {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": [v.value for v in Verdict]},
            "answer": {"type": "string", "description": "One to three sentences explaining the answer."},
            "short_answer": {
                "type": "string",
                "description": "For a question that asks for a value or fact: only the value with its unit, "
                "e.g. '25 mm'. Empty string for yes/no judgement questions.",
            },
            "cited_rule_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["verdict", "answer", "short_answer", "cited_rule_ids"],
        "additionalProperties": False,
    },
    strict=True,
)


@dataclass
class Answer:
    verdict: Verdict
    answer: str
    cited_rule_ids: list[str]
    short_answer: str = ""  # bare value for lookup questions (tier-1 exact match uses this)


def parse_answer(data: dict[str, Any]) -> Answer | None:
    """Validate a ``submit_answer`` payload; None if it is malformed."""
    verdict, answer, cited = data.get("verdict"), data.get("answer"), data.get("cited_rule_ids", [])
    short = data.get("short_answer", "")  # the strict tool schema requires it; the text fallback may omit it
    if (verdict not in {v.value for v in Verdict} or not isinstance(answer, str) or not isinstance(cited, list)
            or not isinstance(short, str)):
        return None
    ids = list(dict.fromkeys(normalize_rule_id(str(c)) for c in cited if str(c).strip()))
    return Answer(Verdict(verdict), answer.strip(), ids, short.strip())


def answer_from_text(text: str) -> Answer | None:
    """Fallback: the last JSON object in free text that looks like an answer."""
    for m in reversed([m.start() for m in re.finditer(r"\{", text)]):
        depth = 0
        for j in range(m, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                try:
                    data = json.loads(text[m : j + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(data, dict) and (a := parse_answer(data)):
                    return a
                break
    return None
