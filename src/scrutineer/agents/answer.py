"""The final-answer channel shared by every setup: a ``submit_answer`` tool with a JSON-in-text fallback."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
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


# The specialist's variant of submit_answer (same tool name): an explicit relevant_rules_found flag, and a verdict that
# is null when the part has nothing to say. The verdict is required-but-nullable, not optional: with an optional
# property Haiku left it out of every first submission (a measured invalid submission per specialist), because a model
# skips what the schema lets it skip; a required field it must state.
SUBMIT_SPECIALIST_ANSWER = ToolSpec(
    "submit_answer",
    "Submit the final answer. Call this exactly once, when you are done.",
    {
        "type": "object",
        "properties": {
            "relevant_rules_found": {
                "type": "boolean",
                "description": "False if your part has no rule relevant to the question (then omit the verdict).",
            },
            "verdict": {
                "anyOf": [{"type": "string", "enum": [v.value for v in Verdict]}, {"type": "null"}],
                "description": "One of the listed values whenever relevant_rules_found is true (not_applicable for a "
                "question that asks for a value or fact). null only when relevant_rules_found is false.",
            },
            "answer": {"type": "string", "description": "One to three sentences explaining the answer."},
            "short_answer": {
                "type": "string",
                "description": "For a question that asks for a value or fact: only the value with its unit, "
                "e.g. '25 mm'. Empty string otherwise.",
            },
            "cited_rule_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["relevant_rules_found", "verdict", "answer", "short_answer", "cited_rule_ids"],
        "additionalProperties": False,
    },
    strict=True,
)


@dataclass
class Answer:
    verdict: Verdict | None  # None only for a specialist with relevant_rules_found = False
    answer: str
    cited_rule_ids: list[str]
    short_answer: str = ""  # bare value for lookup questions (tier-1 exact match uses this)
    relevant_rules_found: bool = True  # specialists only: False = "this part has nothing to add", not a verdict


def parse_answer(data: dict[str, Any]) -> Answer | None:
    """Validate a ``submit_answer`` payload; None if it is malformed."""
    verdict, answer, cited = data.get("verdict"), data.get("answer"), data.get("cited_rule_ids", [])
    short = data.get("short_answer", "")  # the strict tool schema requires it; the text fallback may omit it
    if (verdict not in {v.value for v in Verdict} or not isinstance(answer, str) or not isinstance(cited, list)
            or not isinstance(short, str)):
        return None
    ids = list(dict.fromkeys(normalize_rule_id(str(c)) for c in cited if str(c).strip()))
    return Answer(Verdict(verdict), answer.strip(), ids, short.strip())


def explain_specialist_problem(data: dict[str, Any]) -> str:
    """What is wrong with an invalid specialist submission, worded for the model."""
    if not isinstance(data.get("relevant_rules_found", True), bool):
        return "relevant_rules_found must be true or false"
    if data.get("relevant_rules_found", True) and data.get("verdict") not in {v.value for v in Verdict}:
        return ("relevant_rules_found is true, so the verdict must be one of the listed values (not null; use "
                "not_applicable for a question that asks for a value or fact). Set relevant_rules_found to false only "
                "if your part has nothing relevant")
    return "the arguments do not match the schema"


def parse_specialist_answer(data: dict[str, Any]) -> Answer | None:
    """A specialist's ``submit_answer``. ``relevant_rules_found`` must be a boolean when present (absent counts as
    true, so a fallback JSON without it is read as a normal answer). With true, a valid verdict is required; with
    false the verdict is dropped even if given: it would not be a verdict about the question."""
    found = data.get("relevant_rules_found", True)
    if not isinstance(found, bool):
        return None
    if found:
        return parse_answer(data)  # a null or missing verdict is invalid here
    answer, cited, short = data.get("answer"), data.get("cited_rule_ids", []), data.get("short_answer", "")
    if not isinstance(answer, str) or not isinstance(cited, list) or not isinstance(short, str):
        return None
    ids = list(dict.fromkeys(normalize_rule_id(str(c)) for c in cited if str(c).strip()))
    return Answer(None, answer.strip(), ids, short.strip(), relevant_rules_found=False)


def _last_json(text: str, parse: Callable[[dict[str, Any]], Answer | None]) -> Answer | None:
    """The last JSON object in free text that ``parse`` accepts."""
    for m in reversed([m.start() for m in re.finditer(r"\{", text)]):
        depth = 0
        for j in range(m, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                try:
                    data = json.loads(text[m : j + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(data, dict) and (a := parse(data)):
                    return a
                break
    return None


def answer_from_text(text: str) -> Answer | None:
    """Fallback: the last JSON object in free text that looks like an answer."""
    return _last_json(text, parse_answer)


def specialist_answer_from_text(text: str) -> Answer | None:
    return _last_json(text, parse_specialist_answer)
