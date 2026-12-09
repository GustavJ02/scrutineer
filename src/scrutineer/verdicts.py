"""The one verdict vocabulary, used by the prompts, the ``submit_answer`` schema, the benchmark and the scorer."""

from __future__ import annotations

from enum import StrEnum


class Verdict(StrEnum):
    ALLOWED = "allowed"
    NOT_ALLOWED = "not_allowed"
    NOT_SPECIFIED = "not_specified"
    NOT_APPLICABLE = "not_applicable"


DEFINITIONS: dict[Verdict, str] = {
    Verdict.ALLOWED: "the rules explicitly permit it, or no rule forbids it and every applicable rule is satisfied",
    Verdict.NOT_ALLOWED: "a rule forbids it, or an applicable rule (or its intent, A 3.5.1) is violated",
    Verdict.NOT_SPECIFIED: (
        "the rules themselves leave the deciding value, deadline, form or procedure to the Event Handbook or another document "
        "outside the rulebook (A 3.1.3-3.1.4) and do not state it, so the rules text cannot settle the case; ambiguous wording, "
        "conflicting rules and questions of intent are not this case: decide them with the reading the rules best support, as "
        "allowed or not_allowed"
    ),
    Verdict.NOT_APPLICABLE: "the question asks for a value or fact (a lookup), not a yes/no judgement",
}

# Gold labels for yes/no questions; tier-1 lookups have gold_verdict null, which the scorer reads as
# NOT_APPLICABLE.
JUDGEMENT_VERDICTS = (Verdict.ALLOWED, Verdict.NOT_ALLOWED, Verdict.NOT_SPECIFIED)


def prompt_block() -> str:
    return "\n".join(f'  - "{v.value}": {DEFINITIONS[v]}' for v in Verdict)


def expected_verdict(gold: str | None) -> Verdict:
    return Verdict.NOT_APPLICABLE if gold is None else Verdict(gold)
