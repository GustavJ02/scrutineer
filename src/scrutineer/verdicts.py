"""The one verdict vocabulary, used by the prompts, the ``submit_answer`` schema, the benchmark and the scorer."""

from __future__ import annotations

from enum import StrEnum


class Verdict(StrEnum):
    ALLOWED = "allowed"
    NOT_ALLOWED = "not_allowed"
    NOT_SPECIFIED = "not_specified"
    NOT_APPLICABLE = "not_applicable"


DEFINITIONS: dict[Verdict, str] = {
    Verdict.ALLOWED: "the rules permit the thing asked about, or the described design complies",
    Verdict.NOT_ALLOWED: "the rules forbid it, or the described design violates a rule",
    Verdict.NOT_SPECIFIED: (
        "the rules text does not explicitly allow or forbid this; a definite answer needs an official "
        "interpretation, the FAQs or the Event Handbook (A 3.1.3-3.1.4, A 3.6)"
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
