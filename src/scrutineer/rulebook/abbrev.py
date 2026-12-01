"""Abbreviation expansion for indexing.

The rulebook defines ~70 abbreviations (TSAC, APPS, ...) and rules use them heavily, while questions tend to use
the long form ("tractive system accumulator container"). So that both BM25 and the dense embedding can match
either form, the indexed text of a rule gets one extra line appended: ``Abbreviations: TSAC = Tractive System
Accumulator Container; ...``. The rule text itself is never changed, and the expansion is index-side only.
"""

from __future__ import annotations

import re

# Rule ids contain part letters that are also abbreviations (EV, CV, IN, ...): drop them before matching.
_RULE_ID = re.compile(r"(?<![A-Za-z0-9])(?:CV|EV|IN|A|T|S|D) ?\d+(?:\.\d+)*")


def abbreviations_in(text: str, glossary: dict[str, str]) -> list[str]:
    """Glossary abbreviations that occur (exact case, whole token) in ``text``, in order of first appearance."""
    flat = _RULE_ID.sub(" ", text)
    found: list[tuple[int, str]] = []
    for abbr in glossary:
        m = re.search(rf"(?<![A-Za-z0-9]){re.escape(abbr)}(?![A-Za-z0-9])", flat)
        if m:
            found.append((m.start(), abbr))
    return [a for _, a in sorted(found)]


def expansion_line(text: str, glossary: dict[str, str]) -> str:
    """The line appended to indexed text, or '' when the text uses no glossary abbreviation."""
    abbrs = abbreviations_in(text, glossary)
    return "Abbreviations: " + "; ".join(f"{a} = {glossary[a]}" for a in abbrs) if abbrs else ""
