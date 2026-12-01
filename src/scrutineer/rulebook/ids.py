"""Rule-id helpers shared by the parser, retrieval tools and the evaluation metrics.

Rule ids look like ``T 11.8.3`` (rule), ``T 11.8`` (section), ``T 11`` (chapter) and ``T`` (part).
The rulebook parts are A, T, CV, EV, IN, S and D.
"""

from __future__ import annotations

import re

PARTS: tuple[str, ...] = ("CV", "EV", "IN", "A", "T", "S", "D")
_PART_ALT = "|".join(PARTS)

# "A 1.5 mm" is a current and a length, not a rule id.
_UNIT = r"(?:mm|cm|m|s|ms|kg|g|N|V|W|J|Hz|Nm|kW|kWh|bar|°|%|dB|l|mA|Ah|A|kV|mV)\b"

# A rule id inside running text. A missing space ("EV5.4") is only accepted for two-letter parts,
# because "A1" or "S2" are far more likely to be something else.
_REF_RE = re.compile(
    rf"(?<![A-Za-z0-9])(?:(CV|EV|IN) ?|(A|T|S|D) )(\d+(?:\.\d+)*)(?![A-Za-z0-9])(?!\.\d)(?! ?{_UNIT})"
)
_ID_RE = re.compile(rf"^\s*({_PART_ALT}) ?(\d+(?:\.\d+)*)\.?\s*$")


def normalize_rule_id(raw: str) -> str:
    """``'t11.8.3.'`` -> ``'T 11.8.3'``; unrecognised strings are returned stripped."""
    m = _ID_RE.match(raw.strip().upper())
    if not m:
        return raw.strip()
    return f"{m.group(1)} {m.group(2)}"


def parent_id(rule_id: str) -> str | None:
    """Id one level up by string structure: ``T 11.8.3`` -> ``T 11.8`` -> ``T 11`` -> ``T`` -> None."""
    part, _, number = rule_id.partition(" ")
    if not number:
        return None
    if "." in number:
        return f"{part} {number.rsplit('.', 1)[0]}"
    return part


def extract_rule_ids(text: str) -> list[str]:
    """Every rule id mentioned in ``text`` in order of appearance (normalised, duplicates kept)."""
    flat = re.sub(r"\s+", " ", text)
    return [f"{m.group(1) or m.group(2)} {m.group(3)}" for m in _REF_RE.finditer(flat)]
