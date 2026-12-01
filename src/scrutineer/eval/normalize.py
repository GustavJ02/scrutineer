"""Answer normalisation for the tier-1 exact-match metric.

Handles what PDF extraction and free-form answers do to values: lost superscripts (``mm2``/``mm²``),
spaces inside numbers (``11 320``), decimal commas, trailing zeros (``2.0`` = ``2``), unit spellings.
"""

from __future__ import annotations

import re
import unicodedata

_SUPER = str.maketrans({"²": "2", "³": "3", "⁴": "4", "¹": "1", "⁰": "0"})
_UNITS = {
    "millimeters": "mm", "millimetres": "mm", "millimeter": "mm", "millimetre": "mm",
    "centimeters": "cm", "centimetres": "cm", "centimeter": "cm", "centimetre": "cm",
    "meters": "m", "metres": "m", "meter": "m", "metre": "m",
    "kilograms": "kg", "kilogram": "kg", "seconds": "s", "second": "s", "sec": "s", "secs": "s",
    "volts": "v", "volt": "v", "percent": "%", "degrees": "°", "degree": "°", "deg": "°",
    "kilowatts": "kw", "kilowatt": "kw", "newtons": "n", "newton": "n", "joules": "j", "joule": "j",
    "ohms": "ohm", "amperes": "a", "amps": "a", "amp": "a", "liters": "l", "litres": "l", "litre": "l",
    "liter": "l", "minutes": "min", "minute": "min", "hours": "h", "hour": "h",
}
_NUM_UNIT = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*([a-zA-Z°%]+(?:\^?\d)?)?")


def _canon_number(m: re.Match[str]) -> str:
    num = float(m.group(1))
    out = format(num, "g") if abs(num) < 1e15 else m.group(1)
    unit = m.group(2) or ""
    unit = unit.replace("^", "")
    unit = _UNITS.get(unit, unit)
    return f"{out}{(' ' + unit) if unit and unit not in {'%', '°'} else unit}"


def normalize_answer(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).translate(_SUPER).lower()
    s = re.sub(r"[    ]", " ", s)
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)  # "11 320" -> "11320"
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # "1,000" -> "1000"
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)  # "2,5" -> "2.5"
    s = re.sub(r"[\"'“”‘’`]", "", s)
    s = _NUM_UNIT.sub(_canon_number, s)
    s = re.sub(r"[^\w%°.\- ]", " ", s)
    s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)  # drop sentence periods, keep decimals
    return re.sub(r"\s+", " ", s).strip()


def exact_match(pred: str, gold: str, accepted: list[str] | None = None) -> bool:
    """Normalised ``pred`` equals the normalised gold answer or any accepted alternative."""
    p = normalize_answer(pred)
    return bool(p) and any(p == normalize_answer(g) for g in [gold, *(accepted or [])])


def contains_match(pred: str, gold: str, accepted: list[str] | None = None) -> bool:
    """A normalised gold (or accepted) value appears as whole tokens inside the normalised prediction."""
    p = normalize_answer(pred)
    for ref in [gold, *(accepted or [])]:
        g = normalize_answer(ref)
        if g and re.search(rf"(?<![\w.]){re.escape(g)}(?![\w.])", p):
            return True
    return False
