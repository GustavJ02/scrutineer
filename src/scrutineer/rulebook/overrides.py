"""Reviewed text overrides for rules whose PDF extraction is garbled (flattened tables, stacked formulas).

The override file holds rule text, so it lives under ``data/`` (gitignored), never in the repo. Format::

    "D 10.1.7":
      reviewed: true          # only reviewed entries are applied
      page: 137               # informational
      reason: "header row lost its empty first cell"
      replace: |              # the complete new text of the rule (layout preserved as written)
        | | Acceleration | ... |

The replacement is used for both the displayed text and the indexed text (BM25 and dense). It must only
reformat: ``content_diff`` reports alphanumeric characters (case-insensitive, after NFKC, so math italics and
superscripts compare equal to ASCII) that were lost or added; ``apply_overrides`` returns them as warnings so a
reviewer sees any change of content. The file's hash goes into the index metadata and the retrieval fingerprint.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .parser import Rulebook


def _bag(text: str) -> Counter[str]:
    return Counter(re.findall(r"[a-z0-9]", unicodedata.normalize("NFKC", text).lower()))


def content_diff(original: str, replacement: str) -> tuple[str, str]:
    """(lost, added) alphanumeric characters between the two texts, as sorted strings."""
    a, b = _bag(original), _bag(replacement)
    return "".join(sorted((a - b).elements())), "".join(sorted((b - a).elements()))


@dataclass
class OverrideReport:
    applied: list[str] = field(default_factory=list)
    skipped_unreviewed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_overrides(path: Path) -> dict[str, dict[str, object]]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of rule id to override")
    for rid, entry in data.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("replace"), str):
            raise ValueError(f"{path}: {rid!r} needs a 'replace' string")
    return data


def apply_overrides(rb: Rulebook, overrides: dict[str, dict[str, object]]) -> OverrideReport:
    rep = OverrideReport()
    by_id = {n.id: n for n in rb.nodes}
    for rid, entry in overrides.items():
        node = by_id.get(rid)
        if node is None or node.kind != "rule":
            rep.warnings.append(f"{rid}: no such rule; ignored")
            continue
        if entry.get("reviewed") is not True:
            rep.skipped_unreviewed.append(rid)
            continue
        new = str(entry["replace"]).strip("\n")
        lost, added = content_diff(node.text, new)
        if lost or added:
            rep.warnings.append(f"{rid}: content differs (lost {lost!r}, added {added!r})")
        node.text = new
        rep.applied.append(rid)
    return rep
