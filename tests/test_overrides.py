from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from synthetic import SYNTHETIC

from scrutineer.rulebook.overrides import apply_overrides, content_diff, load_overrides
from scrutineer.rulebook.parser import parse_text


def test_content_diff_ignores_layout_math_italics_and_superscripts() -> None:
    assert content_diff("Item   Value\nA   10 mm", "| Item | Value |\n|---|---|\n| A | 10 mm |") == ("", "")
    assert content_diff("𝑃max is 2", "Pmax is 2") == ("", "")  # math italics -> ASCII
    assert content_diff("173 mm2", "173 mm²") == ("", "")
    lost, added = content_diff("Alpha 10", "Alpha 11")
    assert lost == "0" and added == "1"


def test_only_reviewed_entries_apply_and_changes_are_reported(tmp_path: Path) -> None:
    rb = parse_text(SYNTHETIC)
    original = next(n.text for n in rb.nodes if n.id == "A 1.1.2")
    f = tmp_path / "o.yaml"
    f.write_text(yaml.safe_dump({
        "A 1.1.2": {"reviewed": True, "reason": "table", "replace": "| a | b |\n|---|---|\n| Alpha | 10 |"},
        "A 1.1.3": {"reviewed": False, "replace": "proposed only"},
        "EV 1.1.1": {"reviewed": True, "replace": "Cells are glued, see the FOO. And more words."},
        "Z 9.9.9": {"reviewed": True, "replace": "x"},
    }))
    rep = apply_overrides(rb, load_overrides(f))
    by = {n.id: n for n in rb.nodes}
    assert rep.applied == ["A 1.1.2", "EV 1.1.1"] and rep.skipped_unreviewed == ["A 1.1.3"]
    assert by["A 1.1.2"].text.startswith("| a | b |") and by["A 1.1.2"].text != original
    assert "proposed only" not in by["A 1.1.3"].text  # unreviewed: untouched
    assert any("A 1.1.2" in w and "content differs" in w for w in rep.warnings)  # headers a/b were added
    assert any("EV 1.1.1" in w and "added" in w for w in rep.warnings)
    assert any("Z 9.9.9" in w and "no such rule" in w for w in rep.warnings)


def test_load_rejects_entries_without_replace(tmp_path: Path) -> None:
    f = tmp_path / "o.yaml"
    f.write_text("'A 1.1.1': {reviewed: true}\n")
    with pytest.raises(ValueError, match="replace"):
        load_overrides(f)
