"""Parser tests on synthetic text in the pdftotext -layout format (no rulebook text in the repo)."""

from __future__ import annotations

from scrutineer.rulebook.ids import extract_rule_ids, normalize_rule_id, parent_id
from scrutineer.rulebook.parser import parse_text

FOOT = "Formula Student Rules 2099                Version 9.9                {n} / 4"

SYNTHETIC = f"""\
Formula Student Rules 2099
Changelog . . . . . . . . . . . . . . . . . . . . . 2
Abbreviations . . . . . . . . . . . . . . . . . . . 3
A Administrative Regulations . . . . . . . . . . . . . . . . . . . 4
A 1 Widgets . . . . . . . . . . . . . . . . . . . . 4
EV Electric Things . . . . . . . . . . . . . . . . . 4
EV 1 Batteries . . . . . . . . . . . . . . . . . . . 4

{FOOT.format(n=1)}
Changelog
Rule         Version    Change
A 1.1.2      1.0        Clarified rule
EV 1.1       1.1        Reorganized section
             1.0        Global wording change
A 1.1.3      1.0        Added a long
                        wrapped description

{FOOT.format(n=2)}
Abbreviations
FOO   Foo Bar Baz
BAR   Bar Qux

{FOOT.format(n=3)}
A 1 Widgets



A           Administrative Regulations
A 1         Widgets
A 1.1       Basics
A 1.1.1     First rule that is long enough to wrap onto a second line of text and
            continues here, see A 1.1.2 and EV 1.1.1.
A 1.1.2     Second rule. Table 1 lists values. A 1.5 mm plate is fine.
              Item        Value     Unit
              Alpha       10        mm
              Beta        20        mm
                       Table 1: Values
A 1.1.3     Perfor­
            mance rule, see Figure 2.
              ▪   a bullet   with gaps

{FOOT.format(n=4)}
EV 1 Batteries



EV Electric Things
  Vehicles (EVs)
EV 1 Batteries
EV 1.1 [EV ONLY] Cells
EV 1.1.1    Cells are glued.
EV 1.1.10A glued-on id.
"""


def test_id_helpers() -> None:
    assert normalize_rule_id("t 11.8.3.") == "T 11.8.3"
    assert normalize_rule_id("EV5.4") == "EV 5.4"
    assert parent_id("T 11.8.3") == "T 11.8"
    assert parent_id("T 11") == "T"
    assert parent_id("T") is None
    assert extract_rule_ids("see T 3.15,\n T\n 3.16 and EV5.4. A 1.5 mm, Group A 0.3 s, Table 2, A1") == [
        "T 3.15",
        "T 3.16",
        "EV 5.4",
    ]


def test_parse_hierarchy_and_text() -> None:
    rb = parse_text(SYNTHETIC)
    ids = {n.id: n for n in rb.nodes}
    assert [n.id for n in rb.nodes if n.kind == "rule"] == ["A 1.1.1", "A 1.1.2", "A 1.1.3", "EV 1.1.1", "EV 1.1.10"]
    assert ids["A 1.1.2"].parent_id == "A 1.1"
    assert ids["A 1.1"].parent_id == "A 1"
    assert ids["A 1"].parent_id == "A"
    assert ids["EV 1.1.10"].text.startswith("A glued-on id")
    assert ids["EV 1.1.1"].tags == ["EV"]
    assert "­" not in ids["A 1.1.3"].text and "Performance" in ids["A 1.1.3"].text
    assert not rb.issues


def test_pages_and_footers_removed() -> None:
    rb = parse_text(SYNTHETIC)
    assert rb.total_pages == 4
    assert all("Formula Student Rules" not in n.text for n in rb.nodes)
    assert next(n for n in rb.nodes if n.id == "A 1.1.1").page == 4


def test_tables_figures_refs() -> None:
    rb = parse_text(SYNTHETIC)
    ids = {n.id: n for n in rb.nodes}
    assert ids["A 1.1.2"].has_table and ids["A 1.1.2"].table_ids == [1]
    assert ids["A 1.1.3"].figure_refs == [2] and not ids["A 1.1.3"].has_table
    edges = {(e.src, e.dst, e.resolved) for e in rb.edges}
    assert ("A 1.1.1", "A 1.1.2", True) in edges
    assert ("A 1.1.1", "EV 1.1.1", True) in edges
    assert not any(e.src == "A 1.1.2" for e in rb.edges)  # "A 1.5 mm" is not a reference


def test_changelog_and_abbreviations() -> None:
    rb = parse_text(SYNTHETIC)
    cl = {(c.rule_id, c.version) for c in rb.changelog}
    assert ("A 1.1.2", "1.0") in cl and ("EV 1.1", "1.1") in cl and (None, "1.0") in cl
    assert "wrapped description" in next(c for c in rb.changelog if c.rule_id == "A 1.1.3").change
    assert dict(rb.abbreviations)["FOO"] == "Foo Bar Baz"
