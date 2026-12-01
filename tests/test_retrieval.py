from __future__ import annotations

from scrutineer.retrieval.index import RuleIndex
from scrutineer.retrieval.tools import RuleTools


def test_search_exact_id_first_and_text_match(index: RuleIndex) -> None:
    hits = index.search("what does A 1.1.3 say", 3)
    assert hits[0].id == "A 1.1.3" and hits[0].exact
    top = index.search("glued cells", 2)
    assert top[0].id in {"EV 1.1.1", "EV 1.1.10"}


def test_recall_at(index: RuleIndex) -> None:
    r = index.recall_at("table of values alpha beta", ["A 1.1.2"], ks=(1, 5))
    assert r[5] == 1.0


def test_fingerprint_is_stable(index: RuleIndex) -> None:
    assert index.fingerprint() == index.fingerprint()


def test_tools_track_seen_and_flags(index: RuleIndex) -> None:
    t = RuleTools(index)
    text, err = t.execute("get_rule", {"rule_id": "a 1.1.2"})
    assert not err and "contains a table" in text and t.seen == ["A 1.1.2"]
    text, _ = t.execute("get_rule", {"rule_id": "A 1.1.3"})
    assert "Figure 2" in text
    text, _ = t.execute("get_rule", {"rule_id": "A 1.1"})  # section returns its rules
    assert t.seen[:2] == ["A 1.1.2", "A 1.1.3"] and "A 1.1.1" in t.seen
    text, _ = t.execute("get_rule", {"rule_id": "FOO"})
    assert "Foo Bar Baz" in text
    text, _ = t.execute("get_rule", {"rule_id": "Z 9"})
    assert text.startswith("No rule")
    text, _ = t.execute("follow_refs", {"rule_id": "A 1.1.1"})
    assert "[A 1.1.2]" in text and "Referred to by" in text
    text, err = t.execute("get_rule", {})
    assert err
    text, err = t.execute("nope", {})
    assert err
    assert all(entry.name in {"get_rule", "follow_refs"} for entry in t.log)


def test_abbreviation_expansion_helpers() -> None:
    from scrutineer.rulebook.abbrev import abbreviations_in, expansion_line

    g = {"TSAC": "Tractive System Accumulator Container", "EV": "Electric Vehicle", "AS": "Autonomous System"}
    assert abbreviations_in("see EV 4.3 and EV5.4: the TSAC, then AS.", g) == ["TSAC", "AS"]  # rule ids ignored
    assert expansion_line("no abbreviations", g) == ""
    assert expansion_line("the TSAC", g) == "Abbreviations: TSAC = Tractive System Accumulator Container"
    assert abbreviations_in("TSACs and CASE", g) == []  # whole tokens only


def test_expansion_is_appended_to_both_indexes(index: RuleIndex) -> None:
    # The rule text only says "FOO"; the long form comes from the glossary and is searchable by BM25 and dense.
    rows = index.q("SELECT id FROM rules_fts WHERE rules_fts MATCH ?", ('"baz"',))
    assert [r[0] for r in rows] == ["EV 1.1.1"]
    assert index.search("foo bar baz", 1)[0].id == "EV 1.1.1"
    stored = index.q("SELECT text FROM nodes WHERE id='EV 1.1.1'")[0][0]
    assert "Baz" not in stored  # the rule text itself is never changed
