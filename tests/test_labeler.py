from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
from synthetic import SYNTHETIC

from scrutineer.eval.benchmark import Label, Question
from scrutineer.eval.fable import attach, parse_fable_jsonl, quote_in_rule, verify_against_rulebook
from scrutineer.eval.labels import annotation, pairwise_agreement, render_pairwise
from scrutineer.eval.triage import categorize, render_triage
from scrutineer.retrieval.index import RuleIndex
from scrutineer.verdicts import DEFINITIONS, Verdict

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("labeler_guard", REPO / ".claude" / "hooks" / "labeler_guard.py")
guard = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(guard)  # type: ignore[union-attr]


def call(tool: str, **inp: str) -> tuple[bool, str]:
    return guard.decide({"tool_name": tool, "tool_input": inp, "cwd": str(REPO)}, REPO)


# --------------------------------------------------------------------------------------------- the sandbox guard
@pytest.mark.parametrize("path", ["benchmark/questions/seed.jsonl", "data/review_seed.md", "data/labels_fable.jsonl",
                                  "data/labeling_triage.md", "runs", "/etc/passwd", "CLAUDE.md", "tests/test_seed.py",
                                  "data/labeler/../review_seed.md", "data/labeler/q/../../review_seed.md",
                                  "../report/benchmark/questions/seed.jsonl", ".git/config"])
def test_guard_blocks_reading_anything_outside_the_workspace(path: str) -> None:
    assert call("Read", file_path=path)[0] is False
    assert call("Read", file_path=str(REPO / path))[0] is False
    assert call("Grep", pattern="allowed", path=path)[0] is False


def test_guard_allows_the_workspace_only() -> None:
    assert call("Read", file_path="data/labeler/q/t2-01.md")[0]
    assert call("Read", file_path=str(REPO / "data/labeler/rulebook.txt"))[0]
    assert call("Grep", pattern="Tire warmers", path="data/labeler/")[0]
    assert call("Grep", pattern="x", path="data/labeler/q")[0]
    assert call("Glob", pattern="q/*.md", path="data/labeler")[0]
    assert not call("Grep", pattern="allowed")[0]  # no path = the whole project
    assert not call("Glob", pattern="**/*.jsonl")[0]
    assert not call("Glob", pattern="../../benchmark/*", path="data/labeler")[0]
    assert not call("Glob", pattern="/home/**", path="data/labeler")[0]


def test_guard_symlink_escape_is_blocked(tmp_path: Path) -> None:
    work = tmp_path / "data" / "labeler"
    work.mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("draft labels")
    (work / "link.txt").symlink_to(tmp_path / "secret.txt")
    ok, _ = guard.decide({"tool_name": "Read", "tool_input": {"file_path": str(work / "link.txt")}, "cwd": str(tmp_path)}, tmp_path)
    assert ok is False  # the symlink resolves outside the workspace


@pytest.mark.parametrize("cmd", [
    '.venv/bin/python scripts/rule_cli.py get "T 11.8.3"', ".venv/bin/python scripts/rule_cli.py get T",
    '.venv/bin/python scripts/rule_cli.py follow "EV 4.3.6"',
    '.venv/bin/python scripts/rule_cli.py search "tire warmers" --k 8 --part T --bm25',
    ".venv/bin/python scripts/rule_cli.py search shutdown --bm25",
    "pdftotext -layout -f 27 -l 28 data/FS_Rules_2027_v1.1.pdf -",
    'grep -n -i -C 3 -e "tire warmer" data/labeler/rulebook.txt', "grep -c -i warmers data/labeler/rulebook.txt",
    "grep -n -w -e TSAC -e TSMS data/labeler/rulebook.txt", "grep -F -n shutdown data/labeler/q/t2-01.md",
])
def test_guard_allows_exactly_the_lookup_commands(cmd: str) -> None:
    assert call("Bash", command=cmd) == (True, "")


@pytest.mark.parametrize("cmd", [
    "cat benchmark/questions/seed.jsonl", "ls data", "git show HEAD:benchmark/questions/seed.jsonl", "grep -r allowed .",
    ".venv/bin/python scripts/rule_cli.py get T; cat data/review_seed.md", ".venv/bin/python scripts/rule_cli.py get T | cat",
    ".venv/bin/python scripts/rule_cli.py get $(cat data/review_seed.md)", ".venv/bin/python scripts/rule_cli.py get T > x",
    '.venv/bin/python scripts/rule_cli.py search "a" --out data/x', ".venv/bin/python scripts/rule_cli.py search --bm25",
    ".venv/bin/python scripts/rule_cli.py get", ".venv/bin/python scripts/rule_cli.py review_sheet",
    ".venv/bin/python scripts/review_sheet.py benchmark/questions/seed.jsonl", ".venv/bin/python -c 'print(1)'",
    "python3 scripts/import_labels.py data/x", "pdftotext data/FS_Rules_2027_v1.1.pdf -",
    "pdftotext -layout -f 1 -l 2 benchmark/questions/seed.jsonl -", "pdftotext -layout -f 1 -l 2 data/FS_Rules_2027_v1.1.pdf out.txt",
    "pdftotext -layout -f 1 -l 2 data/FS_Rules_2027_v1.1.pdf - && cat data/review_seed.md", "echo hi", "sh -c 'cat x'",
    ".venv/bin/python scripts/rule_cli.py search `cat x`", ".venv/bin/python scripts/rule_cli.py search x --k notanumber",
    ".venv/bin/python scripts/rule_cli.py search x --part Z",
    "grep -r allowed data/labeler", "grep -rn allowed .", "grep allowed benchmark/questions/seed.jsonl",
    "grep -n allowed data/review_seed.md", "grep allowed data/labeler/../review_seed.md",
    "grep -f data/labeler/q/t2-01.md data/labeler/rulebook.txt", "grep -ni allowed data/labeler/rulebook.txt",
    "grep allowed data/labeler/rulebook.txt data/review_seed.md", "grep -e allowed", "grep", "grep -n",
    "grep -A 100 x data/labeler/rulebook.txt", "grep --include=x allowed data/labeler/rulebook.txt",
    "grep x /etc/passwd", "grep x ~/.ssh/id_rsa", "egrep x data/labeler/rulebook.txt", "rg x data/labeler/rulebook.txt",
    "grep x data/labeler/rulebook.txt | head", "grep -e 'a|b' data/labeler/rulebook.txt",
])
def test_guard_blocks_everything_else_in_bash(cmd: str) -> None:
    ok, reason = call("Bash", command=cmd)
    assert ok is False and reason


def test_guard_fails_closed_on_garbage_input(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    for raw in ("", "not json", "[1, 2]", json.dumps({"tool_name": "Read", "tool_input": "oops"})):
        monkeypatch.setattr("sys.stdin", io.StringIO(raw))
        assert guard.main() == 2
    assert "BLOCKED" in capsys.readouterr().err


def test_guard_blocks_other_tools_and_answers_allow_in_hook_format(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    for tool in ("Write", "Edit", "WebFetch", "Agent", "NotebookEdit"):
        assert call(tool, file_path="data/labeler/x")[0] is False
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_name": "Read", "tool_input": {"file_path": "data/labeler/q/a.md"}, "cwd": str(REPO)})))
    assert guard.main() == 0
    assert json.loads(capsys.readouterr().out)["hookSpecificOutput"]["permissionDecision"] == "allow"
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_name": "Read", "tool_input": {"file_path": "benchmark/questions/seed.jsonl"}, "cwd": str(REPO)})))
    assert guard.main() == 2
    assert "BLOCKED" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ the agent file
def agent_file() -> tuple[dict[str, str], str]:
    text = (REPO / ".claude" / "agents" / "rule-labeler.md").read_text()
    _, front, body = text.split("---\n", 2)
    meta = dict(re.findall(r"^(\w+):\s*(.+)$", front, flags=re.M))
    return meta, body


def test_agent_definition_is_fable_with_minimal_tools_and_the_guard_hook() -> None:
    meta, body = agent_file()
    assert meta["model"] == "fable" and meta["name"] == "rule-labeler"
    assert [t.strip() for t in meta["tools"].split(",")] == ["Read", "Grep", "Glob", "Bash"]  # no Write, Edit or web
    front = (REPO / ".claude" / "agents" / "rule-labeler.md").read_text().split("---\n")[1]
    assert "PreToolUse" in front and "labeler_guard.py" in front and "Read|Grep|Glob|Bash" in front
    assert "|| exit 2" in front  # fail closed if the guard cannot start
    assert (REPO / ".claude" / "hooks" / "labeler_guard.py").exists()
    for needle in ("benchmark/", "data/review_seed", "you have not seen any", "no Write tool", "labels_fable.jsonl"):
        assert needle in body
    assert "mark" not in body.lower().split("verified")[0] or "verified" not in body  # it never talks about verifying


def test_agent_definitions_match_the_shared_verdict_definitions() -> None:
    _, body = agent_file()
    for v in Verdict:
        assert f"- {v.value}: {DEFINITIONS[v]}" in body, v


def test_agent_output_format_matches_the_parser() -> None:
    from scrutineer.eval.fable import CONFIDENCE, FLAG_TYPES, RECOMMENDATIONS

    _, body = agent_file()
    for word in (*FLAG_TYPES, *CONFIDENCE, *RECOMMENDATIONS, "proposed_fix", "confidence_reason", "evidence"):
        assert word in body, word


# ------------------------------------------------------------------------------------- parsing and verification
def q(qid: str, tier: int, verdict: str | None, gold: list[str], answer: str = "x", **kw: object) -> Question:
    return Question(id=qid, tier=tier, question=f"Q {qid}?", gold_verdict=verdict, gold_answer=answer,  # type: ignore[arg-type]
                    gold_rule_ids=gold, source="claude_draft", **kw)  # type: ignore[arg-type]


QS = [q("q1", 2, "allowed", ["A 1.1.1"]), q("q2", 1, None, ["A 1.1.3"], "25 mm"), q("q3", 3, "not_specified", []),
      q("q4", 2, "not_allowed", ["EV 1.1.1"])]


def line(**kw: object) -> str:
    base = {"id": "q1", "verdict": "allowed", "short_answer": "", "rule_ids": ["A 1.1.1"],
            "evidence": [{"rule_id": "A 1.1.1", "quote": "see A 1.1.2"}], "confidence": "high",
            "confidence_reason": "clear", "flags": [], "recommendation": "keep", "proposed_fix": None}
    return json.dumps({**base, **kw})


def test_parse_validates_and_normalises() -> None:
    text = "\n".join(["```json", line(), line(id="q2", verdict=None, short_answer="25.0 mm", rule_ids=["a 1.1.3"], evidence=[]),
                       line(id="q3", verdict="not_specified", rule_ids=[], evidence=[], confidence="low",
                            flags=[{"type": "two_readings", "detail": "x"}]), "```"])
    labels, problems = parse_fable_jsonl(text, QS)
    assert problems == [] and set(labels) == {"q1", "q2", "q3"}
    assert labels["q2"].verdict is None and labels["q2"].rule_ids == ["A 1.1.3"] and labels["q2"].short_answer == "25.0 mm"
    assert labels["q3"].flags[0]["type"] == "two_readings"
    bad = "\n".join([line(id="zz"), line(verdict="maybe"), line(confidence="certain"), line(recommendation="skip"),
                     line(verdict=None), line(flags=[{"type": "weird", "detail": ""}]), "not json", line(id="q4", verdict=None, recommendation="drop", rule_ids=[], evidence=[])])
    labels, problems = parse_fable_jsonl(bad, QS)
    assert set(labels) == {"q4"} and labels["q4"].verdict is None and labels["q4"].recommendation == "drop"  # a drop needs no verdict
    assert len(problems) == 7 and any("no verdict but recommendation keep" in p for p in problems)
    tier1, _ = parse_fable_jsonl(line(id="q2", verdict="allowed", short_answer="25 mm"), QS)
    assert tier1["q2"].verdict is None  # lookups have no verdict whatever the agent wrote


def test_quotes_are_verified_against_the_rule_text(index: RuleIndex) -> None:
    assert quote_in_rule("Cells are glued", "Cells are glued, see the FOO.")
    assert quote_in_rule("cells   ARE glued ... the FOO", "Cells are glued, see the FOO.")
    assert quote_in_rule("“Cells” are glued", "‘Cells’ are glued")
    assert not quote_in_rule("Cells are welded", "Cells are glued, see the FOO.") and not quote_in_rule("", "anything")
    labels, _ = parse_fable_jsonl("\n".join([
        line(evidence=[{"rule_id": "A 1.1.1", "quote": "see A 1.1.2"}]),
        line(id="q4", verdict="not_allowed", rule_ids=["EV 1.1.1", "Z 9.9.9"],
             evidence=[{"rule_id": "EV 1.1.1", "quote": "Cells are welded"}, {"rule_id": "A 1.1.1", "quote": "see A 1.1.2"}])]), QS)
    problems = verify_against_rulebook(labels, index.con)
    assert labels["q1"].quote_problems == []
    assert any("quote not found in EV 1.1.1" in p for p in labels["q4"].quote_problems)
    assert any("Z 9.9.9 is not a rule" in p for p in labels["q4"].quote_problems)
    assert any("A 1.1.1, which is not among the cited" in p for p in labels["q4"].quote_problems)
    assert len(problems) == len(labels["q4"].quote_problems) == 3


# ----------------------------------------------------------------------------------------- triage and agreement
def fl(qid: str, **kw: object):  # type: ignore[no-untyped-def]
    labels, problems = parse_fable_jsonl(line(id=qid, **kw), QS)
    assert not problems, problems
    return labels[qid]


def test_triage_classes_and_precedence() -> None:
    a = QS[0]
    assert categorize(a, fl("q1"))[0] == "A"
    assert categorize(a, fl("q1", confidence="medium"))[0] == "B"
    assert categorize(a, fl("q1", flags=[{"type": "vehicle_class", "detail": "x"}]))[0] == "B"
    assert categorize(a, fl("q1", rule_ids=["A 1.1.1", "A 1.1.2"]))[0] == "B"  # agrees, but the rule set differs
    assert categorize(a, fl("q1", verdict="not_allowed"))[0] == "C"
    assert categorize(a, fl("q1", verdict="not_allowed", recommendation="fix", proposed_fix="state the class"))[0] == "D"  # D wins
    assert categorize(a, fl("q1", verdict=None, recommendation="drop"))[0] == "D"
    t1 = QS[1]
    assert categorize(t1, fl("q2", verdict=None, short_answer="25.0 millimetres", rule_ids=["A 1.1.3"]))[0] == "A"
    assert categorize(t1, fl("q2", verdict=None, short_answer="30 mm", rule_ids=["A 1.1.3"]))[0] == "C"
    unverified = fl("q1")
    unverified.quote_problems = ["quote not found in A 1.1.1: 'x'"]
    assert categorize(a, unverified)[0] == "B"
    uncited = fl("q1")
    uncited.quote_problems = ["evidence for A 1.1.2, which is not among the cited rule_ids"]
    assert categorize(a, uncited)[0] == "A"  # quoting a rule it did not list is a note, not a failed check


def test_triage_report_content(index: RuleIndex) -> None:
    qs = [q("q1", 2, "allowed", ["A 1.1.1"]), q("q4", 2, "not_allowed", ["EV 1.1.1"]), q("q3", 3, "not_specified", [])]
    labels, _ = parse_fable_jsonl("\n".join([
        line(), line(id="q4", verdict="allowed", rule_ids=["EV 1.1.1"], evidence=[{"rule_id": "EV 1.1.1", "quote": "Cells are glued"}]),
        line(id="q3", verdict=None, rule_ids=[], evidence=[], recommendation="drop", proposed_fix="Say which class.",
             flags=[{"type": "vehicle_class", "detail": "EV or CV?"}], confidence="low", confidence_reason="depends on the class")]), qs)
    verify_against_rulebook(labels, index.con)
    text = render_triage(qs, labels, ["q9"], "## Agreement\n(stats)", ["a note"])
    sections = re.split(r"^## ", text, flags=re.M)
    by_title = {s.split("\n", 1)[0]: s for s in sections}
    assert "### q1" in by_title["A. Agrees, high confidence, no flags: quick check"]
    c = by_title["C. Disagrees with the draft: careful check"]
    assert "### q4" in c and "verdict allowed vs draft not_allowed" in c and '"Cells are glued"' in c and "| verdict | not_allowed | allowed |" in c
    d = by_title["D. The labeler recommends fixing or dropping the question: your decision"]
    assert "### q3" in d and "Proposed fix: Say which class." in d and "`vehicle_class`: EV or CV?" in d
    assert "Reserved for your own blind labelling" in text and "q9" in text and "- a note" in text and "(stats)" in text
    assert "Labelled by the agent: 3" in text


def test_pairwise_agreement_between_draft_gustav_and_fable() -> None:
    qs = [q("q1", 2, "allowed", ["A 1.1.1"]), q("q2", 1, None, ["A 1.1.3"], "25 mm"), q("q4", 2, "not_allowed", ["EV 1.1.1"])]
    qs[0].labels = [Label(by="gustav", verdict="allowed", rule_ids=["A 1.1.1"]), Label(by="fable", verdict="not_allowed", rule_ids=["A 1.1.1", "A 1.1.2"])]
    qs[1].labels = [Label(by="gustav", verdict=None, short_answer="25 millimetres", rule_ids=["A 1.1.3"]), Label(by="fable", verdict=None, short_answer="30 mm", rule_ids=["A 1.1.3"])]
    qs[2].labels = [Label(by="fable", verdict="not_allowed", rule_ids=["EV 1.1.1"])]
    res = {(r.a, r.b): r for r in pairwise_agreement(qs, ["claude_draft", "gustav", "fable"])}
    assert res[("claude_draft", "gustav")].n == 2 and [v[1:] for v in res[("claude_draft", "gustav")].verdicts] == [("allowed", "allowed")]
    assert res[("claude_draft", "gustav")].tier1 == [("q2", True)]  # 25 mm = 25 millimetres
    f = res[("claude_draft", "fable")]
    assert f.n == 3 and sorted(f.verdicts) == [("q1", "allowed", "not_allowed"), ("q4", "not_allowed", "not_allowed")]
    assert f.tier1 == [("q2", False)] and sorted(round(j, 2) for _, j, _ in f.ids) == [0.5, 1.0, 1.0]
    g = res[("gustav", "fable")]
    assert g.n == 2 and g.verdicts == [("q1", "allowed", "not_allowed")]  # only questions both labelled
    text = render_pairwise(list(res.values()))
    assert "claude_draft vs gustav" in text and "gustav vs fable" in text and "q1: `allowed` vs `not_allowed`" in text
    assert annotation(qs[0], "nobody") is None
    author = q("q9", 2, "allowed", ["A 1.1.1"])
    author.source = "author"
    assert annotation(author, "claude_draft") is None  # the draft side exists only for claude_draft questions
    assert pairwise_agreement([], ["claude_draft", "gustav"])[0].n == 0 and "| 0 |" in render_pairwise(pairwise_agreement([], ["claude_draft", "gustav"]))


def test_attach_stores_categories_only() -> None:
    qs = [q("q1", 2, "allowed", ["A 1.1.1"])]
    labels, _ = parse_fable_jsonl(line(flags=[{"type": "other", "detail": "secret rule quote here"}], proposed_fix="wording"), qs)
    attach(qs, labels)
    lab = qs[0].labels[0]
    assert lab.by == "fable" and lab.flags == ["other"] and lab.confidence == "high" and lab.recommendation == "keep"
    dumped = qs[0].model_dump_json()
    assert "secret rule quote" not in dumped and "wording" not in dumped and "A 1.1.2" not in dumped  # no quotes or details in the benchmark file
    assert qs[0].gold_verdict == "allowed" and qs[0].status == "draft"  # gold fields and status untouched


def test_run_labeler_helpers_and_guards() -> None:
    spec2 = importlib.util.spec_from_file_location("run_labeler", REPO / "scripts" / "run_labeler.py")
    mod = importlib.util.module_from_spec(spec2)  # type: ignore[arg-type]
    spec2.loader.exec_module(mod)  # type: ignore[union-attr]
    doc = {"type": "result", "result": "x", "total_cost_usd": 0.5}
    assert mod.extract_result("warning line\n" + json.dumps(doc) + "\n") == doc
    with pytest.raises(ValueError):
        mod.extract_result("no json here")
    assert "data/labeler/q/t2-01.md" in mod.PROMPT.format(qid="t2-01")
    low = mod.PROMPT.lower()
    assert "draft" not in low and "gold" not in low and "label" in low  # the prompt hints at nothing


def test_batch_runs_cannot_touch_the_seed_or_reserved_questions(tmp_path: Path, index: RuleIndex) -> None:
    from scrutineer.eval.labels import select_ids, write_sheets

    seed_ids, batch_ids = ["t2-01", "t2-02"], ["b1-t2-01", "b1-t2-02", "b1-t2-03"]
    sheets = [*seed_ids, *batch_ids]
    reserved = {"b1-t2-03"}
    assert select_ids(sheets, batch_ids, reserved - {"b1-t2-03"}, None) == batch_ids  # default: this file's sheets only
    assert select_ids(sheets, batch_ids, {"b1-t2-03"}, ["b1-t2-01"]) == ["b1-t2-01"]
    for bad in (["t2-01"], ["b1-t2-03"], ["b1-t2-01", "nope"]):
        with pytest.raises(ValueError):
            select_ids(sheets, batch_ids, {"b1-t2-03"}, bad)
    with pytest.raises(ValueError):  # a reserved id is refused even when it is the default selection
        select_ids(sheets, batch_ids, {"b1-t2-03"}, ["b1-t2-03"])
    # writing a batch's sheets leaves the other question file's sheets alone and skips reserved ids
    ws = tmp_path / "labeler"
    (ws / "q").mkdir(parents=True)
    (ws / "q" / "t2-01.md").write_text("SEED SHEET")
    qs = [QS[0].model_copy(update={"id": i}) for i in batch_ids]
    written = write_sheets(ws, qs, reserved, index.con)
    assert written == ["b1-t2-01", "b1-t2-02"] and (ws / "q" / "t2-01.md").read_text() == "SEED SHEET"
    assert not (ws / "q" / "b1-t2-03.md").exists()


def test_run_labeler_needs_explicit_out_for_another_question_file() -> None:
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(REPO / "scripts" / "run_labeler.py"), "--questions", "benchmark/questions/other.jsonl"],
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode != 0 and "explicit --out" in r.stderr
