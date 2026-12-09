#!/usr/bin/env python3
"""PreToolUse guard for the rule-labeler subagent: an allow-list, not a deny-list.

The labeler must be blind: it may not see the draft labels in benchmark/questions/*.jsonl, data/review_seed.md,
data/labels_*, runs/, git history, or anything else. Subagent frontmatter cannot restrict paths or commands, so this
hook (declared in the agent's frontmatter, hence active only while that subagent runs) allows exactly:

  Read / Grep / Glob   only inside data/labeler/ (the blind sheets and the rulebook text)
  Bash                 only  .venv/bin/python scripts/rule_cli.py get|follow|search ...   (read-only lookups)
                       and   pdftotext -layout -f N -l M data/FS_Rules_2027_v1.1.pdf -   (rulebook pages)
                       and   grep [-n -i -w -c -F] [-A|-B|-C N] (-e PATTERN)... FILE     (one file inside data/labeler/;
                             some Claude Code builds have no Grep tool, so this is the way to search the rulebook text)
                       with no shell metacharacters at all (no pipes, redirects, substitutions, globs).

Everything else is blocked: exit code 2 and the reason on stderr (the model sees it). The guard fails closed: a crash
or unreadable input also exits 2 (any other non-zero exit would only be a non-blocking error), and the hook command in
the agent's frontmatter ends in "|| exit 2" for the case that the guard cannot even start. Allowed calls answer with an
explicit "allow" so the subagent is not stopped by a permission prompt.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALLOWED_DIR = ROOT / "data" / "labeler"
FORBIDDEN_CHARS = re.compile(r"[;&|<>`$(){}\\\n\r*?~#!\[\]]")
PYTHON = {".venv/bin/python", "python", "python3"}
PDF = "data/FS_Rules_2027_v1.1.pdf"
SAFE_TOKEN = re.compile(r"^[^\s;&|<>`$(){}\\*?~#!\[\]]+$")


def _inside(path_str: str, cwd: Path, root: Path) -> bool:
    if not path_str:
        return False
    p = Path(path_str)
    p = p if p.is_absolute() else cwd / p
    try:
        return (root / "data" / "labeler").resolve() in [*p.resolve().parents, p.resolve()]
    except OSError:
        return False


def _check_grep(t: list[str]) -> str | None:
    i, patterns = 1, 0
    while i < len(t) and t[i].startswith("-"):
        f = t[i]
        if f in {"-n", "-i", "-w", "-c", "-F"}:
            i += 1
        elif f in {"-A", "-B", "-C"} and i + 1 < len(t) and t[i + 1].isdigit() and len(t[i + 1]) <= 2:
            i += 2
        elif f == "-e" and i + 1 < len(t):
            patterns, i = patterns + 1, i + 2
        else:
            return f"grep flag {f!r} is not allowed (allowed: -n -i -w -c -F, -A/-B/-C N, -e PATTERN; one flag per word)"
    if patterns == 0:
        if i >= len(t):
            return "usage: grep [flags] PATTERN data/labeler/<file>"
        i += 1  # the pattern
    files = t[i:]
    if len(files) != 1:
        return "grep needs exactly one file inside data/labeler/"
    return None if _inside(files[0], ROOT, ROOT) else "grep may only read files inside data/labeler/"


def _check_bash(cmd: str) -> str | None:
    """None if the command is allowed, else the reason."""
    if FORBIDDEN_CHARS.search(cmd):
        return "shell metacharacters are not allowed"
    try:
        t = shlex.split(cmd)
    except ValueError:
        return "unparseable command"
    if t and t[0] == "grep":
        return _check_grep(t)
    if len(t) >= 3 and t[0] in PYTHON and t[1] == "scripts/rule_cli.py":
        sub, rest = t[2], t[3:]
        if sub in ("get", "follow"):
            return None if len(rest) == 1 and not rest[0].startswith("-") else f"usage: rule_cli.py {sub} <rule id>"
        if sub == "search":
            if not rest or rest[0].startswith("-"):
                return "usage: rule_cli.py search <query> [--k N] [--part P] [--bm25]"
            i = 1
            while i < len(rest):
                if rest[i] == "--bm25":
                    i += 1
                elif rest[i] == "--k" and i + 1 < len(rest) and rest[i + 1].isdigit():
                    i += 2
                elif rest[i] == "--part" and i + 1 < len(rest) and rest[i + 1] in {"A", "T", "CV", "EV", "IN", "S", "D"}:
                    i += 2
                else:
                    return f"unexpected argument {rest[i]!r}"
            return None
        return "only get, follow and search are allowed"
    if (len(t) == 8 and t[:3] == ["pdftotext", "-layout", "-f"] and t[3].isdigit() and t[4] == "-l" and t[5].isdigit()
            and len(t[3]) <= 3 and len(t[5]) <= 3 and t[6] == PDF and t[7] == "-"):
        return None
    return ("only '.venv/bin/python scripts/rule_cli.py get|follow|search ...', "
            "'pdftotext -layout -f N -l M data/FS_Rules_2027_v1.1.pdf -' and 'grep ... <file in data/labeler/>' are allowed")


def decide(payload: dict, root: Path = ROOT) -> tuple[bool, str]:  # type: ignore[type-arg]
    tool, inp = payload.get("tool_name", ""), payload.get("tool_input") or {}
    cwd = Path(payload.get("cwd") or root)
    where = "data/labeler/"
    if tool == "Read":
        ok = _inside(str(inp.get("file_path", "")), cwd, root)
        return ok, "" if ok else f"Read is only allowed inside {where}"
    if tool in ("Grep", "Glob"):
        ok = _inside(str(inp.get("path", "")), cwd, root)  # an omitted path would mean the whole project: not allowed
        if tool == "Glob":
            pat = str(inp.get("pattern", ""))
            ok = ok and ".." not in pat and not pat.startswith(("/", "~"))
        return ok, "" if ok else f"{tool} needs an explicit path inside {where} (and no '..' or absolute pattern)"
    if tool == "Bash":
        reason = _check_bash(str(inp.get("command", "")))
        return reason is None, reason or ""
    return False, f"tool {tool!r} is not allowed for the labeler"


def main() -> int:
    """Fail closed: any error, including unreadable input, blocks the call (exit 2); only exit 2 blocks."""
    try:
        ok, reason = decide(json.load(sys.stdin))
    except Exception as e:  # noqa: BLE001
        print(f"BLOCKED by the labeler sandbox: guard error {type(e).__name__}", file=sys.stderr)
        return 2
    if not ok:
        print(f"BLOCKED by the labeler sandbox: {reason}. Work only from data/labeler/ and the rule lookup CLI.",
              file=sys.stderr)
        return 2
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                             "permissionDecisionReason": "inside the labeler sandbox"}}))
    return 0


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())
