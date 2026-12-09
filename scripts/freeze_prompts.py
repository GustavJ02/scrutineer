#!/usr/bin/env python3
"""Freeze the prompts before the test split is run.

    python scripts/freeze_prompts.py            # render every prompt and tool schema, write configs/prompt_freeze.json
    python scripts/freeze_prompts.py --check    # compare the current prompts with the freeze; exit 1 and list what changed

Records the current git commit, a hash of every rendered prompt (and of the whole set) and the index fingerprint. Refuses to freeze while any file
that decides a prompt has uncommitted changes (the recorded commit would not contain what was frozen), unless --allow-dirty.
Commit configs/prompt_freeze.json afterwards. From then on the runner refuses to run test-split questions when the prompts differ
(override: run_experiment.py --allow-unfrozen, which is logged). Refreezing is a deliberate act: do it only before test runs
start, and say so in the report.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scrutineer.freeze import FREEZE_PATH, check, dirty_sources, open_rules, write_freeze


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out", type=Path, default=FREEZE_PATH, help="freeze file (default configs/prompt_freeze.json)")
    a = ap.parse_args()
    rules = open_rules()
    if a.check:
        s = check(None, rules, a.out)
        print(("OK: " if s.ok else "NOT OK: ") + s.explain() + f" (frozen at commit {s.frozen_commit})")
        return 0 if s.ok else 1
    dirty = dirty_sources()
    if dirty and not a.allow_dirty:
        print("refusing to freeze: these files that decide the prompts have uncommitted changes:\n  " + "\n  ".join(dirty)
              + "\nCommit them first (or use --allow-dirty, which records a commit that does not contain the frozen prompts).")
        return 1
    doc = write_freeze(rules, a.out)
    print(f"froze {len(doc['prompts'])} prompts and {len(doc['tools'])} tool schemas at commit {doc['commit']}\n"
          f"frozen_hash {doc['frozen_hash']}\nindex fingerprint {doc['index_fingerprint']}\nwritten to {a.out}; commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
