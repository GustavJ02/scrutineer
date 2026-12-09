#!/usr/bin/env python3
"""Draw the slots and rule packets for a new batch of benchmark questions (see src/scrutineer/eval/drafting.py).

    python scripts/sample_rules.py [--prefix b1] [--seed 1] [--reserve-fraction 0.2] [--preset b1|b2] [--existing FILE ...]

Writes data/drafting/packets_<prefix>.jsonl (rule text: never commit) and the reserved ids for the author's blind
labelling (data/labeler_reserved_<prefix>.txt, ids only). The reserved sample is drawn from the slot ids before any
question exists, so it cannot depend on how a question turned out.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from scrutineer.eval.benchmark import load_questions
from scrutineer.eval.drafting import B2_ORDINARY_PLAN, build_hunt_slots, build_slots, draw_reserved, summary

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prefix", default="b1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reserve-fraction", type=float, default=0.2)
    ap.add_argument("--existing", type=Path, nargs="*", default=[ROOT / "benchmark" / "questions" / "seed.jsonl"],
                    help="question files whose gold rules are excluded from the new batch")
    ap.add_argument("--preset", choices=["b1", "b2"], default="b1",
                    help="b1: the 80-question plan. b2: 6 ordinary slots plus 16 chapter-sized hunts for a genuine not_specified")
    a = ap.parse_args()
    con = sqlite3.connect(ROOT / "data" / "rulebook.db")
    used = {r for q in load_questions(a.existing) for r in q.gold_rule_ids}
    if a.preset == "b2":
        slots = build_slots(con, used, a.seed, a.prefix, plan=B2_ORDINARY_PLAN)
        nxt = {t: sum(s.tier == t for s in slots) + 1 for t in (1, 2, 3, 4)}
        slots += build_hunt_slots(con, used, a.seed, a.prefix, nxt)
    else:
        slots = build_slots(con, used, a.seed, a.prefix)
    out = ROOT / "data" / "drafting"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"packets_{a.prefix}.jsonl").write_text("".join(s.to_json() + "\n" for s in slots))
    reserved = draw_reserved(slots, a.reserve_fraction, a.seed)
    (ROOT / "data" / f"labeler_reserved_{a.prefix}.txt").write_text("\n".join(reserved) + "\n")
    print(json.dumps(summary(slots)))
    print(f"reserved for your blind labelling ({len(reserved)}): {' '.join(reserved)}")


if __name__ == "__main__":
    main()
