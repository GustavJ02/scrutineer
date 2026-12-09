#!/usr/bin/env python3
"""Write configs/estimates.yaml: measured tokens and LLM calls per question for each setup.

    python scripts/make_estimates.py runs/<closed_book> runs/<single> runs/<single_verifier> runs/<single_orchestrator> runs/<single_high_effort>

Use finished, complete runs on one model (the profile is a proxy for the others). self_consistency is derived (k x single).
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import yaml

from scrutineer.eval.estimate import ESTIMATES_PATH
from scrutineer.eval.report import load_run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ESTIMATES_PATH)
    a = ap.parse_args()
    profiles: dict[str, dict[str, object]] = {}
    models = set()
    for p in a.runs:
        r = load_run(p)
        if r.setup in profiles:
            raise SystemExit(f"two runs for setup {r.setup}")
        recs = r.records
        models.add(r.model)
        profiles[r.setup] = {
            "input_tokens": round(statistics.fmean(x["input_tokens"] for x in recs)),
            "output_tokens": round(statistics.fmean(x["output_tokens"] for x in recs)),
            "llm_calls": round(statistics.fmean(x["llm_calls"] for x in recs), 2),
            "n_records": len(recs), "run": r.run_id,
        }
    doc = {"note": ("Measured tokens and LLM calls per question (all tiers, thinking included in output). One model only, so a proxy for "
                    "other models. Regenerate with scripts/make_estimates.py. single_self_consistency is derived as k x single."),
           "measured_on": sorted(models), "profiles": dict(sorted(profiles.items()))}
    a.out.write_text(yaml.safe_dump(doc, sort_keys=False))
    print(a.out.read_text())


if __name__ == "__main__":
    main()
