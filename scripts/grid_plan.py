#!/usr/bin/env python3
"""What the grid will cost or take, per cell and per pass:  python scripts/grid_plan.py [--stage first|second|all]

API cells: estimated cost from the config prices (labelled UNVERIFIED unless the model config says they were checked), from the token profile measured on the dev split for that model (Haiku's as a proxy where a model has none).
Local cells: single-stream hours from the decode/prefill speeds in the model configs (UNMEASURED guesses), with an
output-token multiplier that is also a guess. Questions are counted with the grid's own filters (verified only).
"""

from __future__ import annotations

import argparse

from scrutineer.grid import plan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", help="only this pass (first, second, all)")
    a = ap.parse_args()
    cells, totals = plan(a.stage)
    print("| experiment | pass | repeats | runs | estimate |\n|---|---|---|---|---|")
    for c in cells:
        e = c["estimate"]
        if e is None:
            what = "no measured profile"
        elif "cost_usd" in e:
            what = f"${e['cost_usd']:.2f}" + (" OVER CAP" if e["over_budget"] else "")
        elif "single_stream_hours" in e:
            what = f"{e['single_stream_hours']:.1f} h single-stream"
        else:
            what = "set speeds in the model config"
        print(f"| {c['name']} | {c['stage']} | {c['repeats']} | {e['runs'] if e else '?'} | {what} |")
    print()
    for t in totals:
        if t["local"]:
            print(f"local, pass {t['stage']}: {t['cells']} cells, {t['runs']} runs, {t['hours']:.0f} h single-stream (UNMEASURED speeds)")
        else:
            print(f"API, pass {t['stage']}: {t['cells']} cells, {t['runs']} runs, ${t['cost_usd']:.2f} ({'prices verified' if t['prices_verified'] else 'UNVERIFIED prices'}, token profiles from the dev-split runs of each model)"
                  + (f"; {t['over_budget']} cells over their cap" if t["over_budget"] else ""))
        if t["missing"]:
            print(f"  {t['missing']} cells without a measured profile")


if __name__ == "__main__":
    main()
