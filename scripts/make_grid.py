#!/usr/bin/env python3
"""Generate configs/experiments/grid_*.yaml from configs/grid.yaml.  --check exits 1 if the files are out of date."""

from __future__ import annotations

import argparse
import sys

from scrutineer.config import CONFIGS
from scrutineer.grid import generate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="do not write; fail if the generated files differ from the committed ones")
    a = ap.parse_args()
    out = CONFIGS / "experiments"
    files = generate()
    stale = [n for n, text in files.items() if not (out / n).exists() or (out / n).read_text() != text]
    extra = [p.name for p in out.glob("grid_*.yaml") if p.name not in files]
    if a.check:
        if stale or extra:
            print("out of date:", stale, "stale files:", extra)
            sys.exit(1)
        print(f"{len(files)} grid configs up to date")
        return
    for n, text in files.items():
        (out / n).write_text(text)
    for n in extra:
        (out / n).unlink()
    print(f"wrote {len(files)} grid configs to {out}" + (f", removed {len(extra)} stale" if extra else ""))


if __name__ == "__main__":
    main()
