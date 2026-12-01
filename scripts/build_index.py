#!/usr/bin/env python3
"""Rulebook PDF -> data/rulebook.db (+ data/extraction_report.md).

Phase 1a: extraction only. Embedding is added by the retrieval module (``--embed``).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from scrutineer.rulebook.parser import parse_pdf
from scrutineer.rulebook.report import analyse, render_markdown, summary
from scrutineer.rulebook.store import sha256_file, write_db

ROOT = Path(__file__).resolve().parents[1]
RULEBOOK_VERSION = "FS-2027-v1.1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", type=Path, default=ROOT / "data" / "FS_Rules_2027_v1.1.pdf")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    ap.add_argument("--report", type=Path, default=ROOT / "data" / "extraction_report.md")
    args = ap.parse_args()
    if not args.pdf.exists():
        raise SystemExit(f"{args.pdf} not found. Download the rulebook PDF yourself (see README).")

    rb = parse_pdf(args.pdf)
    ver = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True).stderr.splitlines()[0]
    meta = {
        "rulebook_version": RULEBOOK_VERSION,
        "pdf_sha256": sha256_file(args.pdf),
        "pdf_pages": str(rb.total_pages),
        "extractor": ver,
    }
    write_db(rb, args.db, meta)
    count_tokens = None
    try:  # token counting needs the (optional) embed extra
        from scrutineer.retrieval.embeddings import E5Embedder

        count_tokens = E5Embedder.default().count_tokens
    except Exception:
        pass
    a = analyse(rb, count_tokens)
    args.report.write_text(render_markdown(rb, a, meta))
    print(summary(a))
    print(f"\nwrote {args.db} and {args.report}")


if __name__ == "__main__":
    main()
