#!/usr/bin/env python3
"""Rulebook PDF -> data/rulebook.db (+ data/extraction_report.md).

Extraction, then embedding (skip with --no-embed).
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import yaml

from scrutineer.retrieval.settings import RetrievalSettings
from scrutineer.rulebook.overrides import apply_overrides, load_overrides
from scrutineer.rulebook.parser import parse_pdf
from scrutineer.rulebook.report import analyse, render_markdown, summary
from scrutineer.rulebook.store import sha256_file, write_db

ROOT = Path(__file__).resolve().parents[1]
RULEBOOK_VERSION = "FS-2027-v1.1"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdf", type=Path, default=ROOT / "data" / "FS_Rules_2027_v1.1.pdf")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "rulebook.db")
    ap.add_argument("--retrieval", type=Path, default=ROOT / "configs" / "retrieval" / "default.yaml")
    ap.add_argument("--overrides", type=Path, default=ROOT / "data" / "table_overrides.yaml",
                    help="reviewed text overrides for garbled tables/formulas (optional; only reviewed: true entries apply)")
    ap.add_argument("--no-embed", action="store_true", help="extraction only (no torch needed)")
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
    if args.overrides.exists():
        report = apply_overrides(rb, load_overrides(args.overrides))
        meta["table_overrides_sha256"] = sha256_file(args.overrides)
        meta["table_overrides_applied"] = ",".join(report.applied)
        print(f"overrides: {len(report.applied)} applied, {len(report.skipped_unreviewed)} unreviewed skipped")
        for w in report.warnings:
            print(f"  WARNING {w}")
    settings = RetrievalSettings(**yaml.safe_load(args.retrieval.read_text()))
    write_db(rb, args.db, meta, settings.expand_abbreviations)
    embedder = None
    if not args.no_embed:
        from scrutineer.retrieval.embeddings import E5Embedder
        from scrutineer.retrieval.index import embed_rules

        embedder = E5Embedder(settings)
        n = embed_rules(args.db, embedder, settings, embedder.versions())
        print(f"embedded {n} rules with {settings.embedding_model}@{settings.embedding_revision[:8]}")
    count_tokens = embedder.count_tokens if embedder else None
    a = analyse(rb, count_tokens)
    args.report.write_text(render_markdown(rb, a, meta))
    print(summary(a))
    print(f"\nwrote {args.db} and {args.report}")


if __name__ == "__main__":
    main()
