"""Distill a compact local judge from logged `judge_log` teacher decisions (Review 3).

    python -m scripts.distill_judge
    python -m scripts.distill_judge --export-jsonl data/distill_train.jsonl --no-embed
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.db import Database, get_db
from app.llm.factory import make_embedder
from app.pipeline.local_judge import DistilledJudge, export_judge_jsonl, judge_log_counts


def main() -> int:
    s = get_settings()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=None, help="SQLite DB path (default from Settings)")
    ap.add_argument("--out", type=Path, default=None, help="output model JSON path")
    ap.add_argument("--export-jsonl", type=Path, default=None, help="optional raw JSONL export for external training")
    ap.add_argument("--no-embed", action="store_true", help="skip embeddings; lexical+structural features only")
    ap.add_argument("--min-rows", type=int, default=2, help="minimum parse_ok=1 rows per head")
    args = ap.parse_args()

    db = Database(args.db) if args.db else get_db()
    counts = judge_log_counts(db)
    print(f"judge_log counts (parse_ok=1): {counts}")

    if args.export_jsonl:
        n = export_judge_jsonl(db, args.export_jsonl)
        print(f"exported {n} teacher rows -> {args.export_jsonl}")

    embedder = None if args.no_embed else make_embedder(settings=s, db=db)
    model = DistilledJudge.train_from_db(db, embedder=embedder, min_rows=args.min_rows)
    out = model.save(args.out or s.distilled_judge_path)
    print(f"saved distilled local judge -> {out}")
    print(json.dumps({k: h.metrics for k, h in model.heads.items()}, indent=2))
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())

