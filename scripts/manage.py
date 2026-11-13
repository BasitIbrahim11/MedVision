"""MedVision maintenance CLI.

backend/.venv/bin/python scripts/manage.py init-db
backend/.venv/bin/python scripts/manage.py ingest-medlineplus [path/to/mplus_topics.xml]
backend/.venv/bin/python scripts/manage.py ingest-pubmed "community acquired pneumonia" --max 30
backend/.venv/bin/python scripts/manage.py purge-expired
backend/.venv/bin/python scripts/manage.py verify-weights
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.core.db import init_db  # noqa: E402


def cmd_ingest_medlineplus(path: str | None) -> None:
    from app.services.knowledge_ingest import ingest_medlineplus

    if path is None:
        files = sorted((get_settings().data_dir / "knowledge").glob("mplus_topics_*.xml"))
        if not files:
            raise SystemExit(
                "No MedlinePlus XML in data/knowledge (see COMMANDS.md for the download command)"
            )
        path = str(files[-1])
    print(f"indexed {ingest_medlineplus(path)} topics from {path}")


def cmd_verify_weights() -> None:
    model_dir = get_settings().model_dir
    lock = json.loads((model_dir / "weights.lock.json").read_text())
    bad = []
    for rel, digest in lock.items():
        p = model_dir / rel
        h = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        if h != digest:
            bad.append(rel)
    print(f"{len(lock) - len(bad)}/{len(lock)} weight files match weights.lock.json")
    if bad:
        raise SystemExit(f"mismatch: {bad}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db")
    m = sub.add_parser("ingest-medlineplus")
    m.add_argument("path", nargs="?")
    p = sub.add_parser("ingest-pubmed")
    p.add_argument("query")
    p.add_argument("--max", type=int, default=20)
    sub.add_parser("purge-expired")
    sub.add_parser("verify-weights")
    args = ap.parse_args()
    init_db()
    if args.cmd == "ingest-medlineplus":
        cmd_ingest_medlineplus(args.path)
    elif args.cmd == "ingest-pubmed":
        from app.services.knowledge_ingest import ingest_pubmed_query

        print(f"indexed {ingest_pubmed_query(args.query, args.max)} PubMed records")
    elif args.cmd == "purge-expired":
        from app.services.retention import purge_expired

        print(f"purged {purge_expired()} studies")
    elif args.cmd == "verify-weights":
        cmd_verify_weights()


if __name__ == "__main__":
    main()
