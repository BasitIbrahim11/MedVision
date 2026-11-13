"""Bulk indexing jobs for the evidence store."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.db import session_scope
from app.db_models import KnowledgeSource
from app.rag import medlineplus, pubmed, store

log = logging.getLogger("medvision.ingest")


def ingest_medlineplus(xml_path: str) -> int:
    docs = medlineplus.parse_topics_xml(Path(xml_path))
    with session_scope() as db:
        n = store.upsert(db, docs)
    log.info("indexed %d MedlinePlus topics (%d chunks)", len(docs), n)
    return len(docs)


def ingest_pubmed_query(query: str, max_results: int = 20) -> int:
    ids = list(
        dict.fromkeys(
            pubmed.search(query, "guideline", max_results // 3 or 1)
            + pubmed.search(query, "synthesis", max_results // 3 or 1)
            + pubmed.search(query, "any", max_results)
        )
    )[:max_results]
    docs = pubmed.fetch(ids)
    with session_scope() as db:
        store.upsert(db, docs)
    log.info("indexed %d PubMed records for %r", len(docs), query)
    return len(docs)


def ensure_medlineplus_index() -> None:
    """Index the newest MedlinePlus XML in data/knowledge if no MedlinePlus topic is indexed yet."""
    try:
        with session_scope() as db:
            indexed = db.scalar(
                select(func.count())
                .select_from(KnowledgeSource)
                .where(KnowledgeSource.source == "medlineplus")
            )
        files = sorted((get_settings().data_dir / "knowledge").glob("mplus_topics_*.xml"))
        if indexed or not files:
            if not files:
                log.warning("knowledge base empty and no MedlinePlus XML in data/knowledge (see COMMANDS.md)")
            return
        log.info("knowledge base empty: indexing %s", files[-1].name)
        ingest_medlineplus(str(files[-1]))
    except Exception:
        log.exception("automatic MedlinePlus indexing failed")
