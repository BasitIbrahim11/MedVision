"""Knowledge base management: indexed sources, raw retrieval, PubMed ingestion."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.db import get_db
from app.core.security import require_perm
from app.db_models import KnowledgeSource, User
from app.schemas.api import IngestIn
from app.services import jobs

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.get("/stats")
def stats(_: User = Depends(require_perm("knowledge.view")), db: Session = Depends(get_db)):
    rows = db.execute(
        select(
            KnowledgeSource.source,
            KnowledgeSource.evidence_type,
            func.count(),
            func.sum(KnowledgeSource.chunks),
        ).group_by(KnowledgeSource.source, KnowledgeSource.evidence_type)
    ).all()
    return [{"source": s, "evidence_type": t, "documents": n, "chunks": int(c or 0)} for s, t, n, c in rows]


@router.get("/sources")
def sources(
    q: str | None = None,
    source: str | None = None,
    limit: int = 50,
    _: User = Depends(require_perm("knowledge.view")),
    db: Session = Depends(get_db),
):
    stmt = select(KnowledgeSource).order_by(KnowledgeSource.indexed_at.desc())
    if q:
        stmt = stmt.where(KnowledgeSource.title.ilike(f"%{q}%"))
    if source:
        stmt = stmt.where(KnowledgeSource.source == source)
    return [
        {
            "id": s.id,
            "source": s.source,
            "title": s.title,
            "url": s.url,
            "published": s.published,
            "evidence_type": s.evidence_type,
            "publication_types": s.publication_types,
            "journal": s.journal,
            "indexed_at": s.indexed_at,
        }
        for s in db.scalars(stmt.limit(min(limit, 500)))
    ]


@router.get("/search")
def search(
    q: str,
    detail: str = "balanced",
    live: bool = False,
    _: User = Depends(require_perm("knowledge.view")),
    db: Session = Depends(get_db),
):
    """Retrieval only (no generation) - shows exactly which passages an answer would be grounded in."""
    from app.rag import retrieve

    r = retrieve.gather(db, q, detail=detail, live=live)
    return {
        "query": q,
        "pubmed_query": r.pubmed_query,
        "top_score": r.top_score,
        "errors": r.live_errors,
        "evidence": [e.model_dump(mode="json") for e in r.evidence],
    }


@router.post("/ingest/pubmed", status_code=202)
def ingest_pubmed(
    body: IngestIn,
    request: Request,
    user: User = Depends(require_perm("system.configure")),  # changes the shared knowledge index
    db: Session = Depends(get_db),
):
    audit(db, "knowledge.ingest", user_id=user.id, request=request, query=body.query, n=body.max_results)
    job = jobs.enqueue(
        "llm", "app.services.knowledge_ingest.ingest_pubmed_query", body.query, body.max_results
    )
    return {"job_id": job, "query": body.query}
