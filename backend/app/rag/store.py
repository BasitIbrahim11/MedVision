"""Qdrant vector store for evidence passages."""

from __future__ import annotations

import hashlib
import re
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db_models import KnowledgeSource
from app.rag.embed import DIM, embed
from app.rag.sources import Document, classify

COLLECTION = get_settings().qdrant_collection
CHUNK_CHARS = 900
OVERLAP = 150


@lru_cache
def client() -> QdrantClient:
    url = get_settings().qdrant_url
    c = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url, timeout=30)
    if not c.collection_exists(COLLECTION):
        c.create_collection(COLLECTION, vectors_config=qm.VectorParams(size=DIM, distance=qm.Distance.COSINE))
        for key in ("source", "doc_id", "kind"):
            c.create_payload_index(COLLECTION, key, qm.PayloadSchemaType.KEYWORD)
    return c


_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def chunk(text: str) -> list[str]:
    """Greedily pack sentences into chunks of <= CHUNK_CHARS; the last sentence of each
    chunk is repeated at the start of the next (overlap) when it is short."""
    sents = [s.strip() for s in _SENT.split(text) if s and s.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    for s in sents:
        if cur and len(" ".join(cur)) + len(s) + 1 > CHUNK_CHARS:
            chunks.append(" ".join(cur))
            cur = [cur[-1]] if len(cur[-1]) <= OVERLAP else []
        cur.append(s[: CHUNK_CHARS * 2])
    if cur and (not chunks or " ".join(cur) != chunks[-1]):
        chunks.append(" ".join(cur))
    return chunks


def _point_id(doc_id: str, i: int) -> str:
    return str(uuid.UUID(hashlib.md5(f"{doc_id}#{i}".encode()).hexdigest()))


def upsert(db: Session, docs: list[Document]) -> int:
    """Index documents (idempotent: deterministic point ids). Returns chunks written."""
    points, written = [], 0
    for d in docs:
        info = classify(d)
        pieces = chunk(d.text)
        vecs = embed([f"{d.title}\n{p}" for p in pieces])
        for i, (p, v) in enumerate(zip(pieces, vecs, strict=True)):
            points.append(
                qm.PointStruct(
                    id=_point_id(d.id, i),
                    vector=v.tolist(),
                    payload={
                        "doc_id": d.id,
                        "source": d.source,
                        "title": d.title,
                        "url": d.url,
                        "published": d.published,
                        "journal": d.journal,
                        "authors": d.authors,
                        "publication_types": d.publication_types,
                        "pmid": d.pmid,
                        "text": p,
                        "chunk": i,
                        **info,
                    },
                )
            )
        row = db.get(KnowledgeSource, d.id) or KnowledgeSource(id=d.id)
        row.source, row.title, row.url, row.published = d.source, d.title, d.url, d.published
        row.evidence_type, row.publication_types, row.journal, row.chunks = (
            info["kind"],
            d.publication_types,
            d.journal,
            len(pieces),
        )
        db.merge(row)
        written += len(pieces)
        if len(points) >= 256:
            client().upsert(COLLECTION, points)
            points = []
    if points:
        client().upsert(COLLECTION, points)
    db.commit()
    return written


def search(
    query_vec, limit: int = 20, doc_ids: list[str] | None = None, source: str | None = None
) -> list[dict]:
    must = []
    if doc_ids:
        must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids)))
    if source:
        must.append(qm.FieldCondition(key="source", match=qm.MatchValue(value=source)))
    res = client().query_points(
        COLLECTION,
        query=list(map(float, query_vec)),
        limit=limit,
        query_filter=qm.Filter(must=must) if must else None,
        with_payload=True,
    )
    return [{**p.payload, "score": float(p.score)} for p in res.points]
