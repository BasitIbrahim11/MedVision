"""Evidence retrieval: live PubMed search (guidelines, systematic reviews, primary
literature) cached into the vector store, plus the indexed MedlinePlus corpus;
passages are re-ranked by embedding similarity to the question."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.db_models import KnowledgeSource
from app.rag import pubmed, store
from app.rag.embed import embed
from app.schemas.evidence import EvidenceItem

log = logging.getLogger("medvision.retrieve")
MIN_SCORE = 0.55  # bge-small cosine; below this a passage is treated as irrelevant
RELATIVE_FLOOR = 0.12  # also drop passages this far below the best match (bge scores are compressed)
TOP_K = {"short": 6, "balanced": 9, "detailed": 14}

STOP = set(
    """a an the of to in on for and or with without by from is are was were be been being what which who
whom whose when where why how do does did can could should would may might must will shall this that these those
it its as at about into over under than then there their them they he she his her you your i me my we our us
please explain tell describe list give show between vs versus any some more most less much many also other such
patient patients image images scan finding findings visible possible typical typically common commonly""".split()
)


@dataclass
class Retrieval:
    evidence: list[EvidenceItem]
    passages: dict[str, str]  # evidence id -> passage text used for verification
    pubmed_query: str
    live_errors: list[str]
    top_score: float


def keywords(text: str, limit: int = 6) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-']+", text.lower())
    seen, out = set(), []
    for w in words:
        if w in STOP or len(w) < 3 or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out[:limit]


def _live_pubmed(db: Session, query: str, topic_terms: list[str]) -> tuple[list[str], str, list[str]]:
    errors: list[str] = []
    terms = topic_terms or keywords(query)
    ids: list[str] = []
    q = ""
    for n in range(len(terms), 0, -1):  # progressively relax until PubMed returns records
        q = " ".join(terms[:n])
        try:
            # the three searches overlap their network latency (NCBI pacing is still enforced in pubmed._get)
            with ThreadPoolExecutor(3) as pool:
                parts = list(
                    pool.map(
                        lambda a, q=q: pubmed.search(q, a[0], a[1], years=a[2]),
                        [("guideline", 4, 15), ("synthesis", 5, 10), ("any", 6, 10)],
                    )
                )
            ids = [i for part in parts for i in part]
        except Exception as exc:
            log.warning("PubMed search failed", exc_info=True)
            errors.append(f"PubMed search failed: {exc.__class__.__name__}")
            return [], q, errors
        if len(set(ids)) >= 3 or n <= 2:
            break
    ids = list(dict.fromkeys(ids))
    if not ids:
        return [], q, errors
    known = {
        row.id.removeprefix("pmid:")
        for row in db.query(KnowledgeSource.id).filter(KnowledgeSource.id.in_([f"pmid:{i}" for i in ids]))
    }
    new_ids = [i for i in ids if i not in known]  # already indexed abstracts need no fetch / re-embedding
    try:
        docs = pubmed.fetch(new_ids)
        store.upsert(db, docs)
    except Exception as exc:
        db.rollback()  # never leave the caller's session in an aborted transaction
        log.warning("PubMed fetch/index failed", exc_info=True)
        errors.append(f"PubMed fetch failed: {exc.__class__.__name__}")
        return [], q, errors
    # abstracts excluded by sources.excluded() (e.g. retracted) are never indexed, so only indexed ids count
    indexed = known | {d.id.removeprefix("pmid:") for d in docs}
    return [f"pmid:{i}" for i in ids if i in indexed], q, errors


def gather(
    db: Session,
    question: str,
    *,
    detail: str = "balanced",
    topic_terms: list[str] | None = None,
    live: bool = True,
    prefix: dict[str, int] | None = None,
) -> Retrieval:
    """``prefix`` lets callers continue numbering (e.g. after IMG-n items)."""
    qvec = embed([question], query=True)[0]
    live_ids, pq, errors = _live_pubmed(db, question, topic_terms or []) if live else ([], "", [])
    hits = store.search(qvec, limit=40)
    if live_ids:
        hits += store.search(qvec, limit=30, doc_ids=live_ids)
    best: dict[tuple, dict] = {}
    for h in hits:
        best.setdefault((h["doc_id"], h["chunk"]), h)
    ranked = sorted(best.values(), key=lambda h: -h["score"])
    top_score = ranked[0]["score"] if ranked else 0.0
    ranked = [h for h in ranked if h["score"] >= max(MIN_SCORE, top_score - RELATIVE_FLOOR)]

    k = TOP_K.get(detail, 9)
    chosen, per_doc = [], {}
    guidelines = [h for h in ranked if h["kind"] == "guideline"][:2]  # reserve slots for guidelines
    for h in guidelines + ranked:
        if len(chosen) >= k:
            break
        if h in chosen or per_doc.get(h["doc_id"], 0) >= 2:
            continue
        per_doc[h["doc_id"]] = per_doc.get(h["doc_id"], 0) + 1
        chosen.append(h)

    counters = dict(prefix or {})
    by_doc: dict[str, EvidenceItem] = {}
    passages: dict[str, str] = {}
    for h in chosen:
        if h["doc_id"] in by_doc:
            item = by_doc[h["doc_id"]]
            item.excerpt += "\n…\n" + h["text"]
            passages[item.id] += "\n" + h["text"]
            item.score = max(item.score or 0, h["score"])
            continue
        pre = "GDL" if h["kind"] == "guideline" else "LIT"
        counters[pre] = counters.get(pre, 0) + 1
        eid = f"{pre}-{counters[pre]}"
        item = EvidenceItem(
            id=eid,
            kind=h["kind"],
            title=h["title"],
            source=h.get("journal") or ("MedlinePlus" if h["source"] == "medlineplus" else "PubMed"),
            source_type=h["source"],
            url=h["url"],
            published=h.get("published") or None,
            excerpt=h["text"],
            pmid=h.get("pmid"),
            publication_types=h.get("publication_types") or [],
            score=round(h["score"], 3),
            strength=h["strength"],
            strength_basis=h["strength_basis"],
            limitations=[f"Maturity: {h['maturity']}"]
            + (["Abstract only - full text not reviewed"] if h["source"] == "pubmed" else []),
        )
        by_doc[h["doc_id"]] = item
        passages[eid] = h["text"]
    return Retrieval(list(by_doc.values()), passages, pq, errors, round(top_score, 3))
