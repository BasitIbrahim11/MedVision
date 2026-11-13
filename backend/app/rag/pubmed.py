"""PubMed E-utilities client (esearch + efetch). Only records actually returned by
NCBI are ever cited; nothing is synthesised."""

from __future__ import annotations

import hashlib
import logging
import threading
import time

import httpx
from lxml import etree

from app.core.config import get_settings
from app.rag.sources import Document, excluded
from app.services import jobs

log = logging.getLogger("medvision.pubmed")
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_lock = threading.Lock()
_last = [0.0]
MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1
    )
}

FILTERS = {
    "guideline": "(practice guideline[pt] OR guideline[pt] OR consensus development conference[pt])",
    "synthesis": "(systematic review[pt] OR meta-analysis[pt])",
    "any": "",
}


def _params(extra: dict) -> dict:
    s = get_settings()
    p = {"tool": "medvision", **extra}
    if s.ncbi_email:
        p["email"] = s.ncbi_email
    if s.ncbi_api_key:
        p["api_key"] = s.ncbi_api_key
    return p


CACHE_TTL_S = 7 * 24 * 3600  # PubMed records/search results change slowly; a week keeps answers current


def _cache_key(endpoint: str, params: dict) -> str:
    raw = endpoint + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params))
    return "mv:pubmed:" + hashlib.sha1(raw.encode()).hexdigest()


def _get(endpoint: str, params: dict) -> httpx.Response:
    """GET with a Redis response cache (best effort: any cache failure falls back to the live request)."""
    key = _cache_key(endpoint, params)
    try:
        cached = jobs.redis_conn().get(key)
        if cached is not None:
            return httpx.Response(200, content=cached, request=httpx.Request("GET", f"{BASE}/{endpoint}"))
    except Exception:  # noqa: BLE001 - cache is an optimisation only
        cached = None
    r = _get_live(endpoint, params)
    try:
        jobs.redis_conn().setex(key, CACHE_TTL_S, r.content)
    except Exception:  # noqa: BLE001
        log.debug("PubMed cache write failed", exc_info=True)
    return r


def _get_live(endpoint: str, params: dict) -> httpx.Response:
    interval = 0.11 if get_settings().ncbi_api_key else 0.35  # NCBI: 3 req/s without key, 10 with
    with _lock:
        wait = interval - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
    for attempt in range(3):
        try:
            r = httpx.get(f"{BASE}/{endpoint}", params=_params(params), timeout=30)
            if r.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise httpx.HTTPError("PubMed rate limit")


def search(query: str, kind: str = "any", retmax: int = 10, years: int | None = None) -> list[str]:
    term = query if not FILTERS[kind] else f"({query}) AND {FILTERS[kind]}"
    term += " AND english[la] AND hasabstract"
    params = {"db": "pubmed", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"}
    if years:
        params |= {"datetype": "pdat", "reldate": years * 365}
    r = _get("esearch.fcgi", params)
    return r.json().get("esearchresult", {}).get("idlist", [])


def _date(article: etree._Element) -> str:
    for path in ("Journal/JournalIssue/PubDate", "ArticleDate"):
        node = article.find(path)
        if node is None:
            continue
        year = node.findtext("Year")
        if year:
            month = node.findtext("Month") or "1"
            month = MONTHS.get(month[:3].lower(), int(month) if month.isdigit() else 1)
            day = int(node.findtext("Day") or 1)
            return f"{year}-{month:02d}-{day:02d}"
        medline = node.findtext("MedlineDate")
        if medline:
            return medline[:4]
    return ""


def _text(node: etree._Element | None) -> str:
    return "".join(node.itertext()).strip() if node is not None else ""


def fetch(pmids: list[str]) -> list[Document]:
    if not pmids:
        return []
    r = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
    root = etree.fromstring(r.content)
    docs = []
    for art in root.findall("PubmedArticle"):
        cit = art.find("MedlineCitation")
        pmid = cit.findtext("PMID")
        a = cit.find("Article")
        parts = []
        for ab in a.findall("Abstract/AbstractText"):
            label = ab.get("Label")
            body = _text(ab)
            parts.append(f"{label}: {body}" if label else body)
        abstract = "\n".join(p for p in parts if p)
        if not abstract:
            continue
        authors = a.findall("AuthorList/Author")
        first = authors[0].findtext("LastName") if authors else ""
        author_txt = f"{first} et al." if len(authors) > 1 else (first or "")
        doc = Document(
            id=f"pmid:{pmid}",
            source="pubmed",
            title=_text(a.find("ArticleTitle")),
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            published=_date(a),
            text=abstract,
            journal=a.findtext("Journal/ISOAbbreviation") or a.findtext("Journal/Title") or "",
            authors=author_txt,
            publication_types=[_text(p) for p in a.findall("PublicationTypeList/PublicationType")],
            pmid=pmid,
        )
        if not excluded(doc):
            docs.append(doc)
    return docs
