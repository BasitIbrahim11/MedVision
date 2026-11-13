"""Evidence typing, citation verification, dose stripping, retrieval and exports."""

from __future__ import annotations

import io
from datetime import date

import pytest
from conftest import needs_weights

from app.rag.sources import Document, classify, excluded
from app.schemas.evidence import EvidenceItem
from app.services.grounded import normalise_citations, strip_doses


def doc(pts, year="2024", source="pubmed"):
    return Document(
        id="pmid:1",
        source=source,
        title="t",
        url="u",
        published=f"{year}-01-01",
        text="x",
        publication_types=pts,
    )


def test_evidence_classification():
    today = date(2026, 1, 1)
    assert classify(doc(["Practice Guideline"]), today)["kind"] == "guideline"
    assert classify(doc(["Meta-Analysis", "Journal Article"]), today)["strength"] == "high"
    assert classify(doc(["Randomized Controlled Trial"], "2025"), today)["maturity"] == "emerging"
    assert classify(doc(["Randomized Controlled Trial"], "2015"), today)["maturity"] == "primary research"
    assert classify(doc(["Case Reports"]), today)["strength"] == "low"
    assert classify(doc(["Preprint"]), today)["strength"] == "insufficient"
    assert classify(doc([], source="medlineplus"), today)["maturity"] == "established"
    assert excluded(doc(["Retracted Publication"]))


def test_dose_statements_removed():
    text = "Give amoxicillin 500 mg three times daily for 5 days. Oxygen is titrated to saturation."
    cleaned, removed = strip_doses(text)
    assert "500 mg" not in cleaned and removed and "Oxygen is titrated" in cleaned
    assert strip_doses("Use 2.5 mg/kg/day.")[1]


def _ev(i, kind, text):
    return EvidenceItem(id=i, kind=kind, title=f"title {i}", excerpt=text)


@needs_weights("bge-small-en-v1.5")
def test_verification_flags_unsupported_and_invalid_citations():
    from app.rag.verify import sentences, verify

    ev = [
        _ev(
            "LIT-1",
            "literature",
            "Primary spontaneous pneumothorax can be managed by observation, "
            "needle aspiration or chest drain insertion depending on symptoms.",
        ),
        _ev("IMG-1", "image", "Pneumothorax (suspected) - score 0.71"),
    ]
    text = (
        "## Answer\n"
        "- Small primary spontaneous pneumothorax can be managed with observation or needle aspiration [LIT-1].\n"
        "The model suspects a pneumothorax on this image [IMG-1].\n"
        "Statins reduce cardiovascular mortality in elderly patients [LIT-1].\n"
        "Bananas are yellow [LIT-9].\n"
        "Please consult a qualified clinician."
    )
    assert len(sentences(text)) == 5
    v = verify(text, ev, {})
    support = [c.support for c in v.claims]
    assert support[0] == "supported" and support[1] == "supported"
    assert support[2] in ("unsupported", "weak")
    assert support[3] == "unsupported" and v.claims[3].invalid_citations == ["LIT-9"]
    assert support[4] == "not_required"


@needs_weights("bge-small-en-v1.5")
def test_retrieval_offline_ranks_relevant_passages_and_numbers_ids():
    from app.core.db import init_db, session_scope
    from app.rag import retrieve, store

    init_db()
    docs = [
        Document(
            id="mplus:1",
            source="medlineplus",
            title="Collapsed Lung",
            url="https://medlineplus.gov/a.html",
            published="2015-01-01",
            text="A collapsed lung (pneumothorax) happens when air enters the pleural "
            "space. Treatment may include a chest tube to remove the air.",
        ),
        Document(
            id="pmid:2",
            source="pubmed",
            title="Pneumothorax guideline",
            url="https://pubmed.ncbi.nlm.nih.gov/2/",
            published="2023-05-01",
            publication_types=["Practice Guideline"],
            pmid="2",
            text="Recommendations for the management of spontaneous pneumothorax in adults.",
        ),
        Document(
            id="pmid:3",
            source="pubmed",
            title="Gardening",
            url="https://pubmed.ncbi.nlm.nih.gov/3/",
            published="2020-01-01",
            publication_types=["Journal Article"],
            pmid="3",
            text="Tomato yield in greenhouse cultivation under different irrigation regimes.",
        ),
    ]
    with session_scope() as db:
        assert store.upsert(db, docs) >= 3
        r = retrieve.gather(db, "How is a pneumothorax treated?", live=False, prefix={"LIT": 0})
    ids = {e.id: e for e in r.evidence}
    assert "GDL-1" in ids and ids["GDL-1"].pmid == "2"
    assert all("Tomato" not in e.excerpt for e in r.evidence)  # below relevance threshold
    assert all(e.kind in ("literature", "guideline") for e in r.evidence)


def test_report_exports_are_valid_files():
    from docx import Document as Docx

    from app.services.export import to_docx, to_pdf

    content = {
        "title": "MedVision AI Report - test",
        "detail": "balanced",
        "generated_at": "2026-01-01T00:00:00",
        "disclaimer": "Not a diagnosis.",
        "sections": [
            {
                "title": "Detected abnormalities",
                "body": "",
                "source": "deterministic",
                "table": [
                    {
                        "finding": "Nodule",
                        "status": "suspected",
                        "score": 0.7,
                        "location": "RUL",
                        "urgency": "follow_up",
                        "evidence": "IMG-1",
                    }
                ],
            },
            {
                "title": "Impression",
                "body": "- **Suspected** nodule [IMG-1].\nCorrelate [LIT-1].",
                "source": "generated",
            },
        ],
        "evidence": [
            {
                "id": "LIT-1",
                "kind": "literature",
                "title": "Paper & <stuff>",
                "source": "J",
                "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                "published": "2020-01-01",
                "strength_basis": "Review",
            }
        ],
        "verification": {"supported": 1, "weak": 0, "unsupported": 0, "method": "m"},
        "sufficiency": "limited",
    }
    pdf = to_pdf(content)
    assert pdf[:4] == b"%PDF" and len(pdf) > 1500
    d = Docx(io.BytesIO(to_docx(content)))
    text = "\n".join(p.text for p in d.paragraphs)
    assert "Impression" in text and "Paper & <stuff>" in text and len(d.tables) == 1


@pytest.mark.network
def test_pubmed_live_records_are_real():
    from app.rag import pubmed

    ids = pubmed.search("spontaneous pneumothorax", "guideline", 3)
    assert ids
    docs = pubmed.fetch(ids)
    assert docs and all(d.pmid and d.url.endswith(f"/{d.pmid}/") and d.text for d in docs)


def test_citation_variants_normalised():
    assert normalise_citations("Text (LIT-1). More [LIT-2, GDL-3]; and (IMG-1 and IMG-4).") == (
        "Text [LIT-1]. More [LIT-2][GDL-3]; and [IMG-1][IMG-4]."
    )
    assert normalise_citations("Already [LIT-1][GDL-2].") == "Already [LIT-1][GDL-2]."


def test_medications_only_listed_when_named_in_evidence():
    from app.services.treatment import _medications

    ev = [_ev("GDL-1", "guideline", "Empiric therapy with amoxicillin or doxycycline is recommended.")]
    text, meds = _medications(
        "## Medical management\nAntibiotics [GDL-1].\nMEDICATIONS: amoxicillin, warfarin, none", ev
    )
    assert meds == ["amoxicillin"]  # warfarin is not in the evidence -> never looked up or shown
    assert "MEDICATIONS" not in text
