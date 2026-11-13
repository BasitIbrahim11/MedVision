"""Evidence typing for retrieved documents.

The mapping from publication metadata to evidence category, strength and maturity
is a documented heuristic modelled on the evidence pyramid. It describes *what kind*
of source a passage comes from; it does not grade the quality of an individual study.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

GUIDELINE_PT = {
    "Practice Guideline",
    "Guideline",
    "Consensus Development Conference",
    "Consensus Development Conference, NIH",
}
SYNTHESIS_PT = {"Systematic Review", "Meta-Analysis"}
RCT_PT = {
    "Randomized Controlled Trial",
    "Controlled Clinical Trial",
    "Clinical Trial, Phase III",
    "Clinical Trial, Phase IV",
}
REVIEW_PT = {"Review"}
WEAK_PT = {"Case Reports", "Editorial", "Comment", "Letter", "News", "Published Erratum"}
EXCLUDE_PT = {"Retracted Publication", "Retraction of Publication", "Expression of Concern"}
PREPRINT_PT = {"Preprint"}


@dataclass
class Document:
    id: str  # pmid:123 | mplus:456
    source: str  # pubmed | medlineplus
    title: str
    url: str
    published: str  # ISO date or year
    text: str  # abstract / summary (plain text)
    journal: str = ""
    authors: str = ""
    publication_types: list[str] = field(default_factory=list)
    pmid: str | None = None

    @property
    def year(self) -> int | None:
        try:
            return int(self.published[:4])
        except (ValueError, TypeError):
            return None


def excluded(doc: Document) -> bool:
    return bool(set(doc.publication_types) & EXCLUDE_PT)


def classify(doc: Document, today: date | None = None) -> dict:
    """-> {kind, strength, strength_basis, maturity}"""
    today = today or date.today()
    pts = set(doc.publication_types)
    age = (today.year - doc.year) if doc.year else None
    if doc.source == "medlineplus":
        return {
            "kind": "literature",
            "strength": "moderate",
            "strength_basis": "NIH/NLM MedlinePlus reference summary (curated, consumer-level)",
            "maturity": "established",
        }
    if doc.source == "openfda":
        return {
            "kind": "guideline",
            "strength": "high",
            "strength_basis": "FDA-approved structured product labeling (regulatory document)",
            "maturity": "established",
        }
    if pts & PREPRINT_PT:
        return {
            "kind": "literature",
            "strength": "insufficient",
            "strength_basis": "Preprint (not peer reviewed)",
            "maturity": "emerging",
        }
    if pts & GUIDELINE_PT:
        return {
            "kind": "guideline",
            "strength": "high",
            "strength_basis": "Indexed in PubMed as a clinical guideline / consensus statement",
            "maturity": "guideline",
        }
    if pts & SYNTHESIS_PT:
        return {
            "kind": "literature",
            "strength": "high",
            "strength_basis": "Systematic review / meta-analysis",
            "maturity": "established",
        }
    if pts & RCT_PT:
        return {
            "kind": "literature",
            "strength": "moderate",
            "strength_basis": "Randomised controlled trial",
            "maturity": "emerging" if age is not None and age <= 3 else "primary research",
        }
    if pts & REVIEW_PT:
        return {
            "kind": "literature",
            "strength": "moderate",
            "strength_basis": "Narrative review",
            "maturity": "established" if age is None or age > 2 else "emerging",
        }
    if pts & WEAK_PT:
        return {
            "kind": "literature",
            "strength": "low",
            "strength_basis": f"{', '.join(sorted(pts & WEAK_PT))} (low position in evidence hierarchy)",
            "maturity": "emerging" if age is not None and age <= 3 else "primary research",
        }
    return {
        "kind": "literature",
        "strength": "low",
        "strength_basis": "Primary research article (design not further classified)",
        "maturity": "emerging" if age is not None and age <= 3 else "primary research",
    }
