"""Unified evidence model shared by every AI output in MedVision.

Four evidence categories (``kind``) are distinguished everywhere in the product:

* ``image``      - an observation produced by a specialised imaging model run on the
                   user's study (detection box, segmentation, classifier score) or a
                   measurement derived from one.
* ``literature`` - a published source retrieved at answer time (PubMed record,
                   NIH/NLM MedlinePlus article).
* ``guideline``  - a document indexed in PubMed with a guideline publication type
                   (Practice Guideline, Guideline, Consensus Development Conference).
* ``unverified`` - content that has no adequate support: general VLM impressions,
                   explanatory heatmaps, or generated statements without a valid citation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EvidenceKind = Literal["image", "literature", "guideline", "unverified"]
Strength = Literal["high", "moderate", "low", "insufficient"]


class ImageLocator(BaseModel):
    analysis_id: str
    series_id: str
    finding_id: str | None = None
    localization_ids: list[str] = []
    slice_index: int | None = None
    plane: str | None = None


class EvidenceItem(BaseModel):
    id: str  # stable within one output, e.g. IMG-1, LIT-2, GDL-1
    kind: EvidenceKind
    title: str
    source: str = ""  # journal, institution or model name
    source_type: str = ""  # model | pubmed | medlineplus | openfda | vlm | heatmap
    url: str | None = None
    published: str | None = None
    excerpt: str = ""
    pmid: str | None = None
    publication_types: list[str] = []
    locator: ImageLocator | None = None
    score: float | None = None
    strength: Strength = "insufficient"
    strength_basis: str = ""
    limitations: list[str] = []


class ClaimCheck(BaseModel):
    """Verification of one generated sentence against the evidence it cites."""

    text: str
    cited: list[str] = []
    invalid_citations: list[str] = []
    support: Literal["supported", "weak", "unsupported", "not_required"]
    similarity: float | None = None


class Verification(BaseModel):
    method: str = Field(
        "Citation validity + embedding similarity (bge-small) between each sentence and the "
        "passages it cites. Heuristic: it detects missing/unsupported citations, it does not "
        "prove clinical correctness."
    )
    claims: list[ClaimCheck] = []
    supported: int = 0
    weak: int = 0
    unsupported: int = 0
    removed_content: list[str] = []  # e.g. stripped dosing statements


class GroundedAnswer(BaseModel):
    answer: str
    detail: str = "balanced"
    evidence: list[EvidenceItem] = []
    verification: Verification = Verification()
    evidence_sufficiency: Literal["sufficient", "limited", "insufficient"] = "insufficient"
    evidence_maturity: dict[str, int] = {}  # established / emerging / guideline counts
    model: str = ""
    warnings: list[str] = []
    runtime_ms: float = 0.0
