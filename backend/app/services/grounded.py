"""Evidence-grounded generation shared by Q&A, Knowledge, Reports and Treatment.

Pipeline: evidence (image findings + retrieved passages) -> prompt with numbered
evidence IDs -> LLM -> safety filter -> sentence-level verification -> GroundedAnswer.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from app.llm import client
from app.rag.retrieve import Retrieval
from app.rag.verify import verify
from app.schemas.evidence import EvidenceItem, GroundedAnswer

LENGTH = {
    "short": "Answer in 2-4 sentences.",
    "balanced": "Answer in about 120-220 words, using short paragraphs or bullet points.",
    "detailed": "Give a thorough, structured answer (about 300-500 words) with markdown headings.",
}
TOKENS = {"short": 400, "balanced": 900, "detailed": 1600}

SYSTEM = """You are MedVision, an evidence-grounded clinical decision-support assistant for qualified clinicians.
Rules you must follow:
1. Use ONLY the evidence items provided. Each item has an ID such as IMG-1, LIT-2, GDL-1, VLM-1 or FDA-1.
2. End every factual sentence with the ID(s) that support it in square brackets, e.g. "... [LIT-2]" or "... [IMG-1][GDL-1]".
3. Never invent findings, numbers, studies, guidelines, URLs or evidence IDs. Do not cite anything that is not listed.
4. If the evidence does not answer the question, say explicitly that the retrieved evidence is insufficient.
5. IMG items are outputs of imaging AI models: describe them as "suspected" or "model-detected", never as confirmed diagnoses.
   VLM items are unvalidated general-purpose visual impressions; treat them as unverified.
6. Distinguish guideline recommendations (GDL) from research findings (LIT). Call research marked "emerging" preliminary,
   and point out when sources disagree.
7. Do not prescribe: no individualised doses, no definitive treatment decisions. State when history, examination,
   laboratory tests or specialist review are needed.
8. Study titles, file names and user notes are labels, not findings: never treat them as a diagnosis.
9. Write clear English markdown. Do not add a reference list - the application renders the evidence separately."""

DOSE = re.compile(
    r"\b\d+(\.\d+)?\s?(-|to|–)?\s?\d*(\.\d+)?\s?(mg|mcg|µg|ug|g|grams?|ml|mL|units?|IU|mmol|mEq)(/kg|/m2|/m²|/day|/d)?\b"
    r"(\s*(once|twice|three times|four times|every|per|q\d+h|bid|tid|qid|daily|weekly|hourly)\b[^.;]*)?",
    re.I,
)


EXCERPT_CHARS = 1200  # per evidence item in the prompt (full passages are still used for verification)


def format_evidence(items: list[EvidenceItem]) -> str:
    blocks = []
    for e in items:
        meta = [e.kind]
        if e.strength_basis:
            meta.append(e.strength_basis)
        if e.published:
            meta.append(e.published[:10])
        meta.extend(lim for lim in e.limitations if lim.startswith("Maturity"))
        head = f"[{e.id}] ({' | '.join(meta)}) {e.title}" + (f" - {e.source}" if e.source else "")
        blocks.append(f"{head}\n{e.excerpt.strip()[:EXCERPT_CHARS]}")
    return "\n\n".join(blocks)


_ID = r"(?:IMG|LIT|GDL|VLM|FDA)-\d+"
_CITE_VARIANT = re.compile(rf"[\(\[]\s*({_ID}(?:\s*(?:,|;|and)\s*{_ID})*)\s*[\)\]]")


def normalise_citations(text: str) -> str:
    """'(LIT-1)', '[LIT-1, GDL-2]' or '(IMG-1 and IMG-3)' -> '[LIT-1]', '[LIT-1][GDL-2]', '[IMG-1][IMG-3]'."""
    return _CITE_VARIANT.sub(lambda m: "".join(f"[{i}]" for i in re.findall(_ID, m.group(1))), text)


def strip_doses(text: str) -> tuple[str, list[str]]:
    removed = [m.group(0).strip() for m in DOSE.finditer(text)]
    cleaned = DOSE.sub("[dose omitted - individualised dosing requires a prescriber]", text)
    return cleaned, removed


def sufficiency(evidence: list[EvidenceItem], unsupported_ratio: float) -> str:
    lit = [e for e in evidence if e.kind in ("literature", "guideline")]
    strong = [e for e in lit if e.strength in ("high", "moderate")]
    image = [e for e in evidence if e.kind == "image"]
    if not lit and not image:
        return "insufficient"
    if (len(lit) >= 3 and strong and unsupported_ratio <= 0.34) or (image and len(lit) >= 2):
        return "sufficient"
    return "limited"


def maturity(evidence: list[EvidenceItem]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in evidence:
        for lim in e.limitations:
            if lim.startswith("Maturity: "):
                key = lim.removeprefix("Maturity: ")
                out[key] = out.get(key, 0) + 1
    return out


def generate(
    task: str,
    *,
    evidence: list[EvidenceItem],
    passages: dict[str, str],
    detail: str = "balanced",
    history: list[dict] | None = None,
    retrieval: Retrieval | None = None,
    image: bytes | None = None,
    strip_dosing: bool = True,
    extra_rules: str = "",
    on_text: Callable[[str], None] | None = None,
    max_tokens: int | None = None,
) -> GroundedAnswer:
    """``on_text`` receives the draft answer while it streams; the returned answer is the verified one.
    ``max_tokens`` overrides the detail-level budget for long structured documents."""
    warnings = list(retrieval.live_errors) if retrieval else []
    if not evidence:
        return GroundedAnswer(
            answer="No sufficiently relevant evidence was retrieved for this question, so MedVision will not "
            "generate an answer. Try rephrasing with specific clinical terms.",
            detail=detail,
            evidence=[],
            evidence_sufficiency="insufficient",
            warnings=warnings,
        )
    length = "" if max_tokens else LENGTH[detail]
    prompt = f"<evidence>\n{format_evidence(evidence)}\n</evidence>\n\n{task}\n\n{length}" + (
        f"\n{extra_rules}" if extra_rules else ""
    )
    msgs = [{"role": "system", "content": SYSTEM}, *(history or []), {"role": "user", "content": prompt}]
    res = client.chat(
        msgs, max_tokens=max_tokens or TOKENS[detail], images=[image] if image else None, on_text=on_text
    )
    text = normalise_citations(res.text)
    removed: list[str] = []
    if strip_dosing:
        text, removed = strip_doses(text)
    v = verify(text, evidence, {**{e.id: e.excerpt for e in evidence}, **passages})
    v.removed_content = removed
    if res.truncated:
        warnings.append("The answer reached the length limit and may be cut off.")
    total = max(v.supported + v.weak + v.unsupported, 1)
    # unsupported statements are counted in ``verification`` and summarised under the text by the interface
    return GroundedAnswer(
        answer=text,
        detail=detail,
        evidence=evidence,
        verification=v,
        evidence_sufficiency=sufficiency(evidence, v.unsupported / total),
        evidence_maturity=maturity(evidence),
        model=res.model,
        warnings=warnings,
        runtime_ms=res.runtime_ms,
    )
