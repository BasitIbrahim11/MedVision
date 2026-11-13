"""Clinical imaging report for one analysed study.

The report reads like a radiology report: examination, technique and image quality, anatomical findings,
clinician-confirmed findings, findings pending clinician review, measurements, impression and differential
considerations. It never names software components or shows raw scores (those remain available in the
analysis' technical details).

Two stages:
* **Draft** - generated from the image analysis; every AI-detected finding is explicitly pending clinician review.
* **Final** - produced only after an authorised clinician has reviewed every primary finding; it is rebuilt from
  the clinician-confirmed findings (rejected and unreviewed AI features are left out) and carries the
  clinician's sign-off. A finding is never shown as confirmed unless a clinician confirmed it.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime

from app.agent import clinical
from app.ai.registry import MODALITY_SUPPORT
from app.core.db import session_scope
from app.db_models import Analysis, Report, Study
from app.rag import retrieve
from app.services import grounded

log = logging.getLogger("medvision.reports")
DISCLAIMER = {
    "draft": "AI-generated report from the image analysis. The findings have not been reviewed by a clinician and "
    "are not a diagnosis.",
    "final": "AI-assisted report finalised after clinician review of the findings.",
}
GEN_HEADINGS = {"short": ["Impression"], "balanced": ["Impression", "Differential considerations"]}
GEN_HEADINGS["detailed"] = GEN_HEADINGS["balanced"]
ABN_COLUMNS = [
    ["finding", "Finding"],
    ["location", "Location"],
    ["size", "Size"],
    ["appearance", "Appearance"],
]
MEAS_COLUMNS = [["name", "Measurement"], ["value", "Value"]]
NOT_ASSESSED = {
    "CXR": "Bones, soft tissues, lines and devices were not assessed.",
    "CT": "Assessment is limited to the lung parenchyma for nodules; mediastinum, pleura, bones and upper abdomen "
    "were not assessed.",
    "MR": "Assessment is limited to the intracranial tumour compartments; other intracranial findings were not "
    "assessed.",
    "MG": "Assessment is limited to breast density; masses and calcifications were not assessed.",
    "PATH": "Assessment is limited to metastatic carcinoma in lymph-node tissue.",
}
PLEURAL = {"Pleural effusion", "Pleural thickening"}
CARDIAC = {"Enlarged cardiac silhouette", "Cardiomegaly", "Enlarged cardiomediastinal silhouette"}
OTHER = {"Fracture", "Hernia"}


def ready_to_finalise(a: Analysis) -> list[str]:
    """Names of primary positive findings still awaiting clinician review (must be empty to finalise)."""
    return [
        clinical.name(f)
        for f in (a.result or {}).get("findings", [])
        if clinical.positive(f)
        and not clinical.is_secondary(f)
        and clinical.review_state(f, a.reviews or {}) == "pending"
    ]


def _sentence(s: dict, mode: str) -> str:
    tag = " _(clinician-confirmed)_" if mode == "draft" and s["state"] == "confirmed" else ""
    if s["regions"]:
        if len(s["regions"]) > 1:
            return f"{s['name']} ({len(s['regions'])}): " + "; ".join(s["regions"]) + "." + tag
        return s["regions"][0][0].upper() + s["regions"][0][1:] + "." + tag
    where = f" in the {s['location']}" if s["location"] else ""
    return f"{s['name']}{where}; no discrete region could be outlined on the image." + tag


def _findings_text(a: Analysis, study: Study, summaries: list[dict], mode: str) -> str:
    primary = [s for s in summaries if not s["secondary"]]
    secondary = [s for s in summaries if s["secondary"] and (mode == "draft" or s["state"] == "confirmed")]
    if study.modality != "CXR":
        lines = [f"- {_sentence(s, mode)}" for s in primary + secondary]
        return "\n".join(lines) or "- No abnormality detected."
    compartments = {"Lungs": [], "Pleura": [], "Heart and mediastinum": [], "Bones and soft tissues": []}
    for s in primary + secondary:
        names = {s["name"], *(r.split(" in the ")[0] for r in s["regions"])}
        if names & PLEURAL or s["name"] == "Pneumothorax":
            compartments["Pleura"].append(s)
        elif names & CARDIAC:
            compartments["Heart and mediastinum"].append(s)
        elif s["name"] in OTHER:
            compartments["Bones and soft tissues"].append(s)
        else:
            compartments["Lungs"].append(s)
    normal = {
        "Lungs": "No focal lung abnormality identified.",
        "Pleura": "No pleural effusion or pleural thickening identified.",
        "Heart and mediastinum": "No cardiac or mediastinal abnormality identified.",
        "Bones and soft tissues": "Not assessed.",
    }
    ctr = next((m for m in clinical.reliable_measurements(a) if m["name"] == "Cardiothoracic ratio"), None)
    if ctr is None:
        normal["Heart and mediastinum"] = "Cardiac size could not be measured."
    elif ctr["value"] > 0.5:
        normal["Heart and mediastinum"] = (
            "Cardiothoracic ratio above 0.50 on a film that is not a known PA projection; heart size cannot be judged "
            "reliably."
        )
    out = []
    for comp, items in compartments.items():
        out.append(f"**{comp}.**")
        out += [f"- {_sentence(s, mode)}" for s in items] or [f"- {normal[comp]}"]
        if comp == "Heart and mediastinum" and ctr:
            out.append(f"- Cardiothoracic ratio {ctr['value']:.2f}.")
    return "\n".join(out)


def _split_generated(text: str, headings: list[str]) -> dict[str, str]:
    parts: dict[str, str] = {}
    current = headings[0]
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s*(.+?)\s*$", line.strip())
        if m:
            nm = m.group(1).strip().strip("*").lower()
            match = next((h for h in headings if h.lower().split()[0] in nm), None)
            if match:
                current = match
                continue
        parts[current] = parts.get(current, "") + line + "\n"
    return {k: v.strip() for k, v in parts.items() if v.strip()}


def build_report(a: Analysis, study: Study, detail: str, db, mode: str = "draft") -> dict:
    r = a.result or {}
    sections: list[dict] = []

    def add(title, body="", source="deterministic", **extra):
        sections.append({"title": title, "body": body, "source": source, **extra})

    modality_name = MODALITY_SUPPORT.get(study.modality, {}).get("name", study.modality)
    s0 = study.series[0] if study.series else None
    view = s0.meta.get("ViewPosition") if s0 else None
    exam = f"{modality_name}" + (f", {view} projection" if view and study.modality == "CXR" else "")
    exam += f". Region: {study.body_part or ('chest' if study.modality in ('CXR', 'CT') else 'as imaged')}."
    if study.acquired_on:
        exam += f" Acquired {study.acquired_on}."
    if study.patient_ref:
        exam += f" Patient reference {study.patient_ref}."
    add("Examination", exam)
    if study.notes:
        add("Clinical information", study.notes)

    if not r.get("supported", False):
        body = "\n".join(f"- {o}" for o in r.get("observations", []))
        if r.get("description"):
            body += f"\n\nGeneral description: {r['description']}"
        add("Imaging observations", body or "The image could not be described.")
        add(
            "Impression",
            "No disease-detection analysis is available for this type of image, so no diagnostic findings are "
            "reported. Clinical interpretation by a qualified reader is required.",
        )
        return {"sections": sections, "evidence": [], "verification": None, "sufficiency": "insufficient"}

    # ---------------- technique and image quality (only material points)
    q = [i for qq in (r.get("quality") or {}).values() for i in qq.get("issues", [])]
    material = [
        w for w in r.get("warnings", []) if any(k in w.lower() for k in ("projection", "flipped", "lateral"))
    ]
    tech = " ".join(q + material) or "Diagnostic image quality; no technical limitation identified."
    if NOT_ASSESSED.get(study.modality):
        tech += " " + NOT_ASSESSED[study.modality]
    add("Technique and image quality", tech)

    # ---------------- findings
    summaries = clinical.clinical_findings(a)
    if mode == "final":
        summaries = [s for s in summaries if s["state"] == "confirmed"]
    overall = (r.get("assessment") or {}).get("summary")
    findings_body = _findings_text(a, study, summaries, mode)
    if overall and mode == "draft":
        findings_body = f"**Overall:** {overall}\n\n" + findings_body
    add("Findings", findings_body)
    abns = r.get("abnormalities", [])
    state_of = {s["id"]: s for s in summaries}
    rows = [
        {
            "finding": clinical.region_label(x),
            "location": x.get("location", ""),
            "size": x.get("size", ""),
            "appearance": x.get("characteristics", ""),
        }
        for x in abns
        if x["finding_id"] in state_of
    ]
    if rows and detail != "short":
        add(
            "Abnormalities and locations",
            "",
            table=rows,
            columns=ABN_COLUMNS,
            empty="No localised abnormality.",
        )

    confirmed = [s for s in summaries if s["state"] == "confirmed"]
    reviews = a.reviews or {}
    if confirmed:  # only real clinician reviews are ever reported as confirmed
        add(
            "Clinician-confirmed findings",
            "\n".join(
                f"- **{s['name']}** - confirmed by {reviews[s['id']]['reviewer']} on {reviews[s['id']]['at'][:10]}"
                + (f": {reviews[s['id']]['note']}" if reviews[s["id"]].get("note") else "")
                for s in confirmed
            ),
        )
    meas = clinical.reliable_measurements(a)
    if meas and detail != "short":
        add(
            "Measurements",
            "",
            table=[{"name": m["name"], "value": f"{m['value']} {m['unit']}"} for m in meas],
            columns=MEAS_COLUMNS,
        )
    urgent = [s for s in summaries if s["urgency"] == "urgent"]
    if urgent:
        add(
            "Requires prompt clinical attention",
            "\n".join(f"- **{s['name']}**" for s in urgent),
            urgent=True,
        )

    # ---------------- impression (+ differentials): clinical wording, grounded and verified
    img_items = clinical.image_evidence(a, study)
    heads = GEN_HEADINGS[detail]
    lit, passages, retrieval = [], {}, None
    terms = [s["name"] for s in summaries[:3]]
    if "Differential considerations" in heads and terms:
        retrieval = retrieve.gather(
            db,
            f"{' '.join(terms)} {modality_name} imaging appearance differential diagnosis",
            detail="short",
            topic_terms=retrieve.keywords(" ".join(terms)),
        )
        lit, passages = retrieval.evidence, retrieval.passages
    scope = (
        "Use ONLY clinician-confirmed findings and measurements; ignore pending or rejected findings."
        if mode == "final"
        else "These are findings of an automated image analysis that a clinician has not reviewed (unless marked "
        "clinician-confirmed): describe them as imaging findings, never as a confirmed diagnosis."
    )
    task = (
        "Write the interpretive part of a radiology report for THIS image using exactly these markdown headings: "
        + "; ".join(f"'## {h}'" for h in heads)
        + ". Impression: a concise, numbered radiology impression of the image findings in the IMG items "
        f"(type, location, size, appearance). {scope} Do not add findings that are not in an IMG item; if nothing "
        "abnormal is reported, say so and that this does not exclude disease."
        + (
            " Differential considerations: conditions that can produce this imaging appearance, cited to LIT/GDL "
            "items; if no literature item supports a differential, say that the evidence is insufficient."
            if "Differential considerations" in heads
            else ""
        )
        + " Write in the style of a radiologist. Never mention software, AI models, scores, probabilities or "
        "thresholds, and do not give treatment or management advice."
    )
    ans = grounded.generate(
        task, evidence=img_items + lit, passages=passages, detail=detail, retrieval=retrieval
    )
    gen = _split_generated(ans.answer, heads)
    for h in heads:
        if h in gen:
            add(h, gen[h], source="generated")
    return {
        "sections": sections,
        "evidence": [e.model_dump(mode="json") for e in ans.evidence],
        "verification": ans.verification.model_dump(mode="json"),
        "sufficiency": ans.evidence_sufficiency,
        "warnings": ans.warnings,
        "model": ans.model,
    }


def _write(rep: Report, a: Analysis, study: Study, db, mode: str, signer: str | None = None) -> None:
    body = build_report(a, study, rep.detail, db, mode)
    rep.content = {
        "title": f"Imaging report - {study.title}",
        "detail": rep.detail,
        "generated_at": datetime.now(UTC).isoformat(),
        "analysis_id": a.id,
        "study_id": study.id,
        "review_status": mode,
        "disclaimer": DISCLAIMER[mode],
        **({"signed_by": signer, "signed_at": datetime.now(UTC).isoformat()} if signer else {}),
        **body,
    }


def generate_report(report_id: str) -> None:
    with session_scope() as db:
        rep = db.get(Report, report_id)
        rep.status = "running"
        db.commit()
        try:
            a = db.get(Analysis, rep.analysis_id)
            _write(rep, a, db.get(Study, a.study_id), db, "draft")
            rep.status = "completed"
        except Exception as exc:
            log.exception("report %s failed", report_id)
            rep.status, rep.error = "failed", f"{exc.__class__.__name__}: {exc}"


def finalise_report(report_id: str, signer: str) -> None:
    """Rebuild the report from clinician-confirmed findings and sign it (route checks reviews and role)."""
    with session_scope() as db:
        rep = db.get(Report, report_id)
        rep.status = "running"
        db.commit()
        try:
            a = db.get(Analysis, rep.analysis_id)
            _write(rep, a, db.get(Study, a.study_id), db, "final", signer)
            rep.status = "completed"
        except Exception as exc:
            log.exception("report %s finalisation failed", report_id)
            rep.status, rep.error = "failed", f"{exc.__class__.__name__}: {exc}"
