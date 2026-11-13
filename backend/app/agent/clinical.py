"""Clinical presentation layer: turns stored analysis outputs into clinical findings.

This is the single place where model-level results (labels, scores, thresholds, model ids) become what a
clinician reads: a finding name, its review state, where it is, how large it is, what it looks like and - only
when a calibrated probability exists - a descriptive likelihood. Model names and raw scores stay in the stored
analysis for the transparency views; they are never part of the clinical wording produced here.

Review state is authoritative: a finding is "clinician-confirmed" only when an authorised clinician confirmed
it (``Analysis.reviews``); AI findings are otherwise "pending clinician review".
"""

from __future__ import annotations

from app.db_models import Analysis, Study
from app.schemas.evidence import EvidenceItem, ImageLocator

DISPLAY = {
    "Tuberculosis-pattern abnormality": "Tuberculosis-pattern lung abnormality",
    "Increased cardiothoracic ratio": "Enlarged cardiac silhouette",
    "Pulmonary nodule candidate": "Pulmonary nodule",
    "Intracranial tumour (glioma sub-regions segmented)": "Intracranial mass with glioma-type components",
    "Metastatic carcinoma in lymph-node tissue (tile-level)": "Metastatic carcinoma in lymph-node tissue",
    "Effusion": "Pleural effusion",
    "Infiltration": "Pulmonary infiltrate",
    "Edema": "Pulmonary oedema",
    "Lung lesion": "Focal lung lesion",
}
STATE_LABEL = {
    "confirmed": "Clinician-confirmed",
    "rejected": "Rejected on clinician review",
    "uncertain": "Clinician review: uncertain",
    "pending": "AI finding (not clinician-reviewed)",
}
SECONDARY_MODEL = "xrv-densenet121-all"


def name(f: dict) -> str:
    label = f["label"]
    if label.startswith("Breast density category"):
        return label
    return DISPLAY.get(label, label)


def review_state(f: dict, reviews: dict) -> str:
    rv = (reviews or {}).get(f["id"])
    return rv["decision"] if rv else "pending"


def is_secondary(f: dict) -> bool:
    """Raw per-label model outputs (no localisation, accuracy largely unmeasured): technical view only, never
    shown or reasoned about as findings."""
    return bool(f.get("exploratory")) or f.get("model_id") == SECONDARY_MODEL


def likelihood(f: dict) -> str | None:
    """Descriptive likelihood, only for calibrated outputs (never for uncalibrated scores)."""
    if not f.get("calibrated") or f.get("score") is None:
        return None
    p = f["score"]
    return "high" if p >= 0.8 else "moderate" if p >= (f.get("threshold") or 0.5) else "low"


def positive(f: dict) -> bool:
    return f["status"] in ("suspected", "present", "indeterminate")


REGION_DISPLAY = {  # region labels as clinicians would write them
    "Nodule candidate": "Nodule",
    "Tumour-positive tile region": "Tumour-positive tissue region",
}


def region_label(x: dict) -> str:
    return REGION_DISPLAY.get(x["label"], x["label"])


def describe_region(x: dict) -> str:
    parts = [region_label(x)]
    if x.get("location"):
        parts.append(f"in the {x['location']}")
    text = " ".join(parts)
    extras = [v for v in (x.get("size"), x.get("characteristics")) if v]
    return text + (f" ({'; '.join(extras)})" if extras else "")


def finding_summary(f: dict, abnormalities: list[dict], reviews: dict) -> dict:
    regions = [x for x in abnormalities if x["id"] in f.get("abnormality_ids", [])]
    lk = likelihood(f)
    state = review_state(f, reviews)
    return {
        "id": f["id"],
        "name": name(f),
        "state": state,
        "state_label": STATE_LABEL[state],
        "status": f["status"],
        "likelihood": lk,
        "secondary": is_secondary(f),
        "localized": bool(regions),
        "location": "; ".join(dict.fromkeys(x["location"] for x in regions if x.get("location")))
        or f.get("location", ""),
        "regions": [describe_region(x) for x in regions],
        "urgency": f.get("urgency"),
        "category": f.get("category"),
    }


def clinical_findings(a: Analysis, include_rejected: bool = False) -> list[dict]:
    r = a.result or {}
    abns = r.get("abnormalities", [])
    out = []
    for f in r.get("findings", []):
        if not positive(f) or is_secondary(f):
            continue
        s = finding_summary(f, abns, a.reviews or {})
        if s["state"] == "rejected" and not include_rejected:
            continue
        out.append(s)
    order = {"confirmed": 0, "pending": 1, "uncertain": 1, "rejected": 2}
    return sorted(out, key=lambda s: (s["secondary"], order[s["state"]], s["urgency"] != "urgent"))


def reliable_measurements(a: Analysis) -> list[dict]:
    """Measurements derived from segmentation/detection geometry (not classifier scores)."""
    return [m for m in (a.result or {}).get("measurements", []) if "gate" not in m.get("method", "")]


def image_evidence(a: Analysis, study: Study) -> list[EvidenceItem]:
    """Evidence items describing THIS image in clinical language for the reasoning engine."""
    r = a.result or {}
    reviews = a.reviews or {}
    abns = r.get("abnormalities", [])
    items: list[EvidenceItem] = []

    def add(title: str, excerpt: str, strength: str, basis: str, finding_id: str | None = None, locs=()):
        items.append(
            EvidenceItem(
                id=f"IMG-{len(items) + 1}",
                kind="image",
                title=title,
                source="Image analysis",
                source_type="image_analysis",
                excerpt=excerpt,
                locator=ImageLocator(
                    analysis_id=a.id,
                    series_id=study.series[0].id if study.series else "",
                    finding_id=finding_id,
                    localization_ids=list(locs),
                )
                if study.series
                else None,
                strength=strength,
                strength_basis=basis,
            )
        )

    findings = r.get("findings", [])
    assessment = r.get("assessment") or {}
    if assessment:
        add(
            "Overall assessment",
            assessment.get("summary", ""),
            "moderate",
            "Whole-image assessment with measured performance on held-out data",
        )
    if r.get("observations"):
        add(
            "Imaging observations",
            " ".join(r["observations"]),
            "moderate",
            "Measured from the image (segmentation, detection and image statistics)",
        )
    primary_pos = [f for f in findings if positive(f) and not is_secondary(f)]
    for f in primary_pos:
        s = finding_summary(f, abns, reviews)
        if s["state"] == "rejected":
            add(
                f"{s['name']} - rejected on clinician review",
                f"A clinician reviewed and rejected the AI-detected '{s['name']}'. Do not report it as a finding.",
                "high",
                "Clinician review",
                f["id"],
            )
            continue
        bits = [f"{s['name']}: {s['state_label']}."]
        if s["likelihood"]:
            bits.append(f"Likelihood {s['likelihood']}.")
        if s["regions"]:
            bits.append("Localised region(s): " + "; ".join(s["regions"]) + ".")
        elif s["location"]:
            bits.append(f"Location: {s['location']}.")
        else:
            bits.append("No region could be localised on the image.")
        if f.get("status") == "indeterminate":
            bits.append("The overall image-level assessment is borderline (indeterminate).")
        if f.get("urgency") == "urgent":
            bits.append(f"Urgency: {f.get('urgency_basis', '')}")
        add(
            s["name"],
            " ".join(bits),
            "high" if s["state"] == "confirmed" else "moderate" if s["regions"] else "low",
            "Clinician-confirmed image finding"
            if s["state"] == "confirmed"
            else "AI-detected image finding (localised)"
            if s["regions"]
            else "AI-detected image finding without localisation",
            f["id"],
            {x["localization_id"] for x in abns if x["id"] in f.get("abnormality_ids", [])},
        )
    negatives = [name(f) for f in findings if f["status"] == "not_detected" and not is_secondary(f)]
    if negatives:
        add(
            "Not detected",
            "Not detected on this image: "
            + ", ".join(negatives)
            + ". Non-detection does not exclude disease.",
            "low",
            "Absence of an AI finding",
        )
    meas = reliable_measurements(a)
    if meas:
        add(
            "Measurements",
            "; ".join(f"{m['name']}: {m['value']} {m['unit']}" for m in meas),
            "moderate",
            "Measured from the image geometry",
        )
    quality = [i for q in (r.get("quality") or {}).values() for i in q.get("issues", [])]
    s0 = study.series[0] if study.series else None
    view = (s0.meta.get("ViewPosition") if s0 else None) or "not recorded"
    add(
        "Examination and image quality",
        f"{study.modality} examination"
        + (f", body part {study.body_part}" if study.body_part else "")
        + (f", projection {view}" if study.modality == "CXR" else "")
        + ". "
        + (
            f"Image quality issues: {' '.join(quality)} "
            if quality
            else "No technical image-quality issue flagged. "
        )
        + (" ".join(w for w in r.get("warnings", []) if "projection" in w.lower() or "flipped" in w.lower())),
        "moderate",
        "Acquisition metadata and image quality measurements",
    )
    return items


def topic_terms(a: Analysis) -> list[str]:
    """Clinical names of the most relevant positive findings (confirmed first) to focus literature retrieval."""
    return [s["name"] for s in clinical_findings(a)[:3]]
