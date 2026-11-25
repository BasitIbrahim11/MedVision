"""Treatment & Clinical Management for the findings of one analysed image.

Scope rules (enforced in code):
* A brief is always tied to an analysis and to that analysis's positive, non-rejected findings. With no such
  finding nothing is generated: the brief says "No abnormality detected by the current model" and that this does
  not rule out disease.
* The brief is educational information prepared automatically (no approval step). Clinician-confirmed findings
  are named as such; other findings are AI findings, and the brief explains how they are confirmed. An
  indeterminate image gets an "inconclusive" brief instead of condition-specific treatment.
* Content comes only from retrieved guideline / literature / MedlinePlus evidence (plus the clinical description
  of the image findings and any patient context the user supplied, which is labelled as user-provided).
  Individualised dosing is stripped; medications are listed only when named in the evidence, with regulatory
  text verbatim from FDA labels (openFDA).
* General management knowledge is kept separate from decisions that need a clinician who knows the patient.
"""

from __future__ import annotations

import logging
import re

from sqlalchemy.orm import Session

from app.agent import clinical
from app.core.db import session_scope
from app.db_models import Analysis, Study, TreatmentBrief
from app.rag import openfda, retrieve
from app.rag.sources import classify
from app.schemas.evidence import EvidenceItem, Verification
from app.services import grounded

log = logging.getLogger("medvision.treatment")

NO_ABNORMALITY = "No abnormality detected by the current model"
NO_ABNORMALITY_NOTE = (
    "The image analysis found no abnormality above its reporting thresholds, so no condition-specific treatment "
    "information is generated. This does not rule out disease: the analysis covers specific findings only and can "
    "miss abnormalities, and it cannot replace clinical assessment. If symptoms or clinical concern persist, a "
    "qualified clinician should evaluate the patient."
)
INCONCLUSIVE = "Inconclusive image"
INCONCLUSIVE_NOTE = (
    "The image analysis could not decide whether this image is normal or abnormal, so no condition-specific "
    "treatment information is generated. Correlate with symptoms and examination; comparison with earlier images "
    "or further imaging can resolve an inconclusive result. A qualified clinician should assess the patient if "
    "there is clinical concern."
)
SECTIONS = [
    "Condition overview and clinical significance",
    "Treatment objectives",
    "First-line and alternative treatment approaches",
    "Medication classes and their clinical roles",
    "Non-pharmacological management",
    "Surgical and procedural options",
    "Additional investigations",
    "Monitoring and follow-up",
    "Potential complications",
    "Prevention and prognosis",
    "Urgent warning signs",
    "Decisions for the treating clinician",
]
TREATMENT_TOKENS = {"short": 1400, "balanced": 2000, "detailed": 2600}  # per half (six sections)
# how much to write per section at each depth (the token budget above is only a ceiling)
SECTION_LENGTH = {
    "short": "1 short paragraph or 2-4 bullet points (about 40-80 words per section) with only the essential, "
    "concrete information",
    "balanced": "2-3 short paragraphs or 4-6 bullet points (about 80-150 words per section) with specific, concrete "
    "information",
    "detailed": "3-4 paragraphs or 6-10 bullet points (about 150-250 words per section) with comprehensive, specific "
    "information including alternatives, nuances and exceptions",
}
MAX_SOURCES = 14  # literature / guideline items across all searches (keeps the prompt within the LLM context)
# clinical finding name -> (condition, guideline retrieval query); other findings use their name
TOPICS = {
    "Tuberculosis-pattern lung abnormality": (
        "pulmonary tuberculosis",
        "pulmonary tuberculosis diagnosis treatment guideline",
    ),
    "Airspace consolidation": ("pneumonia", "community-acquired pneumonia adults management guideline"),
    "Focal lung abnormality": ("focal lung opacity", "abnormal chest radiograph lung opacity evaluation"),
    "Abnormal chest radiograph": ("abnormal chest radiograph", "abnormal chest radiograph evaluation"),
    "Brain tumour (features most consistent with meningioma)": (
        "meningioma",
        "meningioma management guideline surgery radiotherapy",
    ),
    "Brain tumour (features most consistent with glioma)": ("glioma", "glioma diagnosis treatment guideline"),
    "Brain tumour (features most consistent with pituitary tumour)": (
        "pituitary adenoma",
        "pituitary adenoma management guideline",
    ),
    "Brain tumour": ("brain tumour", "brain tumour diagnosis management guideline"),
    "Pulmonary nodule": ("pulmonary nodule", "incidental pulmonary nodule management guideline Fleischner"),
    "Intracranial mass with glioma-type components": ("glioma", "glioma diagnosis treatment guideline"),
    "Enlarged cardiac silhouette": ("cardiomegaly", "cardiomegaly evaluation echocardiography heart failure"),
    "Pleural effusion": ("pleural effusion", "pleural effusion investigation management guideline"),
    "Pneumothorax": ("pneumothorax", "spontaneous pneumothorax management guideline"),
    "Pneumonia": ("pneumonia", "community-acquired pneumonia adults management guideline"),
    "Consolidation": ("pneumonia", "community-acquired pneumonia adults management guideline"),
    "Pulmonary infiltrate": ("pneumonia", "community-acquired pneumonia adults management guideline"),
    "Pulmonary oedema": ("pulmonary oedema", "acute heart failure pulmonary oedema management guideline"),
    "Cardiomegaly": ("cardiomegaly", "cardiomegaly evaluation echocardiography heart failure"),
    "Mass": ("lung mass", "lung mass suspected lung cancer diagnostic evaluation guideline"),
    "Nodule": ("pulmonary nodule", "pulmonary nodule management guideline"),
    "Metastatic carcinoma in lymph-node tissue": (
        "lymph node metastasis",
        "breast cancer sentinel lymph node metastasis management guideline",
    ),
    # specialist modalities (pipeline/specialist.py finding names; a count suffix " (...)" is ignored)
    "Malaria parasite-infected red blood cell": ("malaria", "malaria diagnosis treatment WHO guideline"),
    "Malaria parasite-infected red blood cells": ("malaria", "malaria diagnosis treatment WHO guideline"),
    "Nucleated red blood cell": (
        "nucleated red blood cells in peripheral blood",
        "nucleated red blood cells peripheral blood significance evaluation",
    ),
    "Immature granulocyte": (
        "immature granulocytes in peripheral blood",
        "immature granulocytes peripheral blood sepsis evaluation",
    ),
    "Melanoma pattern": ("melanoma", "cutaneous melanoma diagnosis management guideline"),
    "Basal cell carcinoma pattern": ("basal cell carcinoma", "basal cell carcinoma management guideline"),
    "Actinic keratosis / intraepithelial carcinoma pattern": (
        "actinic keratosis",
        "actinic keratosis Bowen disease management guideline",
    ),
    "Choroidal neovascularisation": (
        "neovascular age-related macular degeneration",
        "neovascular age-related macular degeneration anti-VEGF guideline",
    ),
    "Diabetic macular oedema": ("diabetic macular oedema", "diabetic macular edema treatment guideline"),
    "Drusen": (
        "age-related macular degeneration",
        "age-related macular degeneration drusen monitoring guideline",
    ),
    "Polyp": ("colorectal polyp", "colorectal polyp polypectomy surveillance guideline"),
    "Dye-lifted polyp": ("colorectal polyp", "endoscopic mucosal resection colorectal polyp guideline"),
    "Ulcerative colitis pattern": ("ulcerative colitis", "ulcerative colitis management guideline"),
    "Oesophagitis": (
        "reflux oesophagitis",
        "erosive esophagitis gastroesophageal reflux management guideline",
    ),
    "Barrett's oesophagus pattern": (
        "Barrett's oesophagus",
        "Barrett esophagus surveillance management guideline",
    ),
    "Invasive ductal carcinoma": ("breast cancer", "early breast cancer diagnosis treatment guideline"),
    "Invasive lobular carcinoma": ("breast cancer", "invasive lobular breast cancer treatment guideline"),
    "Mucinous carcinoma": ("breast cancer", "early breast cancer diagnosis treatment guideline"),
    "Papillary carcinoma": ("breast cancer", "papillary breast carcinoma management"),
    "Phyllodes tumour": ("phyllodes tumour", "phyllodes tumor breast management guideline"),
    "Malignant breast tumour pattern": ("breast cancer", "early breast cancer diagnosis treatment guideline"),
    "Lung adenocarcinoma": (
        "non-small cell lung cancer",
        "non-small cell lung cancer adenocarcinoma treatment guideline",
    ),
    "Lung squamous cell carcinoma": (
        "non-small cell lung cancer",
        "squamous non-small cell lung cancer treatment guideline",
    ),
    "Colon adenocarcinoma": ("colorectal cancer", "colon cancer staging treatment guideline"),
    "Breast mass suspicious for malignancy": (
        "suspected breast cancer",
        "breast mass ultrasound BI-RADS biopsy guideline",
    ),
    "Breast mass": ("breast mass", "mammography breast mass diagnostic workup BI-RADS guideline"),
    "Suspected tracer-avid lesion": (
        "FDG-avid lesion on PET",
        "FDG PET/CT focal uptake evaluation biopsy staging guideline",
    ),
    "Calcification cluster": (
        "breast calcifications",
        "mammographic microcalcifications diagnostic workup biopsy guideline",
    ),
    "Benign-appearing breast mass": (
        "benign breast mass",
        "probably benign breast mass ultrasound follow-up guideline",
    ),
}
MED_LINE = re.compile(r"^\s*MEDICATIONS?\s*:\s*(.*)$", re.I | re.M)
SAFETY_NOTICE = (
    "Educational information, not a prescription. Imaging alone cannot establish a diagnosis or a treatment plan: "
    "treatment decisions, medicines and doses are made by a qualified clinician using the patient's history, "
    "examination and test results."
)


def positive_findings(a: Analysis, finding_ids: list[str] | None = None) -> list[dict]:
    """Positive, non-rejected findings (density is a breast property, not a condition to treat)."""
    fs = [
        f
        for f in (a.result or {}).get("findings", [])
        if f["status"] in ("suspected", "present") and not clinical.is_secondary(f)
    ]
    rejected = {fid for fid, rv in (a.reviews or {}).items() if rv.get("decision") == "rejected"}
    # density is a breast property; a normal cell type identified on a blood film is not a condition to treat
    fs = [
        f
        for f in fs
        if f["id"] not in rejected
        and f.get("category") != "density"
        and not (f.get("category") == "cell" and f["status"] == "present")
    ]
    if finding_ids:
        fs = [f for f in fs if f["id"] in finding_ids]
    confirmed = {fid for fid, rv in (a.reviews or {}).items() if rv.get("decision") == "confirmed"}
    return sorted(
        fs, key=lambda f: (f["id"] not in confirmed, clinical.is_secondary(f), -(f.get("score") or 0))
    )


def conditions_for(findings: list[dict]) -> list[tuple[str, str]]:
    seen, out = set(), []
    for f in findings:
        n = clinical.name(f)
        cond, query = TOPICS.get(n) or TOPICS.get(n.split(" (")[0], (n.lower(), f"{n} management guideline"))
        if cond not in seen:
            seen.add(cond)
            out.append((cond, query))
    return out[:3]


def no_abnormality_content() -> dict:
    return {
        "no_abnormality": True,
        "message": NO_ABNORMALITY,
        "note": NO_ABNORMALITY_NOTE,
        "findings": [],
        "sections": [],
        "evidence": [],
    }


def inconclusive_content() -> dict:
    return {
        "no_abnormality": True,
        "inconclusive": True,
        "message": INCONCLUSIVE,
        "note": INCONCLUSIVE_NOTE,
        "findings": [],
        "sections": [],
        "evidence": [],
    }


def is_inconclusive(a: Analysis) -> bool:
    return ((a.result or {}).get("assessment") or {}).get("category") == "indeterminate"


def create_brief(
    db: Session, owner_id: str, a: Analysis, finding_ids: list[str], detail: str, context: str = ""
) -> TreatmentBrief:
    """Create a brief for the selected findings; completed immediately when there is nothing to address.
    Callers run ``generate_treatment`` for briefs that are still queued."""
    findings = positive_findings(a, finding_ids)
    if finding_ids and len(findings) != len(set(finding_ids)):
        raise ValueError("Only positive, non-rejected findings of this analysis can be selected")
    if not findings:
        inconclusive = is_inconclusive(a)
        b = TreatmentBrief(
            owner_id=owner_id,
            analysis_id=a.id,
            condition=INCONCLUSIVE if inconclusive else NO_ABNORMALITY,
            detail=detail,
            status="completed",
            content=inconclusive_content() if inconclusive else no_abnormality_content(),
        )
    else:
        b = TreatmentBrief(
            owner_id=owner_id,
            analysis_id=a.id,
            condition=", ".join(c for c, _ in conditions_for(findings))[:255],
            detail=detail,
            content={"finding_ids": [f["id"] for f in findings], "patient_context": context.strip()[:2000]},
        )
    db.add(b)
    db.commit()
    db.refresh(b)
    return b


def _split(text: str) -> list[dict]:
    out, current = [], None
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s*(.+?)\s*$", line.strip())
        if m:
            title = m.group(1).strip("* ")
            match = next(
                (s for s in SECTIONS if s.lower()[:14] in title.lower() or title.lower()[:14] in s.lower()),
                title,
            )
            current = {"title": match, "body": ""}
            out.append(current)
            continue
        if current is None:
            current = {"title": SECTIONS[0], "body": ""}
            out.append(current)
        current["body"] += line + "\n"
    return [{"title": s["title"], "body": s["body"].strip()} for s in out if s["body"].strip()]


def _medications(text: str, evidence: list[EvidenceItem]) -> tuple[str, list[str]]:
    m = MED_LINE.search(text)
    if not m:
        return text, []
    names = [n.strip(" .*").lower() for n in re.split(r"[,;]", m.group(1)) if n.strip(" .*")]
    corpus = " ".join(e.excerpt.lower() for e in evidence)
    grounded_names = [n for n in names if n and n != "none" and n in corpus][:5]
    return MED_LINE.sub("", text).strip(), grounded_names


def build(brief: TreatmentBrief, db) -> dict:
    a = db.get(Analysis, brief.analysis_id)
    study = db.get(Study, a.study_id)
    findings = positive_findings(a, (brief.content or {}).get("finding_ids"))
    if not findings:
        return inconclusive_content() if is_inconclusive(a) else no_abnormality_content()
    context = (brief.content or {}).get("patient_context", "")
    conditions = conditions_for(findings)
    reviews = a.reviews or {}
    summaries = [
        clinical.finding_summary(f, (a.result or {}).get("abnormalities", []), reviews) for f in findings
    ]
    img_items = clinical.image_evidence(a, study)
    if context:
        img_items.append(
            EvidenceItem(
                id=f"IMG-{len(img_items) + 1}",
                kind="unverified",
                title="Patient context provided by the user",
                source="User-provided context",
                source_type="user",
                excerpt=context,
                strength="insufficient",
                strength_basis="Not verified by MedVision",
            )
        )
    urgent = [
        f"{clinical.name(f)}: {f.get('urgency_basis', '')}" for f in findings if f.get("urgency") == "urgent"
    ]
    retrieval, lit, passages, seen = None, [], {}, set()
    searches = [
        (q, retrieve.keywords(cond) + [extra])
        for cond, query in conditions
        for q, extra in (
            (query, "treatment"),
            (f"{cond} complications prognosis prevention", "prognosis"),
            (f"{cond} drug therapy medications", "therapy"),
        )
    ]
    for query, topic in searches:
        r = retrieve.gather(db, query, detail="balanced", topic_terms=topic)
        retrieval = retrieval or r
        for e in r.evidence:
            if len(lit) >= MAX_SOURCES:
                break
            key = e.url or e.title
            if key in seen:
                continue
            seen.add(key)
            original_id = e.id  # evidence from several retrievals is renumbered into one sequence
            e.id = f"{'GDL' if e.kind == 'guideline' else 'LIT'}-{len(lit) + 1}"
            lit.append(e)
            passages[e.id] = r.passages.get(original_id, e.excerpt)
    findings_text = "; ".join(f"{s['name']} ({s['state_label']})" for s in summaries)

    def task_for(headings: list[str]) -> str:
        return (
            f"Imaging study ({study.modality}). Image findings: {findings_text}. Possible clinical "
            "conditions: "
            + ", ".join(c for c, _ in conditions)
            + ".\n"
            + (
                "Patient context supplied by the user (unverified) is in the user-provided evidence item.\n"
                if context
                else ""
            )
            + "Write treatment and clinical-management information limited to these findings, using exactly these "
            "markdown headings and no others: "
            + "; ".join(f"'## {h}'" for h in headings)
            + ". This is clinical-management information for healthcare professionals and informed patients: write "
            f"every section in professional but plain language, as {SECTION_LENGTH.get(brief.detail, SECTION_LENGTH['balanced'])}, "
            "citing LIT/GDL/FDA items for each clinical statement. Section guidance: 'Condition overview and clinical "
            "significance' - what the condition is, typical causes and why it matters; 'Treatment objectives' - the goals "
            "of management; 'First-line and alternative treatment approaches' - guideline-recommended first-line care and "
            "alternatives when first-line care is unsuitable or fails; 'Medication classes and their clinical roles' - "
            "medicine classes and representative named drugs as stated in the evidence, what each does and when it is "
            "used, never doses, regimens or durations; 'Non-pharmacological management' - supportive care, lifestyle, "
            "rehabilitation; 'Surgical and procedural options' - procedures and their indications, or state that surgery "
            "is not usually part of management; 'Additional investigations' - tests that confirm the diagnosis and guide "
            "treatment (the image findings are AI findings unless marked clinician-confirmed, so start here with how they "
            "are confirmed); 'Monitoring and follow-up' - what is monitored and when follow-up imaging is used; "
            "'Potential complications' - of the condition and of its treatment; 'Prevention and prognosis'; 'Urgent "
            "warning signs' - symptoms that need emergency assessment; 'Decisions for the treating clinician' - what "
            "depends on the individual patient (confirming the diagnosis, choice of medicines, dosing, contraindications, "
            "patient preferences). If the evidence does not cover a section, say so briefly instead of guessing. Do not "
            "mention software, models or scores. After the last section add one line 'MEDICATIONS: <comma-separated "
            "generic drug names mentioned in the evidence, or none>'."
        )
        # two halves: the language model writes far fuller sections when it has six to write instead of twelve

    halves = [SECTIONS[:6], SECTIONS[6:]]
    answers = [
        grounded.generate(
            task_for(h),
            evidence=img_items + lit,
            passages=passages,
            detail=brief.detail,
            retrieval=retrieval,
            extra_rules="Remember: no dosages, no patient-specific prescribing.",
            max_tokens=TREATMENT_TOKENS.get(brief.detail, 2400),
        )
        for h in halves
    ]
    ans = answers[0]
    sections, meds = {}, []
    for part, wanted in zip(answers, halves, strict=True):
        t, m = _medications(part.answer, img_items + lit)
        meds += [x for x in m if x not in meds]
        for sec in _split(t):  # keep each half's own headings only (the model sometimes writes extra ones)
            if sec["title"] in wanted and sec["title"] not in sections:
                sections[sec["title"]] = sec
    verification = Verification(
        claims=[c for x in answers for c in x.verification.claims],
        supported=sum(x.verification.supported for x in answers),
        weak=sum(x.verification.weak for x in answers),
        unsupported=sum(x.verification.unsupported for x in answers),
        removed_content=[c for x in answers for c in x.verification.removed_content],
    )
    fda_items = []
    for i, med in enumerate(meds, start=1):
        doc = openfda.label(med)
        if doc is None:
            continue
        info = classify(doc)
        fda_items.append(
            EvidenceItem(
                id=f"FDA-{i}",
                kind=info["kind"],
                title=doc.title,
                source=doc.journal,
                source_type="openfda",
                url=doc.url,
                published=doc.published or None,
                excerpt=doc.text,
                strength=info["strength"],
                strength_basis=info["strength_basis"],
                limitations=[
                    "Maturity: established",
                    "Regulatory labeling; not patient-specific; dosage sections intentionally omitted",
                ],
            )
        )
    return {
        "no_abnormality": False,
        "condition": ", ".join(c for c, _ in conditions),
        "findings": [
            {
                "id": f["id"],
                "label": s["name"],
                "state": s["state"],
                "confirmed": s["state"] == "confirmed",
                "urgency": f.get("urgency"),
            }
            for f, s in zip(findings, summaries, strict=True)
        ],
        "finding_ids": [f["id"] for f in findings],
        "patient_context": context,
        "safety_notice": SAFETY_NOTICE,
        "urgent_findings": urgent,
        "sections": [sections[h] for h in SECTIONS if h in sections],
        "medication_labels": [e.model_dump(mode="json") for e in fda_items],
        "evidence": [e.model_dump(mode="json") for e in ans.evidence + fda_items],
        "verification": verification.model_dump(mode="json"),
        "sufficiency": ans.evidence_sufficiency,
        "maturity": ans.evidence_maturity,
        "warnings": sorted({w for x in answers for w in x.warnings}),
        "model": ans.model,
    }


def generate_treatment(brief_id: str) -> None:
    with session_scope() as db:
        brief = db.get(TreatmentBrief, brief_id)
        brief.status = "running"
        db.commit()
        try:
            brief.content = build(brief, db)
            brief.status = "completed"
        except Exception as exc:
            log.exception("treatment brief %s failed", brief_id)
            brief.status, brief.error = "failed", f"{exc.__class__.__name__}: {exc}"
