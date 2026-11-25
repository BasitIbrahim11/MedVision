"""Specialist analyses: microscopy, histopathology, endoscopy, dermoscopy, retinal OCT and breast ultrasound.

Every step runs one MedVision specialist model (``app.ai.specialist``) and reports only what it produced:
* classification -> one primary finding (or an indeterminate result below the validated abstention threshold), with
  calibrated (temperature-scaled) probabilities and the measured held-out performance of that class;
* segmentation -> outlined regions (connected components of the validated pixel threshold);
* detection -> labelled boxes and per-field counts.

This module holds the clinical presentation of the model class keys. What a class means clinically is decided here,
once: ``disease`` classes are suspected findings (abnormal study), ``benign`` classes are identified findings that do
not make the study abnormal unless ``abnormal_study`` is set, ``normal`` classes produce no finding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from app.ai import specialist as sp
from app.pipeline.context import Context, SeriesData
from app.schemas.analysis import Abnormality, Assessment, Finding, Localization, Measurement


@dataclass(frozen=True)
class Label:
    name: str
    kind: str  # disease | benign | normal
    info_key: str | None = None
    urgency: str | None = None  # urgent | follow_up | routine (disease classes)
    abnormal_study: bool | None = None  # override: does this class make the study abnormal?


@dataclass(frozen=True)
class Spec:
    model: str  # file stem in data/models/medvision
    labels: dict[str, Label]
    location: str  # where the finding lies by definition (no anatomical frame exists for these images)
    confirm: str  # what confirms the result clinically
    category: str = "pathology"


URGENCY_BASIS = {
    "urgent": "This finding type can need prompt treatment: immediate clinician review is advised.",
    "follow_up": "Specialist assessment and follow-up are needed.",
    "routine": "Correlate clinically.",
}

SPECS: dict[str, Spec] = {
    "malaria_cell_v1": Spec(
        model="malaria_cell_v1",
        labels={
            "parasitized": Label(
                "Malaria parasite-infected red blood cell", "disease", "micro:malaria_infected", "urgent"
            ),
            "uninfected": Label("Uninfected red blood cell", "normal"),
        },
        location="Single red blood cell (thin blood film)",
        confirm="Visual detection only: malaria must be confirmed by expert microscopy of thick and thin films or a "
        "rapid diagnostic test; species and parasite density cannot be determined from one cell.",
        category="cell",
    ),
    "malaria_smear_detect_v1": Spec(
        model="malaria_smear_detect_v1",
        labels={
            "red_cell": Label("Red blood cell", "normal"),
            "infected_cell": Label(
                "Parasite-infected red blood cell", "disease", "micro:malaria_infected", "urgent"
            ),
            "white_cell": Label("White blood cell", "benign", "micro:white_cell"),
        },
        location="Thin blood film field",
        confirm="Visual detection only: confirm by expert microscopy (thick and thin films) or a rapid diagnostic "
        "test; the count is for this field only and is not a validated parasitaemia.",
        category="cell",
    ),
    "blood_smear_detect_v1": Spec(
        model="blood_smear_detect_v1",
        labels={
            "red_cell": Label("Red blood cell", "normal"),
            "white_cell": Label("White blood cell", "benign", "micro:white_cell"),
            "platelet": Label("Platelet", "normal"),
        },
        location="Peripheral blood film field",
        confirm="Counts are for this field only; a full blood count and a manual differential on many fields are "
        "needed for clinical values.",
        category="cell",
    ),
    "blood_cell_type_v2": Spec(
        model="blood_cell_type_v2",
        labels={
            "basophil": Label("Basophil", "benign", "micro:basophil"),
            "eosinophil": Label("Eosinophil", "benign", "micro:eosinophil"),
            "erythroblast": Label(
                "Nucleated red blood cell (erythroblast)", "disease", "micro:erythroblast", "follow_up"
            ),
            "immature_granulocyte": Label(
                "Immature granulocyte", "disease", "micro:immature_granulocyte", "follow_up"
            ),
            "lymphocyte": Label("Lymphocyte", "benign", "micro:lymphocyte"),
            "monocyte": Label("Monocyte", "benign", "micro:monocyte"),
            "neutrophil": Label("Neutrophil", "benign", "micro:neutrophil"),
            "platelet": Label("Platelet", "benign", "micro:platelet"),
        },
        location="Peripheral blood cell",
        confirm="The type of individual cells does not establish a diagnosis; a differential count over many cells "
        "and the full blood count are interpreted together.",
        category="cell",
    ),
    "gi_endoscopy_v1": Spec(
        model="gi_endoscopy_v1",
        labels={
            "normal_cecum": Label("Normal caecum", "normal"),
            "normal_pylorus": Label("Normal pylorus", "normal"),
            "normal_z_line": Label("Normal Z-line (gastro-oesophageal junction)", "normal"),
            "retroflex_rectum": Label("Rectum in retroflexion (normal view)", "normal"),
            "retroflex_stomach": Label("Stomach in retroflexion (normal view)", "normal"),
            "adequate_bowel_preparation": Label("Adequate bowel preparation", "normal"),
            "inadequate_bowel_preparation": Label(
                "Inadequate bowel preparation", "disease", "endo:bowel_prep", "routine"
            ),
            "esophagitis": Label("Oesophagitis", "disease", "endo:esophagitis", "follow_up"),
            "barretts": Label("Barrett's oesophagus pattern", "disease", "endo:barretts", "follow_up"),
            "polyp": Label("Polyp", "disease", "endo:polyp", "follow_up"),
            "dyed_lifted_polyp": Label(
                "Dye-lifted polyp (before endoscopic resection)",
                "disease",
                "endo:dyed_lifted_polyp",
                "follow_up",
            ),
            "dyed_resection_margin": Label(
                "Resection margin after polyp removal", "benign", "endo:resection_margin", abnormal_study=True
            ),
            "ulcerative_colitis": Label(
                "Ulcerative colitis pattern", "disease", "endo:ulcerative_colitis", "follow_up"
            ),
        },
        location="Gastrointestinal tract (endoscopic view)",
        confirm="Endoscopic impression from one frame; histology of biopsies and the full procedure findings decide.",
    ),
    "polyp_segment_v1": Spec(
        model="polyp_segment_v1",
        labels={"polyp": Label("Polyp", "disease", "endo:polyp", "follow_up")},
        location="Colon (endoscopic view)",
        confirm="Outline from one frame; size and histology are assessed during the procedure.",
    ),
    "skin_lesion_v1": Spec(
        model="skin_lesion_v1",
        labels={
            "melanoma": Label("Melanoma pattern", "disease", "derm:melanoma", "urgent"),
            "basal_cell_carcinoma": Label("Basal cell carcinoma pattern", "disease", "derm:bcc", "follow_up"),
            "actinic_keratosis": Label(
                "Actinic keratosis / intraepithelial carcinoma pattern", "disease", "derm:akiec", "follow_up"
            ),
            "melanocytic_nevus": Label("Benign-appearing melanocytic naevus", "benign", "derm:nevus"),
            "benign_keratosis": Label("Benign keratosis-like lesion", "benign", "derm:bkl"),
            "dermatofibroma": Label("Dermatofibroma", "benign", "derm:dermatofibroma"),
            "vascular_lesion": Label("Vascular skin lesion", "benign", "derm:vascular"),
        },
        location="Skin lesion (dermoscopic view)",
        confirm="Dermoscopic pattern only: a dermatologist's examination and, where indicated, excision histology "
        "decide the diagnosis.",
    ),
    "skin_lesion_segment_v1": Spec(
        model="skin_lesion_segment_v1",
        labels={"lesion": Label("Skin lesion", "benign", "derm:lesion")},
        location="Skin",
        confirm="Lesion outline only.",
    ),
    "retinal_oct_v1": Spec(
        model="retinal_oct_v1",
        labels={
            "cnv": Label("Choroidal neovascularisation", "disease", "oct:cnv", "urgent"),
            "dme": Label("Diabetic macular oedema", "disease", "oct:dme", "follow_up"),
            "drusen": Label("Drusen", "disease", "oct:drusen", "routine"),
            "normal": Label("Normal retina", "normal"),
        },
        location="Retina / macula (OCT B-scan)",
        confirm="One B-scan; an ophthalmologist reviews the full OCT volume and examination.",
    ),
    "breast_histology_v1": Spec(
        model="breast_histology_v1",
        labels={
            "adenosis": Label("Adenosis (benign)", "benign", "path:breast_adenosis", abnormal_study=True),
            "fibroadenoma": Label(
                "Fibroadenoma (benign)", "benign", "path:fibroadenoma", abnormal_study=True
            ),
            "phyllodes_tumor": Label("Phyllodes tumour", "disease", "path:phyllodes", "follow_up"),
            "tubular_adenoma": Label(
                "Tubular adenoma (benign)", "benign", "path:tubular_adenoma", abnormal_study=True
            ),
            "ductal_carcinoma": Label(
                "Invasive ductal carcinoma", "disease", "path:ductal_carcinoma", "follow_up"
            ),
            "lobular_carcinoma": Label(
                "Invasive lobular carcinoma", "disease", "path:lobular_carcinoma", "follow_up"
            ),
            "mucinous_carcinoma": Label(
                "Mucinous carcinoma", "disease", "path:mucinous_carcinoma", "follow_up"
            ),
            "papillary_carcinoma": Label(
                "Papillary carcinoma", "disease", "path:papillary_carcinoma", "follow_up"
            ),
            # the reported level (config report_level "group"): the 8 types were not reliable across patients
            "malignant": Label(
                "Malignant breast tumour pattern (carcinoma)", "disease", "path:breast_carcinoma", "follow_up"
            ),
            "benign": Label(
                "Benign breast tumour pattern", "benign", "path:breast_benign", abnormal_study=True
            ),
        },
        location="Breast tissue (H&E microscopy)",
        confirm="Histological pattern of one field; the diagnosis is made by a pathologist on the whole specimen "
        "(with immunohistochemistry where needed).",
        category="tissue",
    ),
    "lung_colon_histology_v1": Spec(
        model="lung_colon_histology_v1",
        labels={
            "lung_adenocarcinoma": Label(
                "Lung adenocarcinoma", "disease", "path:lung_adenocarcinoma", "follow_up"
            ),
            "lung_squamous_cell_carcinoma": Label(
                "Lung squamous cell carcinoma", "disease", "path:lung_scc", "follow_up"
            ),
            "lung_benign": Label("Benign lung tissue", "normal"),
            "colon_adenocarcinoma": Label(
                "Colon adenocarcinoma", "disease", "path:colon_adenocarcinoma", "follow_up"
            ),
            "colon_benign": Label("Benign colonic tissue", "normal"),
        },
        location="Lung or colon tissue (H&E microscopy)",
        confirm="Histological pattern of one field; the diagnosis is made by a pathologist on the whole specimen.",
        category="tissue",
    ),
    "breast_ultrasound_v1": Spec(
        model="breast_ultrasound_v1",
        labels={
            "normal": Label("No breast mass", "normal"),
            "benign": Label(
                "Benign-appearing breast mass", "benign", "us:breast_benign", abnormal_study=True
            ),
            "malignant": Label(
                "Breast mass suspicious for malignancy", "disease", "us:breast_malignant", "urgent"
            ),
        },
        location="Breast (ultrasound)",
        confirm="One ultrasound image: BI-RADS assessment of the full examination and, where indicated, biopsy "
        "decide management.",
    ),
    "breast_ultrasound_segment_v1": Spec(
        model="breast_ultrasound_segment_v1",
        labels={"lesion": Label("Breast lesion", "disease", "us:breast_lesion")},
        location="Breast (ultrasound)",
        confirm="Lesion outline only.",
    ),
}


# ------------------------------------------------------------------------------------------------ helpers


def model_id(stem: str) -> str:
    return sp.load_config(stem)["id"]


def _pct(v: float | None) -> str:
    return f"{v:.0%}" if v is not None else "n/a"


def validation_text(stem: str, cls: str | None = None) -> str:
    """Measured held-out (and external) performance, in one line; 'Not independently evaluated.' otherwise."""
    cfg = sp.load_config(stem)
    parts = []
    grouped = cfg.get("report_level") == "group"
    for split, v in (cfg.get("validation") or {}).items():
        if split.endswith("_groups") != grouped:
            continue
        split = split.removesuffix("_groups")
        where = "held-out test" if split == "test" else f"external test ({split.replace('_', ' ')})"
        if cfg["kind"] == "classify":
            pc = (v.get("per_class") or {}).get(cls) if cls else None
            if pc and pc.get("n_pos"):
                parts.append(
                    f"{where} (n={v['n']}, {pc['n_pos']} with this class): sensitivity {_pct(pc['sensitivity'])}, "
                    f"specificity {_pct(pc['specificity'])}, precision {_pct(pc['precision'])}"
                    + (f", AUROC {pc['auroc']:.2f}" if pc.get("auroc") else "")
                )
            else:
                parts.append(
                    f"{where} (n={v['n']}): accuracy {_pct(v['accuracy'])}, balanced accuracy {_pct(v['balanced_accuracy'])}"
                )
        elif cfg["kind"] == "segment":
            parts.append(
                f"{where} (n={v['n']} images): Dice {v['dice_mean']:.2f}, lesions found {_pct(v.get('lesion_detected_rate'))}"
            )
        else:
            pc = (v.get("per_class") or {}).get(cls) if cls else None
            if pc:
                parts.append(
                    f"{where} ({v['n_images']} images): recall {_pct(pc['recall'])}, precision {_pct(pc['precision'])}, "
                    f"mean count error {pc['count_mae_per_image']} per image"
                )
    return ("; ".join(parts) + ".") if parts else "Not independently evaluated."


def _region_mask(prob: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    mask = prob >= cfg.get("pixel_threshold", 0.5)
    lab, n = ndimage.label(mask)
    keep = np.zeros_like(lab)
    min_px = cfg.get("min_region_fraction", 0.002) * mask.size
    sizes = ndimage.sum(mask, lab, range(1, n + 1)) if n else []
    order = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= min_px][:5]
    for k, i in enumerate(order, 1):
        keep[lab == i] = k
    return keep.astype(np.uint8), len(order)


def _where(box: list[float], shape: tuple[int, int]) -> str:
    """Position within the image (these images have no anatomical coordinate frame)."""
    h, w = shape
    cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    v = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "central"
    hz = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    return (
        "centre of the image"
        if v == "central" and hz == "centre"
        else f"{v} {hz} of the image".replace("central ", "")
    )


def _record(ctx: Context, stem: str, stats: dict, s: SeriesData) -> None:
    mid = model_id(stem)
    ctx.record_model(mid, stats, [s.id])
    ctx.add_limitations(mid)


def assess(ctx: Context, category: str, summary: str, stem: str, p: float | None = None) -> None:
    """Set the study assessment; a later abnormal or indeterminate step never gets overwritten by a normal one."""
    rank = {"normal": 0, "indeterminate": 1, "abnormal": 2}
    if ctx.assessment is None or rank[category] > rank.get(ctx.assessment.category, -1):
        ctx.assessment = Assessment(
            category=category,
            summary=summary,
            probability=p,
            model_id=model_id(stem),
            basis=validation_text(stem),
        )
    elif rank[category] == rank[ctx.assessment.category] and summary not in ctx.assessment.summary:
        ctx.assessment.summary += " " + summary


# ------------------------------------------------------------------------------------------------ classify


def _is_abnormal(lab: Label) -> bool:
    return lab.abnormal_study if lab.abnormal_study is not None else lab.kind == "disease"


def _disease_level(ctx, s, stem, spec, cfg, probs, ranked, semantics) -> str | None:
    """The class is uncertain, but the image may still be clearly abnormal (or clearly normal): the summed
    probability of the abnormal classes against the validation-chosen cut-offs (scripts/select_disease_level.py).
    Returns None when it did not decide, else the id of the finding it added ("" for normal). The candidate
    diseases are named, none is asserted."""
    dl = cfg.get("disease_level") or {}
    hi, lo = dl.get("abnormal_at_or_above"), dl.get("normal_at_or_below")
    if hi is None and lo is None:
        return None
    pa = sum(p for k, p in probs.items() if _is_abnormal(spec.labels[k]))
    cands = [spec.labels[k] for k, _ in ranked if _is_abnormal(spec.labels[k])][:2]
    test = dl.get("test", {})
    if hi is not None and pa >= hi and cands:
        side = test.get("abnormal_side", {})
        names = " or ".join(c.name[0].lower() + c.name[1:] for c in cands)
        fid = ctx.next_id("F")
        ctx.findings.append(
            Finding(
                id=fid,
                label=f"Abnormality present: {names} (type not confirmed)",
                category=spec.category,
                status="suspected",
                score=round(pa, 4),
                threshold=hi,
                calibrated=True,
                score_semantics=f"Summed calibrated probability of the abnormal classes; {semantics}",
                model_id=cfg["id"],
                series_id=s.id,
                location=spec.location,
                location_basis="Whole-image classification of this image type",
                description=(
                    f"The image is abnormal (abnormal classes together {pa:.0%}), but the type could not be decided: "
                    + ", ".join(f"{spec.labels[k].name} {p:.0%}" for k, p in ranked[:3])
                    + f". {spec.confirm}"
                ),
                localization_note="This result comes from the whole image; no single region is outlined.",
                urgency=cands[0].urgency,
                urgency_basis=URGENCY_BASIS.get(cands[0].urgency or "", ""),
                validation=(
                    f"Disease-level decision on images whose type is uncertain: on held-out test images "
                    f"{side.get('precision', 0):.0%} of {side.get('n', 0)} called abnormal were abnormal."
                ),
                info_key=cands[0].info_key,
                primary=True,
            )
        )
        assess(ctx, "abnormal", f"Abnormality present; type not confirmed (most likely {names}).", stem, pa)
        return fid
    if lo is not None and pa <= lo:
        assess(
            ctx, "normal", "No abnormality identified (the normal finding type is uncertain).", stem, 1 - pa
        )
        return ""
    return None


def classify(
    ctx: Context, s: SeriesData, stem: str, image: np.ndarray | None = None
) -> tuple[str, bool, str | None]:
    """Run one classification task -> (top class, decided, finding id of the reported finding or None)."""
    spec, cfg = SPECS[stem], sp.load_config(stem)
    ctx.progress(f"{cfg['id'].replace('medvision-', '').replace('-', ' ')} classification")
    probs, stats = sp.classify(stem, s.image if image is None else image)
    _record(ctx, stem, stats, s)
    decision = cfg
    if cfg.get("report_level") == "group":  # e.g. benign / malignant: the member classes are not reported
        probs = {g: sum(probs[c] for c in members) for g, members in cfg["groups"].items()}
        decision = {"decision": cfg["group_decision"]}
    top, p, decided = sp.decide(decision, probs)
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    lab = spec.labels[top]
    thr = decision.get("decision", {}).get("abstain_below", 0.0)
    semantics = (
        "Temperature-scaled softmax probability of the top class (calibrated on validation data); below "
        f"{thr:.2f} the result is reported as indeterminate."
    )
    if not decided:
        level = _disease_level(ctx, s, stem, spec, cfg, probs, ranked, semantics)
        if level is not None:  # abnormal / normal decided at disease level; the class stays undecided
            return top, False, level or None
    if not decided:
        a, b = (spec.labels[k].name for k, _ in ranked[:2])
        fid = ctx.next_id("F")
        ctx.findings.append(
            Finding(
                id=fid,
                label="Indeterminate result",
                category=spec.category,
                status="indeterminate",
                score=round(p, 4),
                threshold=thr,
                calibrated=True,
                score_semantics=semantics,
                model_id=cfg["id"],
                series_id=s.id,
                location=spec.location,
                description=f"The image pattern is not clear enough for a reliable result. Most likely: {a} "
                f"({ranked[0][1]:.0%}) or {b} ({ranked[1][1]:.0%}). {spec.confirm}",
                localization_note="Whole-image classification; no region is outlined for an indeterminate result.",
                urgency="routine",
                urgency_basis="Repeat or review the image; correlate clinically.",
                validation=validation_text(stem),
                primary=True,
            )
        )
        assess(
            ctx,
            "indeterminate",
            f"Indeterminate: most likely {a[0].lower() + a[1:]} or {b[0].lower() + b[1:]}.",
            stem,
            p,
        )
        return top, False, fid
    fid = None
    if lab.kind in ("disease", "benign"):
        fid = ctx.next_id("F")
        ctx.findings.append(
            Finding(
                id=fid,
                label=lab.name,
                category=spec.category,
                status="suspected" if lab.kind == "disease" else "present",
                score=round(p, 4),
                threshold=thr,
                calibrated=True,
                score_semantics=semantics,
                model_id=cfg["id"],
                series_id=s.id,
                location=spec.location,
                location_basis="Whole-image classification of this image type",
                description=spec.confirm,
                localization_note="This result comes from the whole image; no single region is outlined.",
                urgency=lab.urgency if lab.kind == "disease" else None,
                urgency_basis=URGENCY_BASIS.get(lab.urgency or "", ""),
                validation=validation_text(stem, top),
                info_key=lab.info_key,
                primary=True,
            )
        )
    if _is_abnormal(lab):
        assess(ctx, "abnormal", f"{lab.name}.", stem, p)
    else:
        what = lab.name[0].lower() + lab.name[1:]
        assess(ctx, "normal", f"No abnormality identified ({what}).", stem, p)
    for k, other in spec.labels.items():  # the evaluated disease classes this image was negative for
        if k != top and other.kind == "disease" and lab.kind == "normal":
            ctx.findings.append(
                Finding(
                    id=ctx.next_id("F"),
                    label=other.name,
                    category=spec.category,
                    status="not_detected",
                    model_id=cfg["id"],
                    series_id=s.id,
                    description="Not identified on this image.",
                    validation=validation_text(stem, k),
                    info_key=other.info_key,
                    primary=True,
                )
            )
    return top, True, fid


# ------------------------------------------------------------------------------------------------ segment


def outline(
    ctx: Context, s: SeriesData, stem: str, finding_id: str, region_name: str, info_key: str | None
) -> list[str]:
    """Segment the lesion and attach its outlined regions to ``finding_id``; returns the abnormality ids."""
    cfg = sp.load_config(stem)
    ctx.progress("lesion outline")
    prob, stats = sp.segment(stem, s.image)
    _record(ctx, stem, stats, s)
    ctx.cache[f"seg:{stem}:{s.id}"] = prob  # reused by the Image Analysis structures (no second inference)
    lab, n = _region_mask(prob, cfg)
    if not n:
        return []
    key = ctx.store_array(f"{s.id}-{stem}", mask=lab)
    lid = ctx.next_id("L")
    ctx.localizations.append(
        Localization(
            id=lid,
            series_id=s.id,
            kind="mask",
            source="segmentation",
            label=f"{region_name} outline",
            model_id=cfg["id"],
            storage_key=key,
            labels={str(k): f"{k}: {region_name}" for k in range(1, n + 1)},
            colors={str(k): "#f97316" for k in range(1, n + 1)},
            description=f"Segmentation (pixel threshold {cfg.get('pixel_threshold', 0.5)} chosen on validation data).",
        )
    )
    ids = []
    h, w = lab.shape
    for k in range(1, n + 1):
        m = lab == k
        ys, xs = np.nonzero(m)
        box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
        aid = ctx.next_id("A")
        ids.append(aid)
        frac = float(m.sum()) / (h * w)
        ctx.abnormalities.append(
            Abnormality(
                id=aid,
                finding_id=finding_id,
                label=region_name,
                series_id=s.id,
                model_id=cfg["id"],
                source="segmentation",
                localization_id=lid,
                mask_value=k,
                box=box,
                location=_where(box, (h, w)),
                location_basis="Position of the outlined region within the image",
                size=f"≈{100 * frac:.0f}% of the image area",
                score=round(float(prob[m].mean()), 3),
                metrics={"area_px": float(m.sum()), "image_fraction": round(frac, 4)},
                description=f"Outlined region (mean pixel probability {float(prob[m].mean()):.2f}).",
                info_key=info_key,
            )
        )
    f = next(x for x in ctx.findings if x.id == finding_id)
    f.abnormality_ids += ids
    f.localization_ids = sorted({*f.localization_ids, lid})
    f.localization_note = ""
    f.location_basis = "Outlined on the image"
    f.location = "; ".join(sorted({x.location for x in ctx.abnormalities if x.id in ids}))
    return ids


# ------------------------------------------------------------------------------------------------ detect


def detect(ctx: Context, s: SeriesData, stem: str) -> list[dict]:
    """Detect cells: count every class, outline the clinically relevant ones (disease and benign classes)."""
    spec, cfg = SPECS[stem], sp.load_config(stem)
    ctx.progress("cell detection")
    dets, stats = sp.detect(stem, s.image)
    _record(ctx, stem, stats, s)
    h, w = s.image.shape[:2]
    for cls, lab in spec.labels.items():
        n = sum(d["label"] == cls for d in dets)
        ctx.measurements.append(
            Measurement(
                name=f"{lab.name}s detected in this field",
                value=float(n),
                unit="cells",
                method=f"Faster R-CNN detections above the validated score threshold; {validation_text(stem, cls)}",
                model_id=cfg["id"],
            )
        )
    for d in dets:
        d["id"] = ctx.next_id("L")
        ctx.localizations.append(
            Localization(
                id=d["id"],
                series_id=s.id,
                kind="bbox",
                source="detection",
                label=spec.labels[d["label"]].name,
                model_id=cfg["id"],
                score=round(d["score"], 3),
                box=d["box"],
                description="Detection box.",
            )
        )
        d["where"] = _where(d["box"], (h, w))
    return dets


def boxes_to_finding(
    ctx: Context,
    s: SeriesData,
    stem: str,
    dets: list[dict],
    cls: str,
    label: str,
    info_key: str | None,
    status: str,
    urgency: str | None,
) -> str:
    cfg = sp.load_config(stem)
    spec = SPECS[stem]
    fid = ctx.next_id("F")
    ids = []
    for d in dets:
        aid = ctx.next_id("A")
        ids.append(aid)
        ctx.abnormalities.append(
            Abnormality(
                id=aid,
                finding_id=fid,
                label=d.get("display", spec.labels[d["label"]].name),
                series_id=s.id,
                model_id=cfg["id"],
                source="detection",
                localization_id=d["id"],
                box=d["box"],
                location=d["where"],
                location_basis="Position of the detected cell within the image",
                size=f"{d['box'][2] - d['box'][0]:.0f} x {d['box'][3] - d['box'][1]:.0f} px",
                score=round(d["score"], 3),
                metrics={"area_px": float((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]))},
                description=d.get("note", "Detected cell."),
                info_key=d.get("info_key", info_key),
            )
        )
    ctx.findings.append(
        Finding(
            id=fid,
            label=label,
            category=spec.category,
            status=status,
            score=round(max(d["score"] for d in dets), 4),
            threshold=cfg.get("score_thresholds", {}).get(cls),
            score_semantics="Highest detection score (Faster R-CNN classification output); not a calibrated probability.",
            model_id=cfg["id"],
            series_id=s.id,
            abnormality_ids=ids,
            localization_ids=[d["id"] for d in dets],
            location=spec.location,
            location_basis="Detected on the image",
            description=spec.confirm,
            urgency=urgency,
            urgency_basis=URGENCY_BASIS.get(urgency or "", ""),
            validation=validation_text(stem, cls),
            info_key=info_key,
            primary=True,
        )
    )
    return fid
