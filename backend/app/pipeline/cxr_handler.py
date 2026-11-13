"""Chest radiograph analysis.

Outputs, in order of clinical weight:
1. Primary (validated) diagnosis: TB-pattern abnormality from the MedVision CXR lesion model, with every
   lesion region it segments as an individually highlightable abnormality (location from the anatomy
   segmentation, size from pixel spacing when known).
2. Anatomy (ChestX-Det PSPNet) and the cardiothoracic ratio; an enlarged ratio is a finding whose evidence is
   the segmented cardiac silhouette.
3. Secondary label scores from the TorchXRayVision classifier, with display thresholds recalibrated on normal
   adult radiographs. They have no localisation of their own: they only point at lesion regions when the
   lesion model independently segmented a matching lesion type. Grad-CAM maps stay available as labelled
   explanations in Image Analysis and are never presented as abnormality locations.
"""

from __future__ import annotations

import json

import numpy as np
from skimage.morphology import convex_hull_image

from app.ai import cxr, cxr_lesion, cxr_triage, registry
from app.core.config import get_settings
from app.pipeline.context import Context, SeriesData
from app.schemas.analysis import (
    Abnormality,
    Assessment,
    Finding,
    Localization,
    Measurement,
    ModelRun,
    Structure,
)

LABEL_NAMES = {
    "Pleural_Thickening": "Pleural thickening",
    "Enlarged Cardiomediastinum": "Enlarged cardiomediastinal silhouette",
    "Lung Opacity": "Lung opacity",
    "Lung Lesion": "Lung lesion",
}
# xrv label -> lesion groups of the lesion model that represent the same radiographic abnormality
LABEL_TO_GROUPS = {
    "Effusion": ["Pleural effusion"],
    "Pleural_Thickening": ["Pleural thickening"],
    "Nodule": ["Nodule(s)", "Calcification"],
    "Mass": ["Nodule(s)"],
    "Lung Lesion": ["Nodule(s)", "Cavity", "Consolidation / infiltrate"],
    "Consolidation": ["Consolidation / infiltrate"],
    "Pneumonia": ["Consolidation / infiltrate"],
    "Infiltration": ["Consolidation / infiltrate"],
    "Lung Opacity": ["Consolidation / infiltrate", "Nodule(s)", "Fibrotic / linear opacity"],
    "Fibrosis": ["Fibrotic / linear opacity"],
}
NO_LOCALISATION = (
    "No localisation: this is an image-level classifier score. MedVision does not present attention maps "
    "(Grad-CAM) as abnormality locations; the explanatory map is available in Image Analysis, labelled as such."
)


def _xrv_thresholds() -> tuple[dict[str, float], str]:
    path = get_settings().model_dir / "medvision" / "xrv_label_thresholds.json"
    if path.exists():
        d = json.loads(path.read_text())
        return d["thresholds"], d["rule"]
    return {}, "model operating point (0.5)"


def _validation_summary(model_id: str) -> str:
    ev = registry.evaluation(model_id)
    if not ev or "classification" not in ev:
        return "Not independently evaluated."
    c = ev["classification"]

    def fmt(m: dict) -> str:
        return (
            f"accuracy {m['accuracy']:.0%}, sensitivity {m['sensitivity']:.0%}, specificity "
            f"{m['specificity']:.0%}, AUROC {m['auroc']:.2f} (n={m['n']})"
        )

    return (
        f"Shenzhen held-out test: {fmt(c['shenzhen_test'])}. "
        f"Montgomery external test: {fmt(c['montgomery_external'])}."
    )


# ----------------------------------------------------------------------------- location helpers


def _side_and_zone(region: np.ndarray, right_lung: np.ndarray, left_lung: np.ndarray) -> tuple[str, str]:
    """Patient side and radiographic zone of a region, from the segmented lungs (full image frame)."""
    n = region.sum()
    in_r, in_l = (region & right_lung).sum() / n, (region & left_lung).sum() / n
    ys, xs = np.nonzero(region)
    cy, cx = ys.mean(), xs.mean()
    if in_r >= 0.3 and in_l >= 0.3:
        side, lung = "both lungs", right_lung | left_lung
    elif max(in_r, in_l) >= 0.2:
        side, lung = ("right lung", right_lung) if in_r >= in_l else ("left lung", left_lung)
    else:
        lungs = right_lung | left_lung
        if lungs.any():
            mid = np.nonzero(lungs)[1].mean()
        else:
            mid = region.shape[1] / 2
        # standard display: patient right on the image left
        side = (
            "right hemithorax (outside the segmented lung)"
            if cx < mid
            else "left hemithorax (outside the segmented lung)"
        )
        lung = right_lung if cx < mid else left_lung
        if not lung.any():
            lung = right_lung | left_lung
    if not lung.any():
        return side, ""
    ly = np.nonzero(lung)[0]
    top, bottom = ly.min(), ly.max()
    rel = (cy - top) / max(bottom - top, 1)
    zone = "upper zone" if rel < 1 / 3 else "middle zone" if rel < 2 / 3 else "lower zone"
    if rel < 0:
        zone = "apex"
    elif rel > 1:
        zone = "base (below the segmented lung)"
    return side, zone


def appearance(
    region: np.ndarray, img8: np.ndarray, reference: np.ndarray, ps: list[float] | None
) -> tuple[str, dict]:
    """Visual characteristics measured from the image: density relative to the surrounding lung (pixel
    intensities, brighter = more opaque on a standard display), shape and dimensions of the region."""
    metrics: dict[str, float] = {}
    ref = reference & ~region
    if ref.sum() < 200:
        ref = ~region
    delta = (float(img8[region].mean()) - float(img8[ref].mean())) / 255 * 100
    metrics["density_delta_pct"] = round(delta, 1)
    density = (
        "denser (more opaque) than the surrounding lung"
        if delta > 5
        else "more lucent than the surrounding lung"
        if delta < -5
        else "similar in density to the surrounding lung (subtle, ill-defined)"
    )
    ys, xs = np.nonzero(region)
    cov = np.cov(np.stack([xs, ys]).astype(np.float64)) if len(xs) > 2 else np.eye(2)
    ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
    elong = float(np.sqrt(ev[0] / max(ev[1], 1e-6)))
    hull = convex_hull_image(region[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])
    solidity = float(region.sum() / max(hull.sum(), 1))
    metrics.update(elongation=round(elong, 2), solidity=round(solidity, 2))
    shape = (
        "linear / band-like" if elong > 2.5 else "irregular outline" if solidity < 0.7 else "rounded / oval"
    )
    text = f"{density}; {shape}"
    if ps:  # principal-axis extents (4 SD) as approximate dimensions
        major, minor = 4 * np.sqrt(ev[0]) * ps[1] / 10, 4 * np.sqrt(ev[1]) * ps[0] / 10
        metrics.update(major_cm=round(float(major), 1), minor_cm=round(float(minor), 1))
        text += f"; approx. {major:.1f} x {minor:.1f} cm"
    return text, metrics


def _area_text(region_px: int, ps: list[float] | None, lung_px: int) -> str:
    parts = []
    if ps:
        parts.append(f"{region_px * ps[0] * ps[1] / 100:.1f} cm²")
    if lung_px:
        parts.append(f"≈{100 * region_px / lung_px:.0f}% of the segmented lung area")
    return ", ".join(parts)


# ----------------------------------------------------------------------------- handler


def handle_cxr(ctx: Context) -> None:
    for s in ctx.series:
        if s.ndim != 2:
            ctx.warnings.append(f"Series '{s.label}' is not a 2D radiograph; skipped.")
            continue
        _series(ctx, s)
    for mid in (cxr_lesion.MODEL_ID, cxr.CLS_ID, cxr.SEG_ID):
        if mid != cxr_lesion.MODEL_ID or cxr_lesion.available():
            ctx.add_limitations(mid)


def _series(ctx: Context, s: SeriesData) -> None:
    inp = cxr.prepare(s.image, s.display)
    view = str(s.meta.get("ViewPosition", "")).upper()
    ps = s.meta.get("PixelSpacing") or s.meta.get("ImagerPixelSpacing")

    # ---------------- anatomy (context for every location statement)
    ctx.progress("chest anatomy segmentation")
    prob, targets, seg_stats = cxr.segment(inp)
    ctx.record_model(cxr.SEG_ID, seg_stats, [s.id])
    present = prob > 0.5
    label_s = np.zeros(prob.shape[1:], np.uint8)
    for name in cxr.PAINT_ORDER:
        label_s[present[targets.index(name)]] = targets.index(name) + 1
    label_full = cxr._uncrop(label_s, inp)
    anat_key = ctx.store_array(f"{s.id}-anatomy", mask=label_full)
    anat_id = ctx.next_id("L")
    ctx.localizations.append(
        Localization(
            id=anat_id,
            series_id=s.id,
            kind="mask",
            source="segmentation",
            label="Thoracic anatomy",
            model_id=cxr.SEG_ID,
            storage_key=anat_key,
            labels={str(i + 1): t for i, t in enumerate(targets)},
            colors={str(i + 1): cxr.ANATOMY_COLORS.get(t, "#94a3b8") for i, t in enumerate(targets)},
            description="Model-generated segmentation of normal thoracic structures (not abnormalities).",
        )
    )
    right_lung = cxr._uncrop(present[targets.index("Right Lung")].astype(np.uint8), inp) > 0
    left_lung = cxr._uncrop(present[targets.index("Left Lung")].astype(np.uint8), inp) > 0
    lung_px = {"right lung": int(right_lung.sum()), "left lung": int(left_lung.sum())}
    _positioning(ctx, right_lung, left_lung, view)
    lat = cxr.laterality_check(prob, targets)
    if lat:
        ctx.warnings.append(lat)
    for side in ("Right Lung", "Left Lung"):
        area_px = float(present[targets.index(side)].sum()) * (inp.crop[2] / prob.shape[1]) ** 2
        if ps:
            ctx.measurements.append(
                Measurement(
                    name=f"{side} projected area",
                    value=round(area_px * ps[0] * ps[1] / 100, 1),
                    unit="cm²",
                    method="PSPNet lung mask area x DICOM pixel spacing",
                    model_id=cxr.SEG_ID,
                )
            )

    _structures(ctx, s, anat_id, label_full, targets, lung_px, ps)

    # ---------------- lesion model (regions are recorded only after the triage decided what they support)
    lesion = None
    if cxr_lesion.available():
        ctx.progress("lesion segmentation")
        cfg = cxr_lesion.load_config()
        out, lb, maps, stats = cxr_lesion.run(s.image, s.display)
        ctx.record_model(cxr_lesion.MODEL_ID, stats, [s.id])
        lesion = {"cfg": cfg, "out": out, "lb": lb, "maps": maps, "regions": cxr_lesion.lesions(maps, cfg)}

    # ---------------- cardiothoracic ratio
    ctr = cxr.cardiothoracic_ratio(prob, targets)
    if ctr:
        ctx.measurements.append(
            Measurement(
                name="Cardiothoracic ratio",
                value=round(ctr["ctr"], 3),
                unit="ratio",
                method="max heart width / max width spanned by both lung masks (PSPNet)",
                model_id=cxr.SEG_ID,
            )
        )

    # ---------------- whole-image label scores (inputs to the triage; never shown as diagnoses by themselves)
    ctx.progress("chest radiograph assessment")
    scores, cls_stats = cxr.classify(inp)
    ctx.record_model(cxr.CLS_ID, cls_stats, [s.id])

    triage = None
    if lesion and cxr_triage.available():
        regions = lesion["regions"]
        feats = cxr_triage.feature_vector(
            logit=lesion["out"]["logit"],
            peak=float(lesion["maps"][0].max()),
            n_regions=len(regions),
            region_px=float(sum(r.area_px for r in regions)),
            xrv_scores=scores,
            temperature=lesion["cfg"]["temperature"],
        )
        triage = cxr_triage.assess(feats)
        ctx.models.append(
            ModelRun(
                model_id=cxr_triage.MODEL_ID,
                name=registry.card(cxr_triage.MODEL_ID)["name"],
                version=registry.card(cxr_triage.MODEL_ID)["version"],
                task=registry.card(cxr_triage.MODEL_ID)["task"],
                device="cpu",
                runtime_ms=0.0,
                series_ids=[s.id],
            )
        )
        _primary(ctx, s, lesion, scores, triage, right_lung, left_lung, lung_px, ps)
    elif lesion:
        ctx.warnings.append("Chest radiograph triage model not installed; no overall assessment was made.")

    if ctr and ctr["ctr"] > 0.5 and view == "PA" and (triage is None or triage["category"] != "normal"):
        _cardiac(ctx, s, anat_id, label_full, targets, ctr)

    _secondary(ctx, s, inp, scores)
    if view == "AP":
        ctx.warnings.append("AP projection: heart size and mediastinal width are magnified.")
    elif view in ("LATERAL", "LL", "RL"):
        ctx.warnings.append("Lateral projection: the models were trained on frontal films.")


# ----------------------------------------------------------------------------- positioning


def _positioning(ctx: Context, right_lung: np.ndarray, left_lung: np.ndarray, view: str) -> None:
    """Coverage and symmetry of the outlined lung fields (image-quality positioning, not a finding)."""
    if view in ("LATERAL", "LL", "RL"):
        ctx.positioning.append(("limited", "Lateral projection: frontal-film assessment does not apply."))
        return
    h, w = right_lung.shape
    if min(right_lung.sum(), left_lung.sum()) < 0.01 * h * w:
        ctx.positioning.append(
            ("limited", "The lung fields could not be outlined clearly; positioning cannot be confirmed.")
        )
        return
    lungs = right_lung | left_lung
    m = max(2, int(0.005 * max(h, w)))
    cut = [
        side
        for side, edge in (
            ("top", lungs[:m]),
            ("bottom", lungs[-m:]),
            ("left", lungs[:, :m]),
            ("right", lungs[:, -m:]),
        )
        if edge.any()
    ]
    if cut:
        ctx.positioning.append(
            (
                "limited",
                f"Part of the lung fields reaches the {' and '.join(cut)} edge of the image and may be cut off.",
            )
        )
    ratio = max(right_lung.sum(), left_lung.sum()) / max(min(right_lung.sum(), left_lung.sum()), 1)
    if ratio > 1.8:
        ctx.positioning.append(
            (
                "acceptable",
                "The two lung fields differ markedly in projected size, which can reflect rotation or positioning "
                "(or disease).",
            )
        )
    if not cut and ratio <= 1.8:
        ctx.positioning.append(("good", "Both lung fields are fully included and similar in projected size."))


# ----------------------------------------------------------------------------- anatomy

STRUCTURE_INFO = {
    "Right Lung": "Right lung field (aerated lung projected on the radiograph).",
    "Left Lung": "Left lung field (aerated lung projected on the radiograph).",
    "Heart": "Cardiac silhouette: the outline of the heart projected over the mediastinum.",
    "Aorta": "Aortic knuckle / descending aorta outline.",
    "Mediastinum": "Central compartment between the lungs (heart, great vessels, trachea).",
    "Weasand": "Trachea (air-filled central airway).",
    "Right Hilus Pulmonis": "Right hilum: pulmonary vessels and main bronchus entering the right lung.",
    "Left Hilus Pulmonis": "Left hilum: pulmonary vessels and main bronchus entering the left lung.",
    "Right Clavicle": "Right clavicle (collar bone).",
    "Left Clavicle": "Left clavicle (collar bone).",
    "Right Scapula": "Right scapula (shoulder blade) projected over the chest wall.",
    "Left Scapula": "Left scapula (shoulder blade) projected over the chest wall.",
    "Facies Diaphragmatica": "Diaphragm surface (domes of the diaphragm).",
    "Spine": "Thoracic spine projected through the mediastinum.",
}
STRUCTURE_NAMES = {
    "Weasand": "Trachea",
    "Right Hilus Pulmonis": "Right hilum",
    "Left Hilus Pulmonis": "Left hilum",
    "Facies Diaphragmatica": "Diaphragm",
    "Spine": "Thoracic spine",
}


def _structures(ctx, s, anat_id, label_full, targets, lung_px, ps) -> None:
    for i, name in enumerate(targets):
        value = i + 1
        m = label_full == value
        if m.sum() < 50:
            continue
        ys, xs = np.nonzero(m)
        detail = STRUCTURE_INFO.get(name, "")
        if name in ("Right Lung", "Left Lung"):
            px = lung_px["right lung" if name.startswith("Right") else "left lung"]
            if ps:
                detail += f" Projected area {px * ps[0] * ps[1] / 100:.0f} cm²."
        ctx.structures.append(
            Structure(
                id=ctx.next_id("S"),
                name=STRUCTURE_NAMES.get(name, name),
                series_id=s.id,
                localization_id=anat_id,
                mask_value=value,
                box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                description=detail,
            )
        )


# ----------------------------------------------------------------------------- primary findings

TB_INFO = "cxr:tb_pattern"
CONS_INFO = "cxr:Consolidation / infiltrate"


def _primary(ctx, s, lesion, scores, triage, right_lung, left_lung, lung_px, ps) -> None:
    """Overall assessment and the findings it supports.

    normal        -> no abnormality reported (single-model outputs are not shown as findings);
    indeterminate -> one indeterminate finding; segmented regions shown as areas of possible abnormality;
    abnormal      -> airspace consolidation and/or TB-pattern labels when their validated rules hold, otherwise a
                     non-specific abnormal finding; segmented lesion regions are its localised evidence.
    """
    cfg, out = lesion["cfg"], lesion["out"]
    tc = cxr_triage.load_config()
    cat = triage["category"]
    head = out["probability"] >= cfg["decision_threshold"]
    consolidation = cat == "abnormal" and scores["Consolidation"] >= tc["pneumonia_consolidation_cut"]
    tb = cat == "abnormal" and head and not consolidation
    ctx.assessment = Assessment(
        category=cat,
        probability=triage["probability"],
        model_id=cxr_triage.MODEL_ID,
        summary={
            "normal": "No radiographic abnormality identified.",
            "indeterminate": "Indeterminate: borderline features without a definite abnormality.",
            "abnormal": "Abnormal chest radiograph.",
        }[cat],
        basis=_triage_validation(),
    )
    validation = _triage_validation()

    if cat == "normal":
        for label, info in (
            ("Airspace consolidation", CONS_INFO),
            ("Tuberculosis-pattern abnormality", TB_INFO),
        ):
            ctx.findings.append(
                Finding(
                    id=ctx.next_id("F"),
                    label=label,
                    category="pathology",
                    status="not_detected",
                    model_id=cxr_triage.MODEL_ID,
                    series_id=s.id,
                    description="The chest radiograph assessment found no abnormality.",
                    validation=validation,
                    info_key=info,
                    primary=True,
                )
            )
        return

    if cat == "indeterminate":
        fid = ctx.next_id("F")
        abns = _regions(ctx, s, lesion, fid, right_lung, left_lung, lung_px, ps, possible=True)
        ctx.findings.append(
            Finding(
                id=fid,
                label="Indeterminate chest radiograph",
                category="pathology",
                status="indeterminate",
                score=triage["probability"],
                calibrated=False,
                model_id=cxr_triage.MODEL_ID,
                series_id=s.id,
                abnormality_ids=[a.id for a in abns],
                localization_ids=[abns[0].localization_id] if abns else [],
                location="; ".join(sorted({a.location for a in abns})),
                localization_note="" if abns else "No specific region could be outlined.",
                description="Borderline features: the image is neither clearly normal nor clearly abnormal. "
                + (
                    "Areas of possible abnormality are outlined."
                    if abns
                    else "No focal abnormality was outlined."
                ),
                urgency="routine",
                urgency_basis="Correlate with symptoms and examination; consider comparison with prior films.",
                validation=validation,
                info_key="cxr:indeterminate",
                primary=True,
            )
        )
        return

    labels = []
    if consolidation:
        labels.append(("Airspace consolidation", CONS_INFO))
    if tb:
        labels.append(("Tuberculosis-pattern abnormality", TB_INFO))
    if not labels:
        labels.append(
            (
                "Abnormal chest radiograph" if not lesion["regions"] else "Focal lung abnormality",
                "cxr:abnormal",
            )
        )
    for k, (label, info) in enumerate(labels):
        fid = ctx.next_id("F")
        abns = _regions(ctx, s, lesion, fid, right_lung, left_lung, lung_px, ps) if k == 0 else []
        if k > 0:  # regions belong to the first finding; later findings reference the same evidence
            abns = [a for a in ctx.abnormalities if a.finding_id == ctx.findings[-1].id]
        if label == "Focal lung abnormality" and not abns:  # every region failed the plausibility check
            label = "Abnormal chest radiograph"
        desc = {
            "Airspace consolidation": "Increased opacity of the lung airspaces, most often due to infection "
            "(bacterial or viral pneumonia); oedema, haemorrhage and other causes can look similar.",
            "Tuberculosis-pattern abnormality": "The pattern of abnormality resembles pulmonary tuberculosis "
            "(e.g. upper-zone opacities, nodules, cavitation or fibrotic change).",
            "Focal lung abnormality": "A localised abnormal area in the lung without a specific pattern.",
            "Abnormal chest radiograph": "The radiograph is abnormal overall, but no specific finding could be "
            "outlined.",
        }[label]
        if label == "Airspace consolidation" and head:
            desc += " Some features also overlap with tuberculosis, which should be considered where clinically relevant."
        ctx.findings.append(
            Finding(
                id=fid,
                label=label,
                category="pathology",
                status="suspected",
                score=triage["probability"],
                model_id=cxr_triage.MODEL_ID,
                series_id=s.id,
                abnormality_ids=[a.id for a in abns],
                localization_ids=sorted({a.localization_id for a in abns}),
                location="; ".join(sorted({a.location for a in abns})),
                location_basis="Lesion segmentation + lung segmentation" if abns else "",
                localization_note=""
                if abns
                else "This finding comes from the whole-image assessment; no single region could be outlined.",
                description=desc,
                urgency="follow_up",
                urgency_basis="Clinical assessment is needed"
                + (
                    "; microbiological testing (e.g. rapid molecular test) if tuberculosis is suspected."
                    if label == "Tuberculosis-pattern abnormality" or head
                    else "."
                ),
                validation=validation,
                info_key=info,
                primary=True,
            )
        )
    shown = {lab for lab, _ in labels}
    for label, info in (("Airspace consolidation", CONS_INFO), ("Tuberculosis-pattern abnormality", TB_INFO)):
        if label not in shown:
            ctx.findings.append(
                Finding(
                    id=ctx.next_id("F"),
                    label=label,
                    category="pathology",
                    status="not_detected",
                    model_id=cxr_triage.MODEL_ID,
                    series_id=s.id,
                    description="Not identified by the chest radiograph assessment.",
                    validation=validation,
                    info_key=info,
                    primary=True,
                )
            )


def _triage_validation() -> str:
    ev = registry.evaluation(cxr_triage.MODEL_ID)
    if not ev:
        return "Not independently evaluated."
    t = ev["triage"]

    def fmt(k: str) -> str:
        w = t[k]["triage_three_way"]
        return f"{w['accuracy_of_determinate']:.0%} correct when decided, {w['indeterminate_rate']:.0%} indeterminate"

    return (
        f"Normal vs abnormal on held-out data - Shenzhen: {fmt('shenzhen_test')}; Montgomery (external): "
        f"{fmt('montgomery')}; paediatric pneumonia (external): {fmt('pneumonia_test')}."
    )


def _regions(
    ctx, s, lesion, fid, right_lung, left_lung, lung_px, ps, possible: bool = False
) -> list[Abnormality]:
    regions, lb, cfg = lesion["regions"], lesion["lb"], lesion["cfg"]
    if not regions:
        return []
    img8 = cxr_lesion.to_uint8(s.image, s.display)
    label_full = np.zeros(lb.shape, np.uint8)
    full_masks = []
    lungs = right_lung | left_lung
    k = 0
    for r in regions:
        m = cxr_lesion.unletterbox(r.mask.astype(np.float32), lb) >= 0.5
        if not m.any():
            continue
        # anatomical plausibility: a parenchymal lesion must lie within the outlined lungs (pleural lesions sit at
        # their edge); regions mostly outside them (neck, shoulders, labels) are not shown as abnormalities
        if r.group not in PLEURAL_GROUPS and lungs.any() and (m & lungs).sum() < MIN_IN_LUNG * m.sum():
            continue
        k += 1
        label_full[m & (label_full == 0)] = k
        full_masks.append((k, r, m))
    if not full_masks:
        return []
    key = ctx.store_array(f"{s.id}-lesions", mask=label_full)
    lid = ctx.next_id("L")
    name = lambda r: "Area of possible abnormality" if possible else REGION_NAMES.get(r.group, r.group)  # noqa: E731
    ctx.localizations.append(
        Localization(
            id=lid,
            series_id=s.id,
            kind="mask",
            source="segmentation",
            label="Lesion regions",
            model_id=cxr_lesion.MODEL_ID,
            storage_key=key,
            labels={str(k): f"{k}: {name(r)}" for k, r, _ in full_masks},
            colors={str(k): cxr_lesion.COLORS.get(r.group, "#f97316") for k, r, _ in full_masks},
            description="Lesion regions segmented by the MedVision CXR lesion model (pixel threshold "
            f"{cfg['pixel_threshold']}, validated on held-out data).",
        )
    )
    abns = []
    for k, r, m in full_masks:
        side, zone = _side_and_zone(m, right_lung, left_lung)
        look, look_metrics = appearance(m, img8, right_lung | left_lung, ps)
        ys, xs = np.nonzero(m)
        area_lung = lung_px.get(side, lung_px["right lung"] + lung_px["left lung"])
        abns.append(
            Abnormality(
                id=ctx.next_id("A"),
                finding_id=fid,
                label=name(r),
                series_id=s.id,
                model_id=cxr_lesion.MODEL_ID,
                source="segmentation",
                localization_id=lid,
                mask_value=k,
                box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                location=f"{side}, {zone}" if zone else side,
                location_basis="Region centroid relative to the PSPNet lung segmentation (zones = thirds of the "
                "segmented lung height, an approximation of radiographic zones).",
                size=_area_text(int(m.sum()), ps, area_lung),
                metrics={
                    "area_px": float(m.sum()),
                    **({"area_cm2": round(float(m.sum()) * ps[0] * ps[1] / 100, 2)} if ps else {}),
                    **({"lung_fraction": round(float(m.sum()) / area_lung, 4)} if area_lung else {}),
                    **look_metrics,
                },
                characteristics=look,
                score=round(r.peak, 3),
                description=f"Segmented {r.group.lower()} region; peak lesion probability {r.peak:.2f}, mean "
                f"{r.mean:.2f}. Lesion type is the group with the highest mean probability in the region.",
                info_key=f"cxr:{r.group}",
            )
        )
    ctx.abnormalities.extend(abns)
    return abns


PLEURAL_GROUPS = {"Pleural effusion", "Pleural thickening"}
MIN_IN_LUNG = 0.2  # share of a non-pleural region that must overlap the outlined lungs to be shown

REGION_NAMES = {
    "Consolidation / infiltrate": "Consolidation / infiltrate",
    "Nodule(s)": "Nodular opacity",
    "Calcification": "Calcified opacity",
    "Cavity": "Cavitary lesion",
    "Pleural effusion": "Pleural effusion",
    "Pleural thickening": "Pleural thickening",
    "Fibrotic / linear opacity": "Fibrotic / linear opacity",
}


def _cardiac(ctx, s, anat_id, label_full, targets, ctr) -> None:
    fid, aid = ctx.next_id("F"), ctx.next_id("A")
    heart_val = targets.index("Heart") + 1
    ys, xs = np.nonzero(label_full == heart_val)
    ctx.abnormalities.append(
        Abnormality(
            id=aid,
            finding_id=fid,
            label="Cardiac silhouette",
            series_id=s.id,
            model_id=cxr.SEG_ID,
            source="segmentation",
            localization_id=anat_id,
            mask_value=heart_val,
            box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            if len(xs)
            else None,
            location="cardiac silhouette (mediastinum)",
            location_basis="PSPNet heart segmentation",
            size=f"cardiothoracic ratio {ctr['ctr']:.2f}",
            description="Heart outline from the anatomy segmentation used to measure the cardiothoracic ratio.",
            info_key="cxr:heart_silhouette",
        )
    )
    ctx.findings.append(
        Finding(
            id=fid,
            label="Increased cardiothoracic ratio",
            category="anatomy",
            status="suspected",
            score=round(ctr["ctr"], 3),
            threshold=0.5,
            score_semantics="Measured ratio; > 0.50 on a PA film is the conventional cardiomegaly cut-off.",
            model_id=cxr.SEG_ID,
            series_id=s.id,
            localization_ids=[anat_id],
            abnormality_ids=[aid],
            location="cardiac silhouette",
            location_basis="Heart and lung segmentation masks",
            description=f"Cardiothoracic ratio {ctr['ctr']:.2f} on a PA film (conventional upper limit 0.50).",
            urgency="follow_up",
            urgency_basis="Measurement-derived; correlate clinically and with echocardiography.",
            validation="Lung masks validated (Dice 0.87, Montgomery); heart segmentation and the ratio are not "
            "independently validated.",
            info_key="cxr:heart_silhouette",
        )
    )


def _secondary(ctx, s, inp, scores) -> None:
    """Per-label scores of the multi-label classifier, kept for the technical view only. They are inputs to the
    triage and are never presented as findings (their thresholds flagged most normal external films)."""
    thresholds, rule = _xrv_thresholds()
    for label, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        thr = thresholds.get(label, cxr.SUSPECT_ABOVE)
        name = LABEL_NAMES.get(label, label.replace("_", " "))
        ctx.findings.append(
            Finding(
                id=ctx.next_id("F"),
                label=name,
                category="pathology",
                status="suspected" if score >= thr else "not_detected",
                score=round(score, 4),
                threshold=round(thr, 4),
                calibrated=False,
                score_semantics=f"TorchXRayVision label score (not a probability). Display threshold: {rule}.",
                model_id=cxr.CLS_ID,
                series_id=s.id,
                description=f"Classifier score {score:.2f} for '{name}' (threshold {thr:.2f}).",
                localization_note=NO_LOCALISATION,
                primary=False,
                exploratory=True,
            )
        )
