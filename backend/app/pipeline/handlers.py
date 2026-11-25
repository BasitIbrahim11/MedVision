"""Per-modality analysis handlers. Each handler only reports what its model produced."""

from __future__ import annotations

import numpy as np

from app.ai import ct_nodule, mammo_density, mri_brats, mri_tumor_2d, pathology, registry
from app.ai.manager import run_with_oom_fallback
from app.pipeline.context import Context
from app.pipeline.cxr_handler import handle_cxr
from app.pipeline.mr_single import handle_mr_single
from app.schemas.analysis import Abnormality, Assessment, Finding, Localization, Measurement


def _eval_metrics(model_id: str) -> dict:
    ev = registry.evaluation(model_id)
    return (ev or {}).get("metrics", {}) if isinstance((ev or {}).get("metrics"), dict) else {}


# --------------------------------------------------------------------------- chest CT


def nodule_attenuation(vol: np.ndarray, box: list[float]) -> tuple[str, float]:
    """Mean attenuation (HU) in the central half of the detection box, in the usual descriptive ranges. A box
    also contains surrounding lung, so small or sub-solid nodules read lower than their true attenuation."""
    lo = [int(np.floor(box[i] + 0.25 * (box[i + 3] - box[i]))) for i in range(3)]
    hi = [int(np.ceil(box[i + 3] - 0.25 * (box[i + 3] - box[i]))) for i in range(3)]
    lo = [max(0, v) for v in lo]
    hi = [min(vol.shape[i], max(hi[i], lo[i] + 1)) for i in range(3)]
    core = vol[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    hu = round(float(core.mean()), 0) if core.size else float("nan")
    kind = (
        "soft-tissue attenuation (solid-appearing)"
        if hu > -300
        else "intermediate attenuation (possible part-solid or ground-glass component)"
        if hu > -700
        else "low attenuation (ground-glass-like or partial-volume)"
    )
    return f"{kind}; mean {hu:.0f} HU in the nodule core", hu


def handle_ct(ctx: Context) -> None:
    vols = [s for s in ctx.series if s.ndim == 3]
    if not vols:
        ctx.unsupported_reason = "CT analysis requires a 3D volume (DICOM series or NIfTI)."
        return
    s = vols[0]
    if len(vols) > 1:
        ctx.warnings.append(f"Study has {len(vols)} CT series; only '{s.label}' was analysed.")
    lung_ml = ct_nodule.lung_volume_ml(s.image, s.spacing)
    ctx.measurements.append(
        Measurement(
            name="Aerated lung volume (HU -950 to -500)",
            value=round(lung_ml, 0),
            unit="mL",
            method="Voxel count in HU range x voxel volume (gate, not a lung segmentation)",
            model_id=ct_nodule.MODEL_ID,
        )
    )
    if lung_ml < 300:  # not overridable by "force": detection without aerated lung is meaningless
        ctx.unsupported_reason = (
            f"Only {lung_ml:.0f} mL of aerated-lung density found; this does not appear "
            "to be a chest CT covering the lungs. Nodule detection was not run."
        )
        return
    ctx.positioning.append(
        ("good", f"Aerated lung is included in the scanned volume (about {lung_ml:.0f} mL).")
    )
    ctx.progress("3D lung-nodule detection")
    (dets, stats), retry_warn = run_with_oom_fallback(lambda fc: ct_nodule.detect(s.image, s.affine, fc))
    ctx.record_model(ct_nodule.MODEL_ID, stats, [s.id], retry_warn)
    ctx.add_limitations(ct_nodule.MODEL_ID)
    m = _eval_metrics(ct_nodule.MODEL_ID)
    ct_validation = (
        f"LUNA16 subset0 ({m['scans']} scans, {m['nodules']} nodules): CPM {m['cpm']:.3f} (mean sensitivity at "
        "1/8-8 false positives per scan)."
        if m
        else "Not independently evaluated."
    )
    shown = dets[:10]
    if len(dets) > 10:
        ctx.warnings.append(
            f"{len(dets)} candidates above {ct_nodule.CANDIDATE_SCORE}; the 10 highest are shown."
        )
    for d in shown:
        status = "suspected" if d["score"] >= ct_nodule.DETECT_SCORE else "indeterminate"
        lid = ctx.next_id("L")
        k0, k1 = int(np.ceil(d["box"][2])), int(np.floor(d["box"][5]))
        ctx.localizations.append(
            Localization(
                id=lid,
                series_id=s.id,
                kind="bbox3d",
                source="detection",
                label="Nodule",
                model_id=ct_nodule.MODEL_ID,
                score=round(d["score"], 4),
                box=d["box"],
                slices=list(range(max(k0, 0), min(k1, s.image.shape[2] - 1) + 1)),
                description="3D RetinaNet detection box.",
            )
        )
        ext = d["extent_mm"]
        diam = (ext[0] + ext[1]) / 2
        loc, basis = ct_nodule.describe_location(d["center_ras_mm"], s.image, s.affine)
        look, hu = nodule_attenuation(s.image, d["box"])
        fid = ctx.next_id("F")
        aid = ctx.next_id("A")
        ctx.abnormalities.append(
            Abnormality(
                id=aid,
                finding_id=fid,
                label="Pulmonary nodule",
                series_id=s.id,
                model_id=ct_nodule.MODEL_ID,
                source="detection",
                localization_id=lid,
                box=d["box"],
                slices=ctx.localizations[-1].slices,
                location=loc,
                location_basis=basis,
                size=f"≈{diam:.1f} mm in-plane ({ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm box)",
                metrics={"diameter_mm": round(diam, 2), "mean_hu_core": hu},
                characteristics=look,
                score=round(d["score"], 4),
                description="3D RetinaNet detection box; size approximated from the box extents.",
                info_key="ct:nodule",
            )
        )
        ctx.findings.append(
            Finding(
                id=fid,
                abnormality_ids=[aid],
                info_key="ct:nodule",
                primary=True,
                validation=ct_validation,
                label="Pulmonary nodule candidate",
                category="pathology",
                status=status,
                score=round(d["score"], 4),
                threshold=ct_nodule.DETECT_SCORE,
                score_semantics="RetinaNet detection score (focal-loss classification output); not calibrated.",
                model_id=ct_nodule.MODEL_ID,
                series_id=s.id,
                localization_ids=[lid],
                location=loc,
                location_basis=basis,
                description=(
                    f"Detection box {ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} mm "
                    f"(approx. in-plane diameter {diam:.1f} mm from box extents)."
                ),
                urgency="follow_up",
                urgency_basis="Pulmonary nodules generally require size- and risk-based follow-up "
                "(e.g. Fleischner Society 2017); size here is a box approximation.",
            )
        )
        ctx.measurements.append(
            Measurement(
                name="Approx. nodule diameter (box)",
                value=round(diam, 1),
                unit="mm",
                method="mean of in-plane detection-box extents",
                finding_id=fid,
                model_id=ct_nodule.MODEL_ID,
            )
        )
    if not shown:
        ctx.findings.append(
            Finding(
                id=ctx.next_id("F"),
                label="Pulmonary nodule",
                category="pathology",
                status="not_detected",
                model_id=ct_nodule.MODEL_ID,
                series_id=s.id,
                threshold=ct_nodule.CANDIDATE_SCORE,
                score_semantics="No detection above the candidate threshold.",
                description="No nodule candidate above the display threshold. Absence of a detection does not "
                "exclude a nodule.",
                info_key="ct:nodule",
                primary=True,
                validation=ct_validation,
            )
        )


# --------------------------------------------------------------------------- brain MRI


def handle_mr(ctx: Context) -> None:
    """Route by the data actually present: four co-registered sequences (T1c, T1, T2, FLAIR) -> 3D BraTS
    segmentation; anything else (a single image, slices, or one volume) -> the single-image brain model."""
    by_id = {s.id: s for s in ctx.series if s.ndim == 3}
    mapping, missing = mri_brats.match_sequences({sid: s.label for sid, s in by_id.items()})
    if by_id and not missing:
        _handle_brats(ctx, by_id, mapping)
        return
    if not mri_tumor_2d.available():
        ctx.unsupported_reason = "The single-image brain MRI model is not installed."
        return
    handle_mr_single(ctx)


def _handle_brats(ctx: Context, by_id: dict, mapping: dict) -> None:
    ordered = [by_id[mapping[c]] for c in mri_brats.CHANNELS]
    problems = mri_brats.preflight([s.image for s in ordered], [s.spacing for s in ordered])
    blocking = [p for p in problems if "resampled" not in p]
    if blocking and not ctx.force:
        ctx.unsupported_reason = " ".join(blocking)
        return
    ctx.warnings.extend(problems)
    flair = ordered[3]
    ctx.progress("brain tumour segmentation")
    (labels, stats), retry_warn = run_with_oom_fallback(
        lambda fc: mri_brats.segment([s.image for s in ordered], flair.spacing, fc)
    )
    ctx.record_model(mri_brats.MODEL_ID, stats, [s.id for s in ordered], retry_warn)
    ctx.add_limitations(mri_brats.MODEL_ID)
    vols = mri_brats.volumes_ml(labels, flair.spacing)
    for name, value in vols.items():
        ctx.measurements.append(
            Measurement(
                name=name.replace("_ml", "").replace("_", " ").capitalize() + " volume",
                value=round(value, 2),
                unit="mL",
                method="voxel count of SegResNet mask x voxel volume",
                model_id=mri_brats.MODEL_ID,
            )
        )
    key = ctx.store_array("brats-labels", mask=labels)
    slices = [int(k) for k in np.where(labels.any(axis=(0, 1)))[0]]
    lid = ctx.next_id("L")
    ctx.localizations.append(
        Localization(
            id=lid,
            series_id=flair.id,
            kind="mask",
            source="segmentation",
            label="Tumour sub-regions",
            model_id=mri_brats.MODEL_ID,
            storage_key=key,
            labels=mri_brats.LABELS,
            colors=mri_brats.COLORS,
            slices=slices,
            description="SegResNet segmentation (shared voxel grid of all four sequences).",
        )
    )
    wt = vols["whole_tumour_ml"]
    side, basis = mri_brats.hemisphere(labels, flair.image > 0, flair.affine)
    m = _eval_metrics(mri_brats.MODEL_ID)
    mr_validation = (
        f"MSD Task01 (40 cases, overlaps training data): Dice whole tumour {m['dice_WT_mean']:.2f}, tumour core "
        f"{m['dice_TC_mean']:.2f}, enhancing {m['dice_ET_mean']:.2f}. Not an independent test."
        if m
        else "Not independently evaluated."
    )
    vox_ml = float(np.prod(flair.spacing)) / 1000.0
    if wt >= mri_brats.MIN_WT_ML:
        fid = ctx.next_id("F")
        sub_ids = []
        info = {
            "1": "mr:Necrotic / non-enhancing core",
            "2": "mr:Peritumoural oedema",
            "3": "mr:Enhancing tumour",
        }
        for value, name in mri_brats.LABELS.items():
            region = labels == int(value)
            if region.sum() * vox_ml < 0.05:
                continue
            ii, jj, kk = np.nonzero(region)
            aid = ctx.next_id("A")
            sub_ids.append(aid)
            ctx.abnormalities.append(
                Abnormality(
                    id=aid,
                    finding_id=fid,
                    label=name,
                    series_id=flair.id,
                    model_id=mri_brats.MODEL_ID,
                    source="segmentation",
                    localization_id=lid,
                    mask_value=int(value),
                    box=[
                        float(ii.min()),
                        float(jj.min()),
                        float(kk.min()),
                        float(ii.max() + 1),
                        float(jj.max() + 1),
                        float(kk.max() + 1),
                    ],
                    slices=sorted({int(k) for k in np.unique(kk)}),
                    location=side,
                    location_basis=basis,
                    size=f"{region.sum() * vox_ml:.1f} mL",
                    metrics={"volume_ml": round(float(region.sum() * vox_ml), 3)},
                    description=f"SegResNet sub-region '{name}' ({region.sum() * vox_ml:.1f} mL).",
                    info_key=info[value],
                )
            )
        ctx.findings.append(
            Finding(
                id=fid,
                abnormality_ids=sub_ids,
                info_key="mr:Enhancing tumour",
                primary=True,
                validation=mr_validation,
                label="Intracranial mass with glioma-type components",
                category="pathology",
                status="suspected",
                score=None,
                model_id=mri_brats.MODEL_ID,
                series_id=flair.id,
                localization_ids=[lid],
                location=side,
                location_basis=basis,
                score_semantics="Segmentation volume; the model outputs voxel masks, not a diagnosis probability.",
                description=(
                    f"Whole tumour {wt:.1f} mL (enhancing {vols['enhancing_tumour_ml']:.1f} mL, "
                    f"necrotic/non-enhancing core {vols['necrotic_core_ml']:.1f} mL, oedema "
                    f"{vols['oedema_ml']:.1f} mL) across {len(slices)} axial slices."
                ),
                urgency="urgent",
                urgency_basis="A suspected intracranial mass warrants prompt specialist (neuro-oncology / "
                "neurosurgery) evaluation.",
            )
        )
    else:
        ctx.findings.append(
            Finding(
                id=ctx.next_id("F"),
                label="Intracranial tumour",
                category="pathology",
                status="not_detected",
                model_id=mri_brats.MODEL_ID,
                series_id=flair.id,
                localization_ids=[lid] if wt > 0 else [],
                score_semantics=f"Segmented whole-tumour volume below {mri_brats.MIN_WT_ML} mL.",
                primary=True,
                validation=mr_validation,
                description=f"Segmented whole-tumour volume {wt:.2f} mL (below reporting threshold).",
            )
        )


# --------------------------------------------------------------------------- mammography


def handle_mg(ctx: Context) -> None:
    for s in ctx.series:
        if s.ndim != 2:
            continue
        ctx.progress("breast density classification")
        scores, stats = mammo_density.classify(s.image)
        ctx.record_model(mammo_density.MODEL_ID, stats, [s.id])
        top = max(scores, key=scores.get)
        ranked = ", ".join(f"{k} {v:.2f}" for k, v in sorted(scores.items(), key=lambda kv: -kv[1]))
        ctx.findings.append(
            Finding(
                id=ctx.next_id("F"),
                label=f"Breast density category {top} ({mammo_density.CATEGORIES[top]})",
                category="density",
                status="present",
                score=round(scores[top], 4),
                score_semantics="Highest of four sigmoid category scores; not calibrated.",
                localization_note="Breast density describes the whole breast; it has no lesion location. The "
                "density model does not detect masses or calcifications.",
                info_key="mg:density",
                primary=True,
                validation="Sanity check only: 12/16 correct on the bundle's sample images (possibly training "
                "images); no independent test set.",
                model_id=mammo_density.MODEL_ID,
                series_id=s.id,
                description=f"Category scores: {ranked}. Density is not a cancer finding.",
            )
        )
    ctx.add_limitations(mammo_density.MODEL_ID)
    densities = [f.label for f in ctx.findings if f.category == "density"]
    density = f"{densities[0]}. " if densities else ""
    from app.ai import specialist as sp

    if not sp.available(MG_LESION):  # density describes the breast; it is not an abnormality
        if densities:
            ctx.assessment = Assessment(
                category="not_assessed",
                summary=f"{density}Masses, calcifications and cancer are not assessed by the available model.",
                model_id=mammo_density.MODEL_ID,
            )
        return
    cfg = sp.load_config(MG_LESION)
    reported = [c for c in cfg["classes"] if c not in cfg.get("not_reported", {})]
    found = []
    for s in ctx.series:
        if s.ndim == 2:
            found += _mg_lesions(ctx, s)
    if found:
        names = sorted({f.label.split(" (")[0].lower() for f in found})
        ctx.assessment = Assessment(
            category="abnormal",
            summary=f"{density}Outlined: {', '.join(names)}. Benign or malignant nature is not decided from the image.",
            model_id=cfg["id"],
        )
    else:
        small = [s for s in ctx.series if s.ndim == 2 and max(s.image.shape[:2]) < MG_MIN_LONG_SIDE]
        why = (
            f" This image is only {small[0].image.shape[1]} x {small[0].image.shape[0]} pixels: the lesion model reads "
            "full-field mammograms (it was trained on images of several thousand pixels), so a reduced image or a "
            "cropped region cannot exclude a mass. Upload the original full-resolution mammogram."
            if small
            else " The lesion model was evaluated on mammograms that contain lesions only; its behaviour on normal "
            "mammograms has not been measured."
        )
        if small:
            ctx.limitations.append(why.strip())
        ctx.assessment = Assessment(
            category="indeterminate",
            summary=f"{density}No {' or '.join(MG_NAMES[c][0].lower() for c in reported)} was outlined.{why}",
            model_id=cfg["id"],
        )


MG_LESION = "mammography_lesion_segment_v1"
MG_MIN_LONG_SIDE = 1000  # px: below this an upload is a thumbnail or crop, not a full-field mammogram
MG_NAMES = {
    "mass": ("Breast mass", "mg:mass"),
    "calcification": ("Calcification cluster", "mg:calcification"),
}


def _mg_validation(cfg: dict, cls: str) -> str:
    """Accuracy at the deployed region cut-off (scripts/select_mammography_regions.py), else the training evaluation."""
    v = cfg.get("region_validation", {}).get(cls)
    if not v:
        from app.pipeline.specialist import validation_text

        return validation_text(MG_LESION, cls)
    return (
        f"CBIS-DDSM official test: {v['lesion_found_rate']:.0%} of {v['n_with_lesion']} mammograms with a {cls} had it "
        f"outlined; a false {cls} region on {v['false_region_rate_on_lesion_free']:.0%} of {v['n_lesion_free']} "
        "mammograms without one (which contain other lesions). Normal screening mammograms were not tested."
    )


def _mg_lesions(ctx: Context, s) -> list[Finding]:
    """Masses and calcification clusters outlined by the CBIS-DDSM-trained model, located within the imaged breast."""
    from scipy import ndimage

    from app.ai import specialist as sp
    from app.pipeline import anatomy

    cfg = sp.load_config(MG_LESION)
    ctx.progress("mammography lesion outline")
    maps, stats = sp.segment(MG_LESION, s.image)
    ctx.record_model(cfg["id"], stats, [s.id])
    ctx.add_limitations(cfg["id"])
    breast = anatomy._foreground(s.image, 3.0)
    h, w = s.image.shape[:2]
    chest_left = (
        breast is not None and breast[:, : max(2, w // 20)].sum() > breast[:, -max(2, w // 20) :].sum()
    )
    ps = s.meta.get("ImagerPixelSpacing") or s.meta.get("PixelSpacing")
    view = str(s.meta.get("ViewPosition", "")).upper()
    side = str(s.meta.get("ImageLaterality") or s.meta.get("Laterality") or "").upper()
    findings = []
    # classes that failed the reporting rule (scripts/select_mammography_regions.py) are stated, never outlined
    for cls, why in cfg.get("not_reported", {}).items():
        ctx.limitations.append(f"{MG_NAMES[cls][0]}s are not assessed: their accuracy was below MedVision's reporting standard ({why}).")  # fmt: skip
    for ci, cls in enumerate(cfg["classes"]):
        if cls in cfg.get("not_reported", {}):
            continue
        mask = maps[ci] >= sp.pixel_threshold(cfg, cls)
        lab, n = ndimage.label(mask)
        sizes = np.bincount(lab.ravel())[1:]
        # a region is kept only if its most confident pixel reaches the validation-selected cut-off
        peaks = ndimage.maximum(maps[ci], lab, range(1, n + 1)) if n else []
        min_score = cfg.get("region_min_score", {}).get(cls, 0.0)
        keep = [
            i + 1
            for i in np.argsort(sizes)[::-1]
            if sizes[i] >= cfg.get("min_region_fraction", 0.0005) * mask.size and peaks[i] >= min_score
        ][:5]
        if not keep:  # nothing outlined, or only regions below the size / confidence cut-offs
            ctx.findings.append(
                Finding(
                    id=ctx.next_id("F"), label=MG_NAMES[cls][0], category="pathology", status="not_detected",
                    model_id=cfg["id"], series_id=s.id, description="Not outlined on this image.",
                    validation=_mg_validation(cfg, cls), info_key=MG_NAMES[cls][1], primary=True,
                )
            )  # fmt: skip
            continue
        label_map = np.zeros(mask.shape, np.uint8)
        for k, i in enumerate(keep, 1):
            label_map[lab == i] = k
        name, info = MG_NAMES[cls]
        lid = ctx.next_id("L")
        ctx.localizations.append(
            Localization(
                id=lid, series_id=s.id, kind="mask", source="segmentation", label=f"{name} outline", model_id=cfg["id"],
                storage_key=ctx.store_array(f"{s.id}-mg-{cls}", mask=label_map),
                labels={str(k): f"{k}: {name}" for k in range(1, len(keep) + 1)},
                colors={str(k): "#f97316" for k in range(1, len(keep) + 1)},
                description="Outlined by the MedVision mammography lesion model (CBIS-DDSM).",
            )
        )  # fmt: skip
        fid, abns = ctx.next_id("F"), []
        for k in range(1, len(keep) + 1):
            m = label_map == k
            ys, xs = np.nonzero(m)
            cy, cx = ys.mean(), xs.mean()
            if breast is not None and breast.any():
                bys, bxs = np.nonzero(breast)
                vert = (cy - bys.min()) / max(bys.max() - bys.min(), 1)
                depth = (cx - bxs.min()) / max(bxs.max() - bxs.min(), 1)
                depth = depth if chest_left else 1 - depth  # 0 = chest wall, 1 = nipple side
                where = (
                    f"{'upper' if vert < 1 / 3 else 'lower' if vert > 2 / 3 else 'central'} part of the imaged breast, "
                    f"{'posterior (near the chest wall)' if depth < 1 / 3 else 'anterior (near the nipple)' if depth > 2 / 3 else 'middle'} depth"
                )
            else:
                where = "within the image (the breast outline was not available)"
            if view or side:
                where += f" ({' '.join(v for v in (side, view) if v)} view)"
            area = float(m.sum())
            size = (
                f"{area * ps[0] * ps[1] / 100:.1f} cm²"
                if ps
                else f"{100 * area / mask.size:.2f}% of the image"
            )
            aid = ctx.next_id("A")
            abns.append(aid)
            ctx.abnormalities.append(
                Abnormality(
                    id=aid, finding_id=fid, label=name, series_id=s.id, model_id=cfg["id"], source="segmentation",
                    localization_id=lid, mask_value=k, box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    location=where, location_basis="Region centroid within the breast outlined by thresholding (image "
                    "orientation; not a clock-face position)", size=size, score=round(float(maps[ci][m].mean()), 3),
                    metrics={"area_px": area, **({"area_cm2": round(area * ps[0] * ps[1] / 100, 2)} if ps else {})},
                    description=f"Outlined {name.lower()} (mean pixel probability {float(maps[ci][m].mean()):.2f}).",
                    info_key=info,
                )
            )  # fmt: skip
        f = Finding(
            id=fid, label=name if len(keep) == 1 else f"{name} ({len(keep)} regions)", category="pathology",
            status="suspected", score=round(float(maps[ci].max()), 3), threshold=sp.pixel_threshold(cfg, cls),
            score_semantics="Highest pixel probability of the segmentation model; not a calibrated probability.",
            model_id=cfg["id"], series_id=s.id, abnormality_ids=abns, localization_ids=[lid],
            location="; ".join(sorted({a.location for a in ctx.abnormalities if a.id in abns})), location_basis="Outlined on the image",
            description="Outlined by the mammography lesion model. Whether it is benign or malignant cannot be decided "
            "from the image alone: BI-RADS assessment of the full examination and, if indicated, biopsy decide.",
            urgency="follow_up", urgency_basis="Radiologist review of the mammogram and further work-up are needed.",
            validation=_mg_validation(cfg, cls), info_key=info, primary=True,
        )  # fmt: skip
        ctx.findings.append(f)
        findings.append(f)
    return [f for f in findings if f.status == "suspected"]


# --------------------------------------------------------------------------- PET


def _pet_validation(cfg: dict) -> str:
    v = cfg.get("region_validation")
    if not v:
        return "Not independently evaluated."
    return (
        f"autoPET FDG test patients ({v['scans']} scans, {v['expert_lesions']} expert-outlined lesions, patients not "
        f"used for training): {v['lesion_sensitivity']:.0%} of lesions outlined ({v['lesion_sensitivity_ge_1ml']:.0%} of "
        f"lesions of 1 mL or more), {v['region_precision']:.0%} of drawn regions on an expert lesion, "
        f"{v['false_regions_per_scan']:.1f} false regions per scan, median Dice per scan {v['dice_per_scan_median']:.2f}. "
        "Every test scan contained tumour: behaviour on tumour-free scans is not measured."
    )


def handle_pt(ctx: Context) -> None:
    """Whole-body PET: tracer-avid lesions outlined in 3D by the autoPET-trained model (ai/pet_lesion.py)."""
    from app.ai import pet_lesion as pl
    from app.ai import specialist as sp
    from app.pipeline import anatomy

    vols = [s for s in ctx.series if s.ndim == 3]
    if not vols:
        ctx.unsupported_reason = (
            "PET lesion detection needs the 3D PET volume (DICOM series or NIfTI). A single 2D PET image (for "
            "example a screenshot or a maximum-intensity projection) is viewed and described only."
        )
        return
    if not pl.available():
        ctx.unsupported_reason = (
            "The PET lesion model is not installed; no PET disease findings are reported."
        )
        return
    cfg = sp.load_config(pl.NAME)
    if not cfg.get("deployed"):
        ctx.unsupported_reason = (
            "The PET lesion model did not reach MedVision's reporting standard on its test patients, so no PET "
            f"disease findings are reported ({_pet_validation(cfg)})"
        )
        return
    s = max(vols, key=lambda v: v.image.size)
    ctx.progress("PET lesion segmentation")
    (prob, ref, stats), retry_warn = run_with_oom_fallback(lambda fc: pl.segment(s.image, s.spacing))
    ctx.record_model(cfg["id"], stats, [s.id], retry_warn)
    ctx.add_limitations(cfg["id"])
    found = pl.lesions(prob, s.image, s.spacing, ref, cfg)[:20]
    suv = s.meta.get("SUVbwScale")
    validation = _pet_validation(cfg)
    if not found:
        ctx.findings.append(
            Finding(
                id=ctx.next_id("F"), label="Tracer-avid lesion", category="pathology", status="not_detected",
                model_id=cfg["id"], series_id=s.id, primary=True, validation=validation, info_key="pt:lesion",
                description="No region was outlined by the PET lesion model.",
            )
        )  # fmt: skip
        ctx.assessment = Assessment(
            category="indeterminate",
            summary="No tracer-avid lesion was outlined. The model was tested on scans that all contain tumour, so a "
            "scan without an outlined region is not confirmed as normal.",
            model_id=cfg["id"],
        )
        return
    body = s.image > 0.2 * float(np.percentile(s.image, 95))
    labels = np.zeros(s.image.shape, np.uint8)
    for k, les in enumerate(found, 1):
        labels[les.mask] = k
    lid = ctx.next_id("L")
    ctx.localizations.append(
        Localization(
            id=lid, series_id=s.id, kind="mask", source="segmentation", label="Suspected tracer-avid lesions",
            model_id=cfg["id"], storage_key=ctx.store_array(f"{s.id}-pet-lesions", mask=labels),
            labels={str(k): f"Lesion {k}" for k in range(1, len(found) + 1)},
            colors={str(k): "#f43f5e" for k in range(1, len(found) + 1)},
            slices=sorted({k for les in found for k in les.slices}),
            description="Outlined in 3D by the MedVision PET lesion model (autoPET FDG PET).",
        )
    )  # fmt: skip
    fid, abns = ctx.next_id("F"), []
    for k, les in enumerate(found, 1):
        uptake = (
            f"SUVmax {float(s.image[les.mask].max()) * suv:.1f}"
            if suv
            else f"peak uptake {les.uptake_ratio_max:.1f} x the body's median uptake"
        )
        aid = ctx.next_id("A")
        abns.append(aid)
        ctx.abnormalities.append(
            Abnormality(
                id=aid, finding_id=fid, label=f"Lesion {k}", series_id=s.id, model_id=cfg["id"], source="segmentation",
                localization_id=lid, mask_value=k, box=les.box, slices=les.slices,
                location=anatomy._where(les.mask, body if body.any() else les.mask),
                location_basis="Region centroid within the imaged body extent (RAS axes); not an organ label",
                size=f"{les.volume_ml:.1f} mL, {uptake}", score=round(les.peak, 3),
                metrics={"volume_ml": round(les.volume_ml, 2), "uptake_ratio_max": round(les.uptake_ratio_max, 2),
                         **({"suv_max": round(float(s.image[les.mask].max()) * suv, 2)} if suv else {})},
                description=f"Region of increased tracer uptake, {les.volume_ml:.1f} mL across {len(les.slices)} slices.",
                info_key="pt:lesion",
            )
        )  # fmt: skip
    total = sum(les.volume_ml for les in found)
    ctx.findings.append(
        Finding(
            id=fid, label="Suspected tracer-avid lesion" + ("" if len(found) == 1 else f" ({len(found)} regions)"),
            category="pathology", status="suspected", score=round(max(les.peak for les in found), 3),
            threshold=cfg.get("region_min_score"), model_id=cfg["id"], series_id=s.id, abnormality_ids=abns,
            localization_ids=[lid], primary=True, validation=validation, info_key="pt:lesion",
            score_semantics="Highest voxel probability of the segmentation model; not a calibrated probability.",
            location="; ".join(dict.fromkeys(a.location for a in ctx.abnormalities if a.id in abns)),
            location_basis="Outlined in the PET volume",
            description=f"{len(found)} region(s) of increased tracer uptake resembling the tumour outlines the model "
            f"was trained on (total {total:.1f} mL). Increased uptake is also caused by inflammation, infection and "
            "normal physiology; whether a region is malignant, and the disease stage, are not decided from the image.",
            urgency="follow_up",
            urgency_basis="Review by a nuclear-medicine physician, with the CT and the clinical history, is needed.",
        )
    )  # fmt: skip
    ctx.assessment = Assessment(
        category="abnormal",
        summary=f"{len(found)} suspected tracer-avid lesion(s) outlined. Malignancy and stage are not decided from the image.",
        model_id=cfg["id"],
    )


# --------------------------------------------------------------------------- pathology


def handle_path(ctx: Context) -> None:
    for s in ctx.series:
        if s.ndim != 2 or s.image.ndim != 3:
            ctx.warnings.append(f"Series '{s.label}' is not an RGB image; the H&E model was not run.")
            continue
        ctx.progress("tile-level tumour classification")
        grid, _, stats = pathology.tile_probabilities(s.image.astype(np.uint8))
        ctx.record_model(pathology.MODEL_ID, stats, [s.id])
        h, w = s.image.shape[:2]
        heat = np.nan_to_num(grid, nan=0.0)
        full = np.kron(heat, np.ones((pathology.TILE, pathology.TILE), np.float32))[:h, :w]
        key = ctx.store_array(f"{s.id}-tiles", heat=(full * 255).astype(np.uint8))
        lids = [ctx.next_id("L")]
        ctx.localizations.append(
            Localization(
                id=lids[0],
                series_id=s.id,
                kind="heatmap",
                source="patch_classification",
                label="Metastasis probability per 224 px tile",
                model_id=pathology.MODEL_ID,
                storage_key=key,
                description="Genuine per-tile model output (not an attribution map). Background tiles are blank.",
            )
        )
        valid = grid[~np.isnan(grid)]
        pos = np.argwhere(np.nan_to_num(grid) >= pathology.POSITIVE)
        n_pos, peak = len(pos), float(valid.max()) if valid.size else 0.0
        if n_pos:
            r0, c0 = pos.min(0)
            r1, c1 = pos.max(0) + 1
            lid = ctx.next_id("L")
            t = pathology.TILE
            ctx.localizations.append(
                Localization(
                    id=lid,
                    series_id=s.id,
                    kind="bbox",
                    source="patch_classification",
                    label="Region of tiles >= 0.5",
                    model_id=pathology.MODEL_ID,
                    score=round(peak, 4),
                    box=[float(c0 * t), float(r0 * t), float(min(c1 * t, w)), float(min(r1 * t, h))],
                    description="Bounding box of all tiles with metastasis probability >= 0.5.",
                )
            )
            lids.append(lid)
        status = "suspected" if (peak >= 0.9 or n_pos >= 3) else "indeterminate" if n_pos else "not_detected"
        fid = ctx.next_id("F")
        abn_ids = []
        if n_pos:
            aid = ctx.next_id("A")
            abn_ids.append(aid)
            box = ctx.localizations[-1].box
            ctx.abnormalities.append(
                Abnormality(
                    id=aid,
                    finding_id=fid,
                    label="Tumour-positive tile region",
                    series_id=s.id,
                    model_id=pathology.MODEL_ID,
                    source="patch_classification",
                    localization_id=lids[-1],
                    box=box,
                    location=f"image region x {box[0]:.0f}-{box[2]:.0f} px, y {box[1]:.0f}-{box[3]:.0f} px",
                    location_basis="Bounding box of all 224 px tiles with metastasis probability >= 0.5",
                    size=f"{n_pos} tile(s) of 224 px",
                    score=round(peak, 4),
                    description="Region of tiles the classifier scored as metastatic carcinoma.",
                    info_key="path:metastasis",
                )
            )
        ctx.findings.append(
            Finding(
                id=fid,
                abnormality_ids=abn_ids,
                info_key="path:metastasis",
                primary=True,
                validation="Not independently evaluated (functional checks only).",
                label="Metastatic carcinoma in lymph-node tissue (tile-level)",
                category="tissue",
                status=status,
                score=round(peak, 4),
                threshold=pathology.POSITIVE,
                score_semantics="Maximum tile probability (sigmoid). Display rule: suspected if any tile >= 0.9 or "
                ">= 3 tiles >= 0.5 (MedVision presentation rule, not validated).",
                model_id=pathology.MODEL_ID,
                series_id=s.id,
                localization_ids=lids,
                description=f"{n_pos} of {int(valid.size)} tissue tiles >= {pathology.POSITIVE}; peak {peak:.2f}.",
                urgency="follow_up" if status != "not_detected" else None,
                urgency_basis="Requires pathologist review of the original slide."
                if status != "not_detected"
                else "",
            )
        )
        ctx.warnings.append(
            "Magnification cannot be verified from the upload; the model expects ~40x "
            "(0.24 um/px) H&E lymph-node tissue."
        )
    ctx.add_limitations(pathology.MODEL_ID)


HANDLERS = {
    "CXR": handle_cxr,
    "CT": handle_ct,
    "MR": handle_mr,
    "MG": handle_mg,
    "PT": handle_pt,
    "PATH": handle_path,
}
