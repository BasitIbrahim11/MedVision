"""Per-modality analysis handlers. Each handler only reports what its model produced."""

from __future__ import annotations

import numpy as np

from app.ai import ct_nodule, mammo_density, mri_brats, mri_tumor_2d, pathology, registry
from app.ai.manager import run_with_oom_fallback
from app.pipeline.context import Context
from app.pipeline.cxr_handler import handle_cxr
from app.pipeline.mr_single import handle_mr_single
from app.schemas.analysis import Abnormality, Finding, Localization, Measurement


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


HANDLERS = {"CXR": handle_cxr, "CT": handle_ct, "MR": handle_mr, "MG": handle_mg, "PATH": handle_path}
