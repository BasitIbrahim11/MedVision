"""Brain MRI without the four BraTS sequences: a single image (JPEG/PNG/DICOM slice) or one volume.

2D images are analysed directly by the single-image brain model. A single 3D series is analysed slice by
slice along its axial axis; a tumour is reported only when it is found on at least three contiguous slices
(slice-wise use on volumes is not separately validated, and the result says so).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label

from app.ai import mri_tumor_2d as mt
from app.ai import registry
from app.ai.manager import get_manager, track_inference
from app.pipeline.context import Context, SeriesData
from app.schemas.analysis import Abnormality, Assessment, Finding, Localization, Structure

MIN_CONTIGUOUS = 3
INFO = {
    "Meningioma": "mr:meningioma",
    "Glioma": "mr:glioma",
    "Pituitary tumour": "mr:pituitary",
}


def head_mask(img: np.ndarray) -> np.ndarray:
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    if a.max() <= a.min():
        return np.zeros(a.shape, bool)
    m = a > threshold_otsu(a)
    lab = cc_label(m)
    if lab.max() == 0:
        return m
    largest = np.argmax(np.bincount(lab.ravel())[1:]) + 1
    return ndimage.binary_fill_holes(lab == largest)


def _validation() -> str:
    ev = registry.evaluation(mt.MODEL_ID)
    if not ev:
        return "Not independently evaluated."
    m = ev["metrics"]
    return (
        f"Patient-held-out test: tumour presence sensitivity {m['presence_sensitivity']:.0%}, specificity "
        f"{m['presence_specificity']:.0%}; tumour outline Dice {m['dice_pooled']:.2f}; tumour type accuracy "
        f"{m['type_accuracy']:.0%} (contrast-enhanced T1 slices)."
    )


def _position(region: np.ndarray, head: np.ndarray) -> str:
    ys, xs = np.nonzero(region)
    hy, hx = np.nonzero(head) if head.any() else np.nonzero(np.ones_like(region))
    rx = (xs.mean() - hx.min()) / max(hx.max() - hx.min(), 1)
    ry = (ys.mean() - hy.min()) / max(hy.max() - hy.min(), 1)
    horiz = "image-left" if rx < 0.4 else "image-right" if rx > 0.6 else "midline"
    vert = "upper" if ry < 0.35 else "lower" if ry > 0.65 else "central"
    return (
        f"{vert} {horiz} part of the brain on this slice" if horiz != "midline" else f"{vert} midline region"
    )


def _appearance(region: np.ndarray, img: np.ndarray, head: np.ndarray) -> tuple[str, dict]:
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    ring = ndimage.binary_dilation(region, iterations=8) & ~region & head
    if ring.sum() < 20:
        ring = head & ~region
    inside, around = a[region], a[ring]
    spread = float(np.percentile(a[head], 99) - np.percentile(a[head], 1)) or 1.0
    delta = (float(inside.mean()) - float(around.mean())) / spread * 100
    hetero = float(inside.std()) / spread * 100
    signal = (
        "brighter than the surrounding brain"
        if delta > 8
        else "darker than the surrounding brain"
        if delta < -8
        else "similar in signal to the surrounding brain"
    )
    texture = "heterogeneous internal signal" if hetero > 15 else "fairly uniform internal signal"
    filled = ndimage.binary_fill_holes(region)
    ys, xs = np.nonzero(region)
    box_area = (np.ptp(ys) + 1) * (np.ptp(xs) + 1)
    shape = "well-circumscribed, rounded" if region.sum() / max(box_area, 1) > 0.6 else "irregular outline"
    metrics = {
        "signal_delta_pct": round(delta, 1),
        "heterogeneity_pct": round(hetero, 1),
        "head_fraction": round(float(filled.sum()) / max(int(head.sum()), 1), 4),
    }
    return f"{signal}; {texture}; {shape}", metrics


def _size_text(
    region: np.ndarray, head: np.ndarray, spacing: list[float], has_spacing: bool
) -> tuple[str, dict]:
    frac = float(region.sum()) / max(int(head.sum()), 1)
    metrics = {"area_px": float(region.sum())}
    if has_spacing:
        cm2 = float(region.sum()) * spacing[0] * spacing[1] / 100
        ys, xs = np.nonzero(region)
        d = max(np.ptp(ys) * spacing[0], np.ptp(xs) * spacing[1]) / 10
        metrics.update(area_cm2=round(cm2, 2), max_extent_cm=round(d, 1))
        return (
            f"{cm2:.1f} cm² on this slice (max extent ≈{d:.1f} cm); ≈{100 * frac:.0f}% of the head cross-section",
            metrics,
        )
    return f"≈{100 * frac:.0f}% of the head cross-section on this slice (no pixel spacing recorded)", metrics


def _record(ctx: Context, stats: dict, sids: list[str]) -> None:
    ctx.record_model(mt.MODEL_ID, stats, sids)


def _single_2d(ctx: Context, s: SeriesData, head: np.ndarray) -> dict:
    ctx.progress("brain tumour assessment (single image)")
    out, tmap, stats = mt.run(s.image)
    _record(ctx, stats, [s.id])
    dec = mt.decide(out, tmap)
    mask = dec["mask"] & ndimage.binary_dilation(head, iterations=3) if head.any() else dec["mask"]
    lab = cc_label(mask)
    if lab.max() > 1:  # keep the largest connected tumour region (single-slice outline)
        mask = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return {"decision": dec, "mask": mask, "out": out, "series": s, "slices": None}


def _volume(ctx: Context, s: SeriesData) -> dict:
    ctx.progress("brain tumour assessment (slice by slice)")
    vol = s.image
    k_idx = [k for k in range(vol.shape[2]) if np.ptp(vol[:, :, k]) > 0]
    net, device, warns = get_manager().get(mt.MODEL_ID, mt._load, 200)
    present = np.zeros(vol.shape[2], bool)
    probs_best, mask3 = None, np.zeros(vol.shape, bool)
    with track_inference(device) as stats:
        for start in range(0, len(k_idx), 32):
            ks = k_idx[start : start + 32]
            x8 = np.stack([mt.normalise(np.rot90(vol[:, :, k])) for k in ks])
            probs, maps = mt.predict_batch(net, x8, device)
            for k, p, m in zip(ks, probs, maps, strict=True):
                full = np.rot90(_unresize(m, w=vol.shape[0], h=vol.shape[1]), -1)
                out = {
                    "probs": dict(zip(mt.CLASSES, map(float, p), strict=True)),
                    "tumour_probability": float(1 - p[0]),
                }
                dec = mt.decide(out, full)
                if dec["state"] == "present":
                    present[k] = True
                    mask3[:, :, k] = dec["mask"]
                    if probs_best is None or out["tumour_probability"] > probs_best["tumour_probability"]:
                        probs_best = out
    stats.update(device=device, warnings=warns)
    _record(ctx, stats, [s.id])
    runs, best_run = ndimage.label(present), []
    for r in range(1, runs[1] + 1):
        ks = list(np.where(runs[0] == r)[0])
        if len(ks) > len(best_run):
            best_run = ks
    ok = len(best_run) >= MIN_CONTIGUOUS
    keep = np.zeros(vol.shape[2], bool)
    keep[best_run] = ok
    mask3 &= keep[None, None, :]
    if probs_best is None:
        probs_best = {"probs": {c: 0.0 for c in mt.CLASSES}, "tumour_probability": 0.0}
    types = {c: v for c, v in probs_best["probs"].items() if c != "No tumour"}
    best = max(types, key=types.get)
    share = types[best] / (sum(types.values()) or 1)
    state = "present" if ok else ("indeterminate" if present.any() else "absent")
    dec = {
        "state": state,
        "type": best,
        "type_share": round(share, 3),
        "type_confident": share >= mt.load_config()["type_confident_share"],
    }
    return {
        "decision": dec,
        "mask": mask3,
        "out": probs_best,
        "series": s,
        "slices": [int(k) for k in best_run] if ok else None,
    }


def _unresize(m: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    side = max(h, w)
    big = cv2.resize(m.astype(np.float32), (side, side), interpolation=cv2.INTER_LINEAR)
    top, left = (side - h) // 2, (side - w) // 2
    return big[top : top + h, left : left + w]


def handle_mr_single(ctx: Context) -> None:
    candidates = [s for s in ctx.series if s.ndim == 2] or [s for s in ctx.series if s.ndim == 3]
    if not candidates:
        ctx.unsupported_reason = "No image data in this study."
        return
    s = candidates[0]
    if len(ctx.series) > 1:
        ctx.warnings.append(
            f"The study has {len(ctx.series)} series but not the four co-registered sequences needed for "
            f"volumetric tumour segmentation; '{s.label}' was analysed as a single image."
        )
    ctx.add_limitations(mt.MODEL_ID)
    is3d = s.ndim == 3
    head = head_mask(s.image) if not is3d else np.zeros(s.image.shape[:2], bool)
    res = _volume(ctx, s) if is3d else _single_2d(ctx, s, head)
    dec, mask = res["decision"], res["mask"]
    validation = _validation() + (
        " Applied slice by slice to a volume (not separately validated on volumes)." if is3d else ""
    )

    if not is3d and head.any():
        h, w = head.shape
        m = max(2, int(0.005 * max(h, w)))
        cut = [
            side
            for side, edge in (
                ("top", head[:m]),
                ("bottom", head[-m:]),
                ("left", head[:, :m]),
                ("right", head[:, -m:]),
            )
            if edge.mean() > 0.2
        ]
        ctx.positioning.append(
            (
                "acceptable",
                f"The head extends to the {' and '.join(cut)} edge of the image; part may be outside the field of view.",
            )
            if cut
            else ("good", "The whole head cross-section is within the field of view.")
        )
    if not is3d and head.any():
        hkey = ctx.store_array(f"{s.id}-head", mask=head.astype(np.uint8))
        hid = ctx.next_id("L")
        ctx.localizations.append(
            Localization(
                id=hid,
                series_id=s.id,
                kind="mask",
                source="segmentation",
                label="Head outline",
                model_id=mt.MODEL_ID,
                storage_key=hkey,
                labels={"1": "Head"},
                colors={"1": "#38bdf8"},
                description="Head cross-section outlined by intensity thresholding (largest connected region).",
            )
        )
        ys, xs = np.nonzero(head)
        ctx.structures.append(
            Structure(
                id=ctx.next_id("S"),
                name="Head (brain and skull cross-section)",
                series_id=s.id,
                localization_id=hid,
                mask_value=1,
                box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                description="Outer contour of the head on this slice, outlined by intensity thresholding.",
            )
        )

    tumour_name = (
        f"Brain tumour (features most consistent with {dec['type'].lower()})"
        if dec["type_confident"]
        else "Brain tumour"
    )
    if dec["state"] == "absent" or not mask.any():
        state = "absent" if dec["state"] == "absent" else "indeterminate"
    else:
        state = dec["state"]
    fid = ctx.next_id("F")
    abn_ids: list[str] = []
    lid = None
    if mask.any() and state != "absent":
        key = ctx.store_array(f"{s.id}-tumour", mask=mask.astype(np.uint8))
        lid = ctx.next_id("L")
        ctx.localizations.append(
            Localization(
                id=lid,
                series_id=s.id,
                kind="mask",
                source="segmentation",
                label="Tumour region",
                model_id=mt.MODEL_ID,
                storage_key=key,
                labels={"1": "Tumour region"},
                colors={"1": "#f97316"},
                slices=res["slices"],
                description="Tumour outline from the single-image brain MRI model (validated pixel threshold).",
            )
        )
        aid = ctx.next_id("A")
        abn_ids.append(aid)
        if is3d:
            ii, jj, kk = np.nonzero(mask)
            vox_ml = float(np.prod(s.spacing)) / 1000
            box = [
                float(ii.min()),
                float(jj.min()),
                float(kk.min()),
                float(ii.max() + 1),
                float(jj.max() + 1),
                float(kk.max() + 1),
            ]
            size, metrics = (
                f"≈{mask.sum() * vox_ml:.1f} mL across {len(res['slices'] or [])} slices",
                {"volume_ml": round(float(mask.sum() * vox_ml), 2)},
            )
            look, location = "", "see highlighted slices"
        else:
            ys, xs = np.nonzero(mask)
            box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            has_ps = bool(s.meta.get("PixelSpacing"))
            size, metrics = _size_text(mask, head, s.spacing, has_ps)
            look, look_m = _appearance(mask, s.image, head)
            metrics.update(look_m)
            location = _position(mask, head)
        ctx.abnormalities.append(
            Abnormality(
                id=aid,
                finding_id=fid,
                label="Tumour region" if state == "present" else "Area of possible tumour",
                series_id=s.id,
                model_id=mt.MODEL_ID,
                source="segmentation",
                localization_id=lid,
                mask_value=1,
                box=box,
                slices=res["slices"],
                location=location,
                location_basis="Region centroid relative to the head outline on this image (image orientation; the "
                "plane of section is not recorded in the file)."
                if not is3d
                else "Slice-wise segmentation.",
                size=size,
                metrics=metrics,
                characteristics=look,
                score=round(res["out"]["tumour_probability"], 3),
                description="Tumour outline from the single-image brain MRI model.",
                info_key=INFO.get(dec["type"], "mr:brain_tumour")
                if dec["type_confident"]
                else "mr:brain_tumour",
            )
        )
    status = {"present": "suspected", "indeterminate": "indeterminate", "absent": "not_detected"}[state]
    type_note = (
        f" The appearance is most consistent with {dec['type'].lower()} ({dec['type_share']:.0%} of the tumour-type "
        "probability)."
        if dec["type_confident"] and state == "present"
        else " The tumour type cannot be determined reliably from this image."
        if state == "present"
        else ""
    )
    ctx.findings.append(
        Finding(
            id=fid,
            label=tumour_name if state != "absent" else "Brain tumour",
            category="pathology",
            status=status,
            score=round(res["out"]["tumour_probability"], 4),
            model_id=mt.MODEL_ID,
            series_id=s.id,
            localization_ids=[lid] if lid else [],
            abnormality_ids=abn_ids,
            location=ctx.abnormalities[-1].location if abn_ids else "",
            localization_note="" if abn_ids else "No tumour region was outlined.",
            description={
                "present": "A tumour-like region is outlined on this image." + type_note,
                "indeterminate": "A possible abnormality is present but could not be confirmed as a tumour.",
                "absent": "No brain tumour identified on this image.",
            }[state],
            urgency="urgent" if state == "present" else ("follow_up" if state == "indeterminate" else None),
            urgency_basis="A suspected intracranial mass warrants prompt specialist (neurology / neurosurgery) "
            "evaluation with complete multi-sequence MRI."
            if state == "present"
            else "Correlate clinically; complete multi-sequence MRI is recommended."
            if state == "indeterminate"
            else "",
            validation=validation,
            info_key=INFO.get(dec["type"], "mr:brain_tumour")
            if dec["type_confident"] and state == "present"
            else "mr:brain_tumour",
            primary=True,
        )
    )
    ctx.assessment = Assessment(
        category={"present": "abnormal", "indeterminate": "indeterminate", "absent": "normal"}[state],
        summary={
            "present": "Brain tumour suspected.",
            "indeterminate": "Indeterminate: a possible abnormality could not be confirmed.",
            "absent": "No brain tumour identified on this image.",
        }[state],
        basis=validation,
        probability=round(res["out"]["tumour_probability"], 4),
        model_id=mt.MODEL_ID,
    )
