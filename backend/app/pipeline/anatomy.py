"""Anatomical / specimen structures for Image Analysis, for every modality that has a reliable way to outline them.

Each structure points at a genuine localisation of THIS image: a validated model output (chest anatomy, blood-film
cell detector, dermoscopy outline - reused from the diagnostic run, never re-run) or an image-processing outline whose
method is stated in its description (e.g. "breast tissue outlined by intensity thresholding"). Nothing here names a
disease. When no reliable method exists for an input, ``ctx.structures_note`` says so instead of drawing a region.
Handlers that already produced structures (chest radiograph, single-image brain MRI) are left unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

from app.pipeline.context import Context, SeriesData
from app.schemas.analysis import Localization, Measurement, Structure

THRESHOLD_NOTE = "Outlined by intensity thresholding (largest connected region); an image-processing outline, not a validated anatomical segmentation."  # fmt: skip
NO_MODEL = {
    "US": "No validated anatomical segmentation is available for ultrasound images, so no structure is outlined.",
    "ENDO": "No validated anatomical segmentation is available for endoscopy frames, so no structure is outlined.",
    "FUNDUS": "No validated segmentation of the optic disc, macula or vessels is available, so no structure is outlined.",
    "XR": "No validated anatomical segmentation is available for radiographs outside the chest.",
    "OTHER": "The image type is not classified, so no structure can be outlined.",
}


def _gray(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image, np.float32)
    return a.mean(-1) if a.ndim == 3 and a.shape[-1] in (3, 4) else a


def _largest(mask: np.ndarray, n: int = 1) -> list[np.ndarray]:
    lab, k = ndimage.label(mask)
    if not k:
        return []
    sizes = ndimage.sum(mask, lab, range(1, k + 1))
    return [lab == (i + 1) for i in np.argsort(sizes)[::-1][:n]]


def _box(m: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _add(
    ctx: Context,
    s: SeriesData,
    parts: list[tuple[str, np.ndarray, str]],
    layer: str,
    model_id: str = "image-processing",
) -> None:
    """Store one label map for the parts and one Structure per part (2D boxes; 3D: slices)."""
    parts = [p for p in parts if p[1].any()]
    if not parts:
        return
    label = np.zeros(parts[0][1].shape, np.uint8)
    for k, (_, m, _) in enumerate(parts, 1):
        label[m & (label == 0)] = k
    lid = ctx.next_id("L")
    colours = ["#38bdf8", "#22d3ee", "#a78bfa", "#f472b6", "#facc15", "#34d399"]
    ctx.localizations.append(
        Localization(
            id=lid,
            series_id=s.id,
            kind="mask",
            source="segmentation",
            label=layer,
            model_id=model_id,
            storage_key=ctx.store_array(f"{s.id}-structures", mask=label),
            labels={str(k): name for k, (name, _, _) in enumerate(parts, 1)},
            colors={str(k): colours[(k - 1) % len(colours)] for k in range(1, len(parts) + 1)},
            slices=sorted({int(z) for z in np.nonzero(label.any(axis=(0, 1)))[0]})
            if label.ndim == 3
            else None,
            description=parts[0][2],
        )
    )
    for k, (name, m, desc) in enumerate(parts, 1):
        ctx.structures.append(
            Structure(
                id=ctx.next_id("S"),
                name=name,
                series_id=s.id,
                localization_id=lid,
                mask_value=k,
                box=_box(m) if m.ndim == 2 else None,
                slices=sorted({int(z) for z in np.nonzero(m.any(axis=(0, 1)))[0]}) if m.ndim == 3 else None,
                description=desc,
            )
        )


# ------------------------------------------------------------------------------------------------ extractors


def _foreground(img: np.ndarray, sigma: float = 2.0) -> np.ndarray | None:
    g = ndimage.gaussian_filter(_gray(img), sigma)
    if float(g.max() - g.min()) < 1e-6:
        return None
    parts = _largest(g > threshold_otsu(g))
    if not parts:
        return None
    m = ndimage.binary_fill_holes(parts[0]) if g.ndim == 2 else parts[0]
    return m if m.mean() > 0.01 else None


def _mammography(ctx: Context, s: SeriesData) -> None:
    m = _foreground(s.image, 3.0)
    if m is None:
        ctx.structures_note = "The breast could not be separated from the background on this image."
        return
    h, w = m.shape
    edge = max(2, w // 20)
    side = "left" if m[:, :edge].sum() > m[:, -edge:].sum() else "right"
    ctx.cache["mg_breast_mask"], ctx.cache["mg_chest_wall"] = m, side
    _add(ctx, s, [("Breast tissue", m, f"Imaged breast separated from the background. Chest wall at the image {side} edge. {THRESHOLD_NOTE}")], "Breast region")  # fmt: skip


def _where(m: np.ndarray, body: np.ndarray) -> str:
    """Position of a region within the imaged body: thirds of its extent (canonical RAS for volumes)."""
    c, lo, hi = np.argwhere(m).mean(0), np.argwhere(body).min(0), np.argwhere(body).max(0)
    f = (c - lo) / np.maximum(hi - lo, 1)
    third = lambda v, names: names[min(int(v * 3), 2)]  # noqa: E731
    if m.ndim == 3:  # axis 0 toward patient right, axis 2 toward head
        side = third(f[0], ["to the patient's left of", "near", "to the patient's right of"])
        return (
            f"{third(f[2], ['lower', 'middle', 'upper'])} third of the imaged body extent, {side} the midline"
        )
    return f"{third(f[0], ['upper', 'middle', 'lower'])} part of the image, {third(f[1], ['left', 'central', 'right'])} side of the image"  # fmt: skip


def _pet(ctx: Context, s: SeriesData) -> None:
    """Tracer-distribution outline, highest-uptake focus and uptake measurements.

    SUV is reported only when the DICOM header carried a complete calibration (imaging.io._suv_meta); otherwise the
    unitless peak-to-background ratio is reported and the reason SUV is absent is stated. Nothing here names a disease:
    the hottest focus is frequently physiological (brain, heart, kidneys, bladder).
    """
    g = _gray(s.image)
    pos = g[g > 0]
    if pos.size < 100:
        ctx.structures_note = "No uptake above background was found, so no structure is outlined."
        return
    sm = ndimage.gaussian_filter(g, 1.5)
    parts = _largest(sm > 0.08 * float(np.percentile(pos, 99.5)))
    if not parts:
        return
    body = ndimage.binary_fill_holes(parts[0]) if g.ndim == 2 else parts[0]
    peak = np.unravel_index(int(np.argmax(np.where(body, sm, -np.inf))), sm.shape)
    lab, _ = ndimage.label(sm >= 0.5 * float(sm[peak]))
    focus = (lab == lab[peak]) & body
    rest = body & ~focus
    head = "brain" in f"{ctx.body_part} {ctx.specimen}".lower()
    where = _where(focus, body)
    _add(ctx, s, [
        ("Head (tracer distribution outline)" if head else "Body (tracer distribution outline)", rest,
         "Region with tracer uptake above 8% of the near-maximum, outlined by thresholding; it follows the tracer "
         "distribution, not organ boundaries. The highest-uptake focus is shown separately."),
        ("Highest-uptake focus", focus,
         f"Voxels connected to the hottest point with at least 50% of its uptake, in the {where}. Intensity only: the "
         "hottest region is often normal (brain, heart, kidneys, bladder) and this is not a finding."),
    ], "Uptake regions")  # fmt: skip

    model = "image-processing"
    background = float(np.median(g[rest])) if rest.any() else 0.0
    scale, reason = s.meta.get("SUVbwScale"), s.meta.get("SUVUnavailableReason")
    if not scale and not reason:
        reason = "the file format carries no PET calibration (dose, weight, timing)" if s.meta.get("Modality") is None else "the DICOM header has no PET calibration"  # fmt: skip
    if background > 0:
        ctx.measurements.append(Measurement(
            name="Peak-to-background uptake ratio", value=round(float(sm[peak]) / background, 2), unit="",
            method="Smoothed peak uptake / median uptake of the rest of the outlined body (unitless)."
            + ("" if scale else f" SUV not shown: {reason}."), model_id=model))  # fmt: skip
    if not scale:
        ctx.cache.setdefault("observation_notes", []).append(
            f"SUV is not reported because {reason}; uptake is given as a unitless peak-to-background ratio."
        )
    if scale:
        ctx.measurements.append(Measurement(
            name="SUVmax (body weight)", value=round(float(g[body].max()) * float(scale), 2), unit="g/mL",
            method="Maximum voxel x SUVbw factor from the DICOM calibration (Bq/mL, decay-corrected dose, weight).",
            model_id=model))  # fmt: skip
    if g.ndim == 3:
        ml = float(focus.sum()) * float(np.prod(s.spacing)) / 1000.0
        ctx.measurements.append(Measurement(
            name="Highest-uptake focus volume (50% of peak)", value=round(ml, 1), unit="mL",
            method="Voxel count of the 50%-of-peak isocontour connected to the hottest voxel x voxel volume.",
            model_id=model))  # fmt: skip


def _ct(ctx: Context, s: SeriesData) -> None:
    if s.ndim != 3:
        ctx.structures_note = "Structures are outlined on CT volumes only."
        return
    vol = s.image
    body_parts = _largest(ndimage.binary_opening(vol > -500, iterations=2))
    if not body_parts:
        return
    body = np.stack([ndimage.binary_fill_holes(body_parts[0][..., k]) for k in range(vol.shape[2])], -1)
    air = (vol < -400) & body
    lab, n = ndimage.label(air)
    voxel_ml = float(np.prod(s.spacing)) / 1000.0
    sizes = np.bincount(lab.ravel())  # one pass over the volume (per-label sums were O(labels x voxels))
    big = [i for i in np.argsort(sizes[1:])[::-1][:2] + 1 if sizes[i] * voxel_ml > 100]
    lungs = [lab == i for i in big]
    note = ""
    if len(lungs) == 1:  # both lungs joined through the airways: split at the body midline (axis 0 = RAS x)
        mid = int(round(np.argwhere(body[::4, ::4, ::4])[:, 0].mean() * 4))
        whole, right, left = lungs[0], np.zeros_like(lungs[0]), np.zeros_like(lungs[0])
        right[mid:], left[:mid] = whole[mid:], whole[:mid]
        lungs, note = (
            [right, left],
            " Both lungs were connected through the airways and are separated at the body midline.",
        )
    parts = [("Body outline", body & ~np.any(lungs, axis=0) if lungs else body, f"Body (tissue denser than -500 HU, holes filled per slice). {THRESHOLD_NOTE}")]  # fmt: skip
    for m in lungs:
        x = float(np.argwhere(m[::4, ::4, ::4])[:, 0].mean() * 4)
        mid = float(np.argwhere(body[::8, ::8, ::8])[:, 0].mean() * 8)
        side = (
            "Right" if x > mid else "Left"
        )  # canonical RAS voxel axis 0 increases toward patient right (as ct_nodule)
        parts.append((f"{side} lung (aerated)", m, f"Air-containing region inside the body below -400 HU.{note} {THRESHOLD_NOTE}"))  # fmt: skip
    _add(ctx, s, parts, "Body and lungs")


def _mr(ctx: Context, s: SeriesData) -> None:
    m = _foreground(s.image, 1.5)
    if m is not None:
        _add(ctx, s, [("Head (outer contour)", m, f"Head cross-section. {THRESHOLD_NOTE}")], "Head outline")


def _histology(ctx: Context, s: SeriesData) -> None:
    if s.image.ndim != 3:
        return
    rgb = s.image[..., :3].astype(np.float32)
    sat = rgb.max(-1) - rgb.min(-1)
    sm = ndimage.gaussian_filter(sat, 2.0)
    if float(sm.max()) < 10:
        ctx.structures_note = "No stained tissue could be separated from the background."
        return
    m = ndimage.binary_opening(sm > threshold_otsu(sm), iterations=2)
    if m.mean() < 0.02:
        return
    _add(ctx, s, [("Stained tissue", m, "Tissue separated from the unstained background by colour saturation (Otsu threshold); an image-processing outline.")], "Tissue region")  # fmt: skip


def _single_cell(ctx: Context, s: SeriesData) -> None:
    g = _gray(s.image)
    parts = _largest(ndimage.gaussian_filter(g, 1.0) > max(10.0, 0.1 * float(g.max())))
    if parts and parts[0].mean() > 0.05:
        _add(ctx, s, [("Red blood cell", ndimage.binary_fill_holes(parts[0]), "The cell separated from the dark background of the cropped image (thresholding).")], "Cell outline")  # fmt: skip


def _blood_film(ctx: Context, s: SeriesData) -> None:
    """Cells found by the blood-film detector during this analysis (validated detection; boxes, no new inference)."""
    names = {
        "Red blood cell": "Red blood cell",
        "White blood cell": "White blood cell",
        "Platelet": "Platelet",
    }
    found = [
        loc
        for loc in ctx.localizations
        if loc.series_id == s.id and loc.source == "detection" and loc.label in names
    ]
    order = {"White blood cell": 0, "Platelet": 1, "Red blood cell": 2}
    found.sort(key=lambda loc: (order[loc.label], -(loc.score or 0)))
    counts: dict[str, int] = {}
    for loc in found[:40]:
        counts[loc.label] = counts.get(loc.label, 0) + 1
        ctx.structures.append(
            Structure(
                id=ctx.next_id("S"),
                name=f"{loc.label} {counts[loc.label]}",
                series_id=s.id,
                localization_id=loc.id,
                box=loc.box,
                description="Detected by the blood-film cell detector (BCCD test mAP@0.5 0.93).",
            )
        )
    if not found:
        _single_cell(ctx, s)


def _dermoscopy(ctx: Context, s: SeriesData) -> None:
    from app.ai import specialist as sp

    stem = "skin_lesion_segment_v1"
    if not sp.available(stem):
        ctx.structures_note = "The dermoscopy outline model is not installed."
        return
    prob = ctx.cache.get(f"seg:{stem}:{s.id}")
    if prob is None:
        prob, stats = sp.segment(stem, s.image)
        ctx.record_model(sp.load_config(stem)["id"], stats, [s.id])
    parts = _largest(prob >= sp.pixel_threshold(sp.load_config(stem)))
    if parts:
        _add(ctx, s, [("Target skin area", parts[0], "Area under examination outlined by the dermoscopy segmentation model (HAM10000 held-out Dice 0.95).")], "Skin area outline", sp.load_config(stem)["id"])  # fmt: skip


def _oct(ctx: Context, s: SeriesData) -> None:
    g = ndimage.gaussian_filter(_gray(s.image), (3.0, 1.0))
    if float(g.max() - g.min()) < 1e-6:
        return
    parts = _largest(g > threshold_otsu(g))
    if not parts:
        ctx.structures_note = "The retinal tissue band could not be separated on this B-scan."
        return
    m = ndimage.binary_closing(parts[0], iterations=3)
    _add(ctx, s, [("Retina (reflective tissue band)", m, f"Reflective retinal tissue in the B-scan. {THRESHOLD_NOTE}")], "Retina outline")  # fmt: skip


EXTRACTORS = {
    "MG": _mammography,
    "PT": _pet,
    "CT": _ct,
    "MR": _mr,
    "PATH": _histology,
    "DERM": _dermoscopy,
    "OCT": _oct,
}


def add_structures(ctx: Context) -> None:
    """Called for every analysis after the diagnostic workflow (supported or not)."""
    if ctx.structures or not ctx.series:
        return
    s = ctx.series[0]
    if ctx.modality == "MICRO":
        from app.pipeline.routing import SINGLE_CELL_MAX_PX

        if (
            s.ndim == 2
            and max(s.image.shape[:2]) <= SINGLE_CELL_MAX_PX
            and not any(loc.source == "detection" for loc in ctx.localizations)
        ):
            _single_cell(ctx, s)
        else:
            _blood_film(ctx, s)
    elif ctx.modality in EXTRACTORS:
        try:
            EXTRACTORS[ctx.modality](ctx, s)
        except (ValueError, MemoryError) as exc:  # e.g. a constant image: nothing to outline
            ctx.structures_note = (
                f"Structures could not be outlined on this image ({exc.__class__.__name__})."
            )
    if not ctx.structures and not ctx.structures_note:
        ctx.structures_note = NO_MODEL.get(
            ctx.modality, "No structure could be outlined reliably on this image."
        )
