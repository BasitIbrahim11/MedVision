"""Image-quality assessment of the selected image itself, in plain language.

Each aspect (resolution, clarity, contrast, noise, exposure, artefacts, positioning) is derived from measurements of
this image: the signal statistics stored at upload (``imaging/quality``), the image borders, and - for positioning -
the anatomy outlined during analysis. The cut-offs are the same simple rules used to flag technically limited
inputs; they describe image properties and are not a radiological quality grade.
"""

from __future__ import annotations

import numpy as np

from app.pipeline.context import Context

GOOD, FAIR, LIMITED = "good", "acceptable", "limited"


def _item(aspect: str, rating: str, text: str) -> dict:
    return {"aspect": aspect, "rating": rating, "text": text}


def _blank_border_fraction(img: np.ndarray) -> float:
    """Share of the image occupied by uniform rows/columns at its edges (padding, letterboxing, blank film)."""
    g = img.mean(axis=-1) if img.ndim == 3 else img
    g = g.astype(np.float32)
    rng = float(g.max() - g.min()) or 1.0
    flat_r = g.std(axis=1) < 0.01 * rng
    flat_c = g.std(axis=0) < 0.01 * rng

    def run(flags: np.ndarray) -> int:
        n = 0
        for f in flags:
            if not f:
                break
            n += 1
        return n

    rows = run(flat_r) + run(flat_r[::-1])
    cols = run(flat_c) + run(flat_c[::-1])
    h, w = g.shape
    kept = max(h - rows, 0) * max(w - cols, 0)
    return 1 - kept / (h * w)


def _resolution(ctx: Context) -> dict:
    s = ctx.series[0]
    if s.ndim == 3:
        i, j, k = s.image.shape
        sx, sy, sz = s.spacing
        rating = LIMITED if sz > 3.0 or k < 20 else (FAIR if sz > 1.5 else GOOD)
        return _item(
            "Resolution",
            rating,
            f"{i} × {j} pixels per slice ({sx:.2f} × {sy:.2f} mm), {k} slices {sz:.2f} mm apart."
            + (" Thick slices can hide small structures." if sz > 3.0 else ""),
        )
    h, w = s.image.shape[:2]
    ps = s.meta.get("PixelSpacing") or s.meta.get("ImagerPixelSpacing")
    short = min(h, w)
    need = (1024, 512) if ctx.modality in ("CXR", "XR", "MG") else (256, 180)
    rating = GOOD if short >= need[0] else FAIR if short >= need[1] else LIMITED
    detail = f"{w} × {h} pixels" + (
        f" ({float(ps[0]):.2f} mm per pixel)" if ps else " (physical pixel size not recorded)"
    )
    note = {
        GOOD: "Sufficient for assessing fine detail.",
        FAIR: "Adequate for the main structures; fine detail may be limited.",
        LIMITED: "Low resolution: small structures and subtle changes may not be visible.",
    }[rating]
    return _item("Resolution", rating, f"{detail}. {note}")


def report(ctx: Context) -> list[dict]:
    s = ctx.series[0]
    q = s.meta.get("_quality") or {}
    items = [_resolution(ctx)]
    if q.get("kind") == "2d":
        sharp = q.get("sharpness_laplacian_var_x1000", 1.0)
        items.append(
            _item("Clarity", LIMITED, "Edges are soft: the image appears blurred or heavily downsampled.")
            if sharp < 0.05
            else _item("Clarity", GOOD, "Edges and fine structures appear sharp.")
        )
        contrast, clipped = q.get("contrast_std", 0.2), q.get("clipped_fraction", 0.0)
        items.append(
            _item(
                "Contrast", LIMITED, "Very low contrast: structures of similar density are hard to separate."
            )
            if contrast < 0.08
            else _item("Contrast", GOOD, "Good separation between bright and dark structures.")
        )
        noise = q.get("noise_sigma_est", 0.0)
        items.append(
            _item("Noise", LIMITED, "Noticeable graininess may hide subtle findings.")
            if noise > 0.08
            else _item("Noise", GOOD, "Low image noise.")
        )
        items.append(
            _item(
                "Exposure",
                LIMITED,
                f"{clipped:.0%} of the image is at the darkest or brightest value (saturated or blank areas).",
            )
            if clipped > 0.25
            else _item("Exposure", GOOD, "No large saturated or burnt-out areas.")
        )
        border = _blank_border_fraction(s.image)
        items.append(
            _item(
                "Artefacts",
                LIMITED if border > 0.2 else FAIR,
                f"Blank borders or padding cover about {border:.0%} of the image; the anatomy occupies a smaller part "
                "of the frame.",
            )
            if border > 0.05
            else _item("Artefacts", GOOD, "No blank borders or padding detected.")
        )
    elif q.get("kind") == "3d":
        issues = q.get("issues") or []
        items.append(
            _item("Volume", LIMITED, " ".join(issues))
            if issues
            else _item("Volume", GOOD, "Slice geometry and intensity range are suitable for assessment.")
        )
    for rating, text in ctx.positioning:  # only from handlers that actually checked the anatomy's position
        items.append(_item("Positioning", rating, text))
    worst = (
        LIMITED
        if any(i["rating"] == LIMITED for i in items)
        else FAIR
        if any(i["rating"] == FAIR for i in items)
        else GOOD
    )
    items.append(
        _item(
            "Overall visibility",
            worst,
            {
                GOOD: "Good image quality for interpretation.",
                FAIR: "Adequate image quality, with minor limitations noted above.",
                LIMITED: "Image quality limits interpretation; see the aspects marked limited.",
            }[worst],
        )
    )
    return items
