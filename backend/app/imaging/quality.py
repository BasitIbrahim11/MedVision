"""Technical image-quality indicators.

These are deterministic signal measurements (resolution, dynamic range, clipping,
sharpness, noise, slice geometry). They flag technically limited inputs; they are
not a radiological image-quality grade.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def noise_sigma(img: np.ndarray) -> float:
    """Immerkaer (1996) fast noise variance estimation on a [0,1] image."""
    step = max(1, max(img.shape) // 1024)
    g = img[::step, ::step]
    h, w = g.shape
    if h < 3 or w < 3:
        return 0.0
    conv = np.abs(ndimage.convolve(g, _IMMERKAER, mode="reflect"))[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * conv.sum() / (6 * (w - 2) * (h - 2)))


def _gray(img: np.ndarray) -> np.ndarray:
    return img.mean(axis=-1) if img.ndim == 3 else img


def assess_2d(img: np.ndarray, modality: str) -> dict:
    g = _gray(img).astype(np.float64)
    h, w = g.shape
    lo, hi = float(g.min()), float(g.max())
    rng = hi - lo if hi > lo else 1.0
    norm = (g - lo) / rng
    clipped = float(((g <= lo) | (g >= hi)).mean())
    contrast = float(norm.std())
    lap = ndimage.laplace(norm)
    sharpness = float(lap.var() * 1000)
    noise = noise_sigma(norm)
    issues = []
    min_side = 512 if modality in ("CXR", "XR", "MG") else 128
    if min(h, w) < min_side:
        issues.append(
            f"Low resolution ({w}x{h}); models resample to their input size but fine detail may be lost."
        )
    if clipped > 0.25:
        issues.append(
            f"{clipped:.0%} of pixels sit at the minimum/maximum value (clipping or large borders)."
        )
    if contrast < 0.08:
        issues.append("Very low global contrast.")
    if sharpness < 0.05:
        issues.append("Low high-frequency content: image may be blurred or heavily downsampled.")
    if noise > 0.08:
        issues.append("High estimated noise level.")
    return {
        "kind": "2d",
        "width": w,
        "height": h,
        "dynamic_range": [lo, hi],
        "clipped_fraction": round(clipped, 4),
        "contrast_std": round(contrast, 4),
        "sharpness_laplacian_var_x1000": round(sharpness, 4),
        "noise_sigma_est": round(noise, 4),
        "issues": issues,
        "adequate": len(issues) == 0,
        "method": "Deterministic signal statistics (scipy/scikit-image); not a radiological quality grade.",
    }


def assess_3d(vol: np.ndarray, spacing: list[float], modality: str) -> dict:
    i, j, k = vol.shape
    sx, sy, sz = spacing
    issues = []
    if max(spacing) / max(min(spacing), 1e-6) > 4:
        issues.append(f"Highly anisotropic voxels ({sx:.2f} x {sy:.2f} x {sz:.2f} mm).")
    if k < 20:
        issues.append(f"Only {k} slices; volumetric models may be unreliable.")
    lo, hi = float(np.percentile(vol, 0.5)), float(np.percentile(vol, 99.5))
    if modality == "CT":
        if lo > -500:
            issues.append("Intensities do not include air (~-1000 HU); data may not be in Hounsfield units.")
        if sz > 3.0:
            issues.append(f"Slice spacing {sz:.1f} mm exceeds 3 mm; small nodules may be missed.")
    return {
        "kind": "3d",
        "shape": [i, j, k],
        "spacing_mm": [round(s, 3) for s in spacing],
        "field_of_view_mm": [round(i * sx, 1), round(j * sy, 1), round(k * sz, 1)],
        "intensity_p0_5_p99_5": [round(lo, 2), round(hi, 2)],
        "issues": issues,
        "adequate": len(issues) == 0,
        "method": "Geometry and intensity statistics; not a radiological quality grade.",
    }
