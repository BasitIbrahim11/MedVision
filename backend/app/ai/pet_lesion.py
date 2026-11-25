"""PET lesion segmentation (FDG whole-body PET): MedVision 2.5D U-Net trained on autoPET (scripts/train_specialist.py
pet_lesion_segment_v2), operating point chosen on validation patients (scripts/evaluate_pet_lesions.py).

Input is the PET volume alone (no CT), in any unit: uptake is expressed relative to the body's own median uptake
(``normalise``), so SUV, Bq/mL and unitless images give the same model input. The volume is resampled to a fixed
grid (3.2 x 3.2 mm in plane, 3 mm between slices; RAS axes as decoded by imaging.io), and every axial slice is
segmented together with its two neighbours (three channels). Shared by training, evaluation and the pipeline so the
model always sees identical preprocessing.

The model outlines tracer-avid regions that match expert tumour outlines in its training data (lymphoma, melanoma,
lung cancer). It does not separate malignant from inflammatory or physiological uptake: its output is a suspected
lesion to be read by a nuclear-medicine physician, never a cancer diagnosis or a stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from app.ai import specialist as sp

NAME = "pet_lesion_segment_v2"
MODEL_ID = "medvision-pet-lesion"
SPACING = (3.2, 3.2, 3.0)  # mm, (I, J, K) of the RAS grid; K = axial slices
SIZE = 256  # in-plane grid after resampling (819 mm field of view, a whole-body PET fits)
MAX_RATIO = 40.0  # uptake ratio mapped to the top of the 8-bit range (log scale)


def available() -> bool:
    return sp.available(NAME)


def reference_uptake(vol: np.ndarray) -> float:
    """Median uptake of the body (voxels above 20 % of the volume's 95th percentile): the normalisation reference."""
    v = vol[np.isfinite(vol)]
    p95 = float(np.percentile(v, 95)) if v.size else 0.0
    body = v[v > 0.2 * p95] if p95 > 0 else v[v > 0]
    return float(np.median(body)) if body.size else 1.0


@dataclass
class Grid:
    """How the model grid relates to the original volume."""

    shape: tuple[int, int, int]  # original (I, J, K)
    zoom: tuple[float, float, float]  # original -> resampled
    crop: tuple[int, int]  # offset of the SIZE x SIZE window in the resampled plane (negative = padded)
    resampled: tuple[int, int, int]


def normalise(vol: np.ndarray, spacing: list[float] | tuple[float, ...]) -> tuple[np.ndarray, Grid, float]:
    """PET volume (any unit) -> (SIZE, SIZE, K') uint8 log-ratio volume on the model grid, its Grid, the reference."""
    ref = reference_uptake(vol)
    zoom = tuple(float(s) / t for s, t in zip(spacing, SPACING, strict=True))
    r = ndimage.zoom(np.nan_to_num(vol, nan=0.0).astype(np.float32) / max(ref, 1e-6), zoom, order=1)
    enc = (np.clip(np.log1p(np.clip(r, 0, None)) / np.log1p(MAX_RATIO), 0, 1) * 255).astype(np.uint8)
    out = np.zeros((SIZE, SIZE, enc.shape[2]), np.uint8)
    ci, cj = (enc.shape[0] - SIZE) // 2, (enc.shape[1] - SIZE) // 2
    si, sj = max(ci, 0), max(cj, 0)
    di, dj = max(-ci, 0), max(-cj, 0)
    ni, nj = min(SIZE - di, enc.shape[0] - si), min(SIZE - dj, enc.shape[1] - sj)
    out[di : di + ni, dj : dj + nj] = enc[si : si + ni, sj : sj + nj]
    return out, Grid(vol.shape, zoom, (ci, cj), enc.shape), ref


def to_grid(mask: np.ndarray, g: Grid) -> np.ndarray:
    """A mask of the original volume -> the model grid (bool, SIZE x SIZE x K')."""
    m = ndimage.zoom(mask.astype(np.float32), g.zoom, order=1) > 0.5
    return _window(m, g)


def _window(a: np.ndarray, g: Grid) -> np.ndarray:
    out = np.zeros((SIZE, SIZE, a.shape[2]), a.dtype)
    ci, cj = g.crop
    si, sj, di, dj = max(ci, 0), max(cj, 0), max(-ci, 0), max(-cj, 0)
    ni, nj = min(SIZE - di, a.shape[0] - si), min(SIZE - dj, a.shape[1] - sj)
    out[di : di + ni, dj : dj + nj] = a[si : si + ni, sj : sj + nj]
    return out


def from_grid(p: np.ndarray, g: Grid) -> np.ndarray:
    """Model-grid probabilities -> the original volume's voxel grid."""
    full = np.zeros(g.resampled, np.float32)
    ci, cj = g.crop
    si, sj, di, dj = max(ci, 0), max(cj, 0), max(-ci, 0), max(-cj, 0)
    ni, nj = min(SIZE - di, full.shape[0] - si), min(SIZE - dj, full.shape[1] - sj)
    full[si : si + ni, sj : sj + nj] = p[di : di + ni, dj : dj + nj]
    back = ndimage.zoom(full, [o / r for o, r in zip(g.shape, g.resampled, strict=True)], order=1)
    out = np.zeros(g.shape, np.float32)  # zoom can be off by one voxel
    sl = tuple(slice(0, min(a, b)) for a, b in zip(g.shape, back.shape, strict=True))
    out[sl] = back[sl]
    return out


def slice_stack(enc: np.ndarray, ks: np.ndarray | list[int] | None = None) -> np.ndarray:
    """(SIZE, SIZE, K) -> (N, SIZE, SIZE, 3): each axial slice with its neighbours below and above as channels."""
    ks = np.arange(enc.shape[2]) if ks is None else np.asarray(ks)
    k_max = enc.shape[2] - 1
    return np.stack([enc[:, :, np.clip(ks + d, 0, k_max)] for d in (-1, 0, 1)], -1).transpose(2, 0, 1, 3)


def predict(net, enc: np.ndarray, cfg: dict, device: str, batch: int = 24) -> np.ndarray:
    """Lesion probability for every voxel of the model grid (SIZE, SIZE, K)."""
    out = np.zeros(enc.shape, np.float32)
    for s in range(0, enc.shape[2], batch):
        ks = np.arange(s, min(s + batch, enc.shape[2]))
        out[:, :, ks] = sp.segment_batch(net, slice_stack(enc, ks), cfg, device)[:, 0].transpose(1, 2, 0)
    return out


def segment(vol: np.ndarray, spacing: list[float]) -> tuple[np.ndarray, float, dict]:
    """(lesion probability on the original grid, reference uptake, run stats)."""
    import time

    cfg = sp.load_config(NAME)
    net, device, warn = sp._model(NAME)
    t0 = time.time()
    enc, g, ref = normalise(vol, spacing)
    p = predict(net, enc, cfg, device)
    stats = {"device": device, "seconds": round(time.time() - t0, 2), "slices": int(enc.shape[2])}
    if warn:
        stats["warnings"] = warn
    return from_grid(p, g), ref, stats


@dataclass
class Lesion:
    mask: np.ndarray  # bool, original grid
    peak: float  # highest model probability inside the region
    volume_ml: float
    uptake_ratio_max: float  # highest uptake / body median uptake
    box: list[float]  # i0, j0, k0, i1, j1, k1
    slices: list[int]


def lesions(prob: np.ndarray, vol: np.ndarray, spacing: list[float], ref: float, cfg: dict) -> list[Lesion]:
    """Connected regions above the pixel threshold, kept when their volume and peak probability reach the
    validation-chosen minimums (config: min_volume_ml, region_min_score). Largest first."""
    thr = sp.pixel_threshold(cfg)
    lab, n = ndimage.label(prob >= thr)
    if not n:
        return []
    vox_ml = float(np.prod(spacing)) / 1000.0
    idx = range(1, n + 1)
    sizes = ndimage.sum(np.ones_like(prob), lab, idx)
    peaks = ndimage.maximum(prob, lab, idx)
    hot = ndimage.maximum(vol, lab, idx)
    objs = ndimage.find_objects(lab)
    out = []
    for i in range(n):
        vol_ml = float(sizes[i]) * vox_ml
        if vol_ml < cfg.get("min_volume_ml", 0.5) or peaks[i] < cfg.get("region_min_score", thr):
            continue
        sl = objs[i]
        m = lab == i + 1
        out.append(
            Lesion(
                mask=m,
                peak=float(peaks[i]),
                volume_ml=vol_ml,
                uptake_ratio_max=float(hot[i]) / max(ref, 1e-6),
                box=[
                    float(sl[0].start),
                    float(sl[1].start),
                    float(sl[2].start),
                    float(sl[0].stop),
                    float(sl[1].stop),
                    float(sl[2].stop),
                ],
                slices=sorted(int(k) for k in np.unique(np.nonzero(m.any(axis=(0, 1)))[0])),
            )
        )
    return sorted(out, key=lambda x: -x.volume_ml)
