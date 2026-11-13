"""Brain tumour sub-region segmentation - MONAI ``brats_mri_segmentation`` (SegResNet, BraTS 2018).

Requires four co-registered, skull-stripped sequences (T1c, T1, T2, FLAIR) at ~1 mm.
Output sub-regions (BraTS convention): tumour core (TC), whole tumour (WT),
enhancing tumour (ET). The stored label map uses
1 = necrotic / non-enhancing core (TC \\ ET), 2 = peritumoral oedema (WT \\ TC),
3 = enhancing tumour (ET).
"""

from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import SlidingWindowInferer
from monai.transforms import NormalizeIntensity

from app.ai.bundles import load_network
from app.ai.manager import get_manager, track_inference

BUNDLE = "brats_mri_segmentation"
MODEL_ID = "monai-brats-segresnet"
CHANNELS = ("T1c", "T1", "T2", "FLAIR")  # bundle channel_def order
LABELS = {"1": "Necrotic / non-enhancing tumour core", "2": "Peritumoral oedema", "3": "Enhancing tumour"}
COLORS = {"1": "#ef4444", "2": "#facc15", "3": "#3b82f6"}
MIN_WT_ML = 1.0  # smaller segmented volumes are reported as "not detected"

_PATTERNS = [
    ("T1c", r"t1[\s_-]*(c|ce|gd|post|contrast|\+c)|t1c|t1gd|t1ce"),
    ("FLAIR", r"flair|t2[\s_-]*f\b|t2f"),
    ("T2", r"t2(?!.*flair)|t2w"),
    ("T1", r"t1(?!.*(c|ce|gd|post|contrast))|t1w|t1n"),
]


def match_sequences(labels: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """labels: series_id -> label. Returns (channel -> series_id, missing channels)."""
    found: dict[str, str] = {}
    for sid, label in labels.items():
        lab = label.lower()
        for chan, pat in _PATTERNS:
            if chan not in found and re.search(pat, lab):
                found[chan] = sid
                break
    return found, [c for c in CHANNELS if c not in found]


def preflight(vols: list[np.ndarray], spacings: list[list[float]]) -> list[str]:
    """Reasons the inputs are outside the model's validated domain (empty == ok)."""
    problems = []
    shapes = {v.shape for v in vols}
    if len(shapes) != 1:
        problems.append(
            f"Sequences are on different voxel grids {sorted(shapes)}; the model requires "
            "co-registered inputs (register them first, e.g. with the BraTS pipeline)."
        )
    flair = vols[CHANNELS.index("FLAIR")]
    zero_frac = float((flair == 0).mean())
    if zero_frac < 0.4:
        problems.append(f"Only {zero_frac:.0%} background voxels: inputs do not appear skull-stripped.")
    for sp in spacings:
        if any(abs(s - 1.0) > 0.25 for s in sp):
            problems.append(
                f"Voxel spacing {', '.join(f'{s:.2f}' for s in sp)} mm differs from the 1 mm the model "
                "was trained on; volumes are resampled, accuracy unverified."
            )
            break
    return problems


def segment(vols: list[np.ndarray], spacing: list[float], force_cpu: bool = False) -> tuple[np.ndarray, dict]:
    """vols: [T1c, T1, T2, FLAIR] canonical arrays. Returns label map (I, J, K) uint8."""
    net, device, warns = get_manager().get(
        MODEL_ID, lambda d: load_network(BUNDLE, d), 1500, force_cpu=force_cpu
    )
    x = torch.from_numpy(np.stack(vols).astype(np.float32))
    orig_shape = x.shape[1:]
    if any(abs(s - 1.0) > 0.25 for s in spacing):
        target = [max(8, round(n * s)) for n, s in zip(orig_shape, spacing, strict=True)]
        x = F.interpolate(x[None], size=target, mode="trilinear", align_corners=False)[0]
    x = NormalizeIntensity(nonzero=True, channel_wise=True)(x)
    inferer = SlidingWindowInferer(roi_size=(240, 240, 160), sw_batch_size=1, overlap=0.5)
    with torch.no_grad(), track_inference(device) as stats:
        with torch.autocast("cuda", enabled=device == "cuda"):
            logits = inferer(x[None].to(device), net)
        prob = torch.sigmoid(logits.float())
    if prob.shape[2:] != orig_shape:
        prob = F.interpolate(prob, size=tuple(orig_shape), mode="trilinear", align_corners=False)
    tc, wt, et = (prob[0] > 0.5).cpu().numpy()
    labels = np.zeros(orig_shape, np.uint8)
    labels[wt] = 2
    labels[tc] = 1
    labels[et] = 3
    stats.update(device=device, warnings=warns)
    return labels, stats


def volumes_ml(labels: np.ndarray, spacing: list[float]) -> dict[str, float]:
    vox = float(np.prod(spacing)) / 1000.0
    et = float((labels == 3).sum() * vox)
    tc = float(((labels == 1) | (labels == 3)).sum() * vox)
    wt = float((labels > 0).sum() * vox)
    return {
        "whole_tumour_ml": wt,
        "tumour_core_ml": tc,
        "enhancing_tumour_ml": et,
        "oedema_ml": wt - tc,
        "necrotic_core_ml": tc - et,
    }


def hemisphere(labels: np.ndarray, brain: np.ndarray, affine: np.ndarray) -> tuple[str, str]:
    tumour = np.argwhere(labels > 0)
    if len(tumour) == 0:
        return "", ""
    world_t = (affine[:3, :3] @ tumour.T).T + affine[:3, 3]
    b = np.argwhere(brain[::2, ::2, ::2]) * 2
    world_b = (affine[:3, :3] @ b.T).T + affine[:3, 3]
    mid = float(np.median(world_b[:, 0]))
    right = float((world_t[:, 0] > mid).mean())
    if 0.25 < right < 0.75:
        side = "crossing the midline / bilateral"
    else:
        side = "right cerebral hemisphere" if right >= 0.75 else "left cerebral hemisphere"
    return side, (
        "Heuristic: share of segmented tumour voxels on each side of the brain-mask midline "
        f"({right:.0%} right). No atlas registration is performed."
    )
