"""Metastasis detection in lymph-node histopathology tiles - MONAI ``pathology_tumor_detection``
(ResNet18, Camelyon16, 224 x 224 RGB patches at level 0 / ~40x).

The uploaded image is tiled into non-overlapping 224 px patches; background tiles
are skipped with a saturation-based tissue mask; each tissue tile receives the
model's metastasis probability. The resulting tile grid is a genuine model output
(patch classification), not an attribution heatmap.
"""

from __future__ import annotations

import numpy as np
import torch

from app.ai.bundles import load_network
from app.ai.manager import get_manager, track_inference

BUNDLE = "pathology_tumor_detection"
MODEL_ID = "monai-pathology-tumor-resnet18"
TILE = 224
POSITIVE = 0.5


def tissue_mask(rgb: np.ndarray) -> np.ndarray:
    """Tissue where HSV saturation > 0.07 and not near-white (Otsu-free, deterministic)."""
    f = rgb.astype(np.float32) / 255.0
    mx, mn = f.max(-1), f.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return (sat > 0.07) & (mx < 0.95)


def tile_probabilities(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns (prob grid [rows, cols] with NaN for background, tissue fraction grid, stats)."""
    net, device, warns = get_manager().get(MODEL_ID, lambda d: load_network(BUNDLE, d), 300)
    h, w = rgb.shape[:2]
    pad_h, pad_w = (-h) % TILE, (-w) % TILE
    padded = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=255)
    rows, cols = padded.shape[0] // TILE, padded.shape[1] // TILE
    tissue = tissue_mask(padded)
    frac = tissue.reshape(rows, TILE, cols, TILE).mean(axis=(1, 3))
    coords = [(r, c) for r in range(rows) for c in range(cols) if frac[r, c] >= 0.25]
    grid = np.full((rows, cols), np.nan, np.float32)
    with torch.no_grad(), track_inference(device) as stats:
        for start in range(0, len(coords), 64):
            chunk = coords[start : start + 64]
            batch = np.stack([padded[r * TILE : (r + 1) * TILE, c * TILE : (c + 1) * TILE] for r, c in chunk])
            x = torch.from_numpy(batch).permute(0, 3, 1, 2).float()
            x = x / 127.5 - 1.0  # ScaleIntensityRanged 0..255 -> -1..1
            p = torch.sigmoid(net(x.to(device))).float().cpu().numpy().reshape(-1)
            for (r, c), v in zip(chunk, p, strict=True):
                grid[r, c] = v
    stats.update(device=device, warnings=warns, tiles=len(coords))
    return grid, frac, stats
