"""Mammographic breast density - MONAI ``breast_density_classification`` (InceptionV3, Mayo Clinic data).

Predicts the BI-RADS breast composition category A-D. It does NOT detect cancer.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from app.ai.bundles import load_network
from app.ai.manager import get_manager, track_inference

BUNDLE = "breast_density_classification"
MODEL_ID = "monai-breast-density-inceptionv3"
CATEGORIES = {
    "A": "almost entirely fatty",
    "B": "scattered areas of fibroglandular density",
    "C": "heterogeneously dense",
    "D": "extremely dense",
}


def classify(img: np.ndarray) -> tuple[dict[str, float], dict]:
    net, device, warns = get_manager().get(MODEL_ID, lambda d: load_network(BUNDLE, d), 400)
    g = img.mean(axis=-1) if img.ndim == 3 else img
    g = g.astype(np.float32)
    g = (g - g.min()) / max(float(g.max() - g.min()), 1e-6)  # ScaleIntensityd(0, 1)
    # MONAI's PIL reader yields (W, H) arrays; the bundle therefore sees transposed images
    x = torch.from_numpy(np.ascontiguousarray(g.T))[None, None].repeat(1, 3, 1, 1)
    x = F.interpolate(x, size=(299, 299), mode="area")  # Resized (MONAI default mode "area")
    with torch.no_grad(), track_inference(device) as stats:
        out = torch.sigmoid(net(x.to(device))).float().cpu().numpy()[0]
    stats.update(device=device, warnings=warns)
    return {k: float(v) for k, v in zip(CATEGORIES, out, strict=True)}, stats
