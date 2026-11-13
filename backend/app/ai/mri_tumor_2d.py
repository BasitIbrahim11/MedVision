"""MedVision single-image brain MRI model: tumour presence and type + tumour outline on one 2D slice.

Used when a brain MRI study is a single image or a single series (the BraTS model needs four co-registered
sequences). Trained by ``scripts/train_brain_mri_2d.py`` on public data (Figshare contrast-enhanced T1 tumour
slices with radiologist masks, MSD BraTS slices of all four sequences, IXI normal brains) and evaluated on
patient-held-out data by ``scripts/evaluate_brain_mri_2d.py``. Thresholds come from validation data only and
are stored next to the weights.

Architecture (shared by training, evaluation and inference): ResNet-34 encoder (timm) -> U-Net decoder
(tumour mask) + global-pooling head with four classes (no tumour, meningioma, glioma, pituitary tumour).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from app.ai.manager import get_manager, track_inference
from app.core.config import get_settings

MODEL_ID = "medvision-brain-mri-2d"
SIZE = 256
CLASSES = ["No tumour", "Meningioma", "Glioma", "Pituitary tumour"]


def normalise(img: np.ndarray) -> np.ndarray:
    """Any 2D slice (square or not) -> (SIZE, SIZE) uint8: 0.5-99.5 percentile window, area resize."""
    a = img.astype(np.float32)
    if a.ndim == 3:
        a = a.mean(axis=-1)
    h, w = a.shape
    if h != w:
        s = max(h, w)
        sq = np.full((s, s), a.min(), np.float32)
        sq[(s - h) // 2 : (s - h) // 2 + h, (s - w) // 2 : (s - w) // 2 + w] = a
        a = sq
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    interp = cv2.INTER_AREA if a.shape[0] > SIZE else cv2.INTER_LINEAR
    return (cv2.resize(a, (SIZE, SIZE), interpolation=interp) * 255).astype(np.uint8)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class TumourNet(nn.Module):
    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.enc = timm.create_model("resnet34", features_only=True, pretrained=pretrained, in_chans=1)
        ch = self.enc.feature_info.channels()  # [64, 64, 128, 256, 512] at strides 2..32
        self.dec = nn.ModuleList(
            [
                _block(ch[4] + ch[3], 256),
                _block(256 + ch[2], 128),
                _block(128 + ch[1], 64),
                _block(64 + ch[0], 32),
            ]
        )
        self.seg = nn.Conv2d(32, 1, 1)
        self.drop = nn.Dropout(0.3)
        self.cls = nn.Linear(ch[4], len(CLASSES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.enc(x)
        logits = self.cls(self.drop(F.adaptive_avg_pool2d(f[4], 1).flatten(1)))
        d = f[4]
        for blk, skip in zip(self.dec, (f[3], f[2], f[1], f[0]), strict=True):
            d = F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            d = blk(torch.cat([d, skip], 1))
        seg = F.interpolate(self.seg(d), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits, seg


def to_tensor(x8: np.ndarray) -> torch.Tensor:
    """uint8 (N, SIZE, SIZE) or (SIZE, SIZE) -> float tensor (N, 1, SIZE, SIZE), zero mean / unit range."""
    t = torch.from_numpy(np.asarray(x8)).float().div(255).sub(0.5).div(0.25)
    return t[None, None] if t.ndim == 2 else t[:, None]


def weights_path() -> Path:
    return get_settings().model_dir / "medvision" / "brain_mri_2d_v1.pt"


def config_path() -> Path:
    return weights_path().with_suffix(".json")


def available() -> bool:
    return weights_path().exists() and config_path().exists()


@lru_cache(maxsize=1)
def load_config() -> dict:
    return json.loads(config_path().read_text())


def _load(device: str) -> TumourNet:
    net = TumourNet(pretrained=False)
    net.load_state_dict(torch.load(weights_path(), map_location="cpu", weights_only=True))
    return net.to(device).eval()


@torch.no_grad()
def predict_batch(net: TumourNet, x8: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """(class probabilities (N, 4), tumour probability maps (N, SIZE, SIZE))."""
    with torch.autocast("cuda", enabled=device == "cuda"):
        logits, seg = net(to_tensor(x8).to(device))
    return torch.softmax(logits.float(), 1).cpu().numpy(), torch.sigmoid(seg.float())[:, 0].cpu().numpy()


def run(image: np.ndarray) -> tuple[dict, np.ndarray, dict]:
    """One slice -> ({'probs', 'tumour_probability'}, tumour map in the ORIGINAL image frame, runtime stats)."""
    x8 = normalise(image)
    net, device, warns = get_manager().get(MODEL_ID, _load, 200)
    with track_inference(device) as stats:
        probs, maps = predict_batch(net, x8[None], device)
    stats.update(device=device, warnings=warns)
    h, w = image.shape[:2]
    s = max(h, w)
    full = cv2.resize(maps[0], (s, s), interpolation=cv2.INTER_LINEAR)
    top, left = (s - h) // 2, (s - w) // 2
    full = full[top : top + h, left : left + w]
    p = probs[0]
    return (
        {
            "probs": {c: float(v) for c, v in zip(CLASSES, p, strict=True)},
            "tumour_probability": float(1 - p[0]),
        },
        full,
        stats,
    )


def decide(out: dict, tumour_map: np.ndarray) -> dict:
    """Validated decision: tumour present / indeterminate / no tumour, the region mask and the likely type."""
    cfg = load_config()
    mask = tumour_map >= cfg["pixel_threshold"]
    lab, n = ndimage.label(mask)
    largest = int(np.bincount(lab.ravel())[1:].max()) if n else 0
    scale = (SIZE / max(tumour_map.shape)) ** 2  # area in model pixels, independent of the input size
    area_model_px = largest * scale
    p = out["tumour_probability"]
    has_region = area_model_px >= max(cfg["min_region_px"], 1)
    if p >= cfg["present_at_or_above"] and has_region:
        state = "present"
    elif p < cfg["absent_below"]:
        state = "absent"
    else:
        state = "indeterminate"
    types = {c: v for c, v in out["probs"].items() if c != "No tumour"}
    total = sum(types.values()) or 1.0
    best = max(types, key=types.get)
    return {
        "state": state,
        "mask": mask,
        "type": best,
        "type_share": round(types[best] / total, 3),
        "type_confident": types[best] / total >= cfg["type_confident_share"],
    }
