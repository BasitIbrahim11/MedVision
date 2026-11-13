"""MedVision CXR lesion model: TB-pattern abnormality classification + lesion segmentation.

Architecture (shared by training, evaluation and inference so they cannot drift apart):
TorchXRayVision DenseNet121 encoder (initialised from the chest-X-ray-pretrained ``densenet121-res224-all``
weights) + U-Net decoder (lesion masks) + global-pooling classification head (image-level TB-pattern
abnormality). Trained by ``scripts/train_cxr_lesion.py`` on the NLM Shenzhen set (radiologist lesion masks,
Yang et al. 2022) and evaluated by ``scripts/evaluate_cxr_lesion.py`` on held-out Shenzhen patients and on the
external Montgomery set. Decision thresholds are chosen on the validation split only and stored with the
weights.

Preprocessing differs from the xrv classifier path on purpose: the full radiograph is letterboxed (padded to a
square) instead of centre-cropped, so lesions near the lateral chest wall are never cut off, and downsampling
uses area interpolation (anti-aliased).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
from scipy import ndimage

from app.ai.manager import get_manager, track_inference
from app.core.config import get_settings

MODEL_ID = "medvision-cxr-lesion"
SIZE = 512

# Output channel 0 = any annotated TB-related lesion; 1..7 = lesion groups built from the Shenzhen labels.
GROUPS: dict[str, list[str]] = {
    "Consolidation / infiltrate": [
        "Small_Infiltrate_(non-linear)",
        "Moderate_Infiltrate_(non-linear)",
        "Severe_Infiltrate_(Consolidation)",
        "Miliary",
    ],
    "Nodule(s)": ["Single_Nodule_(non-calcified)", "Clustered_Nodule_(2mm-5mm_apart)"],
    "Calcification": [
        "Calcified_Nodule",
        "Calcification_(other_than_nodule&lymphnod)",
        "Calcified_lymph_node",
    ],
    "Cavity": ["Cavity"],
    "Pleural effusion": ["Pleural_Effusion"],
    "Pleural thickening": [
        "Apical_Thickening",
        "Pleural_Thickening_(non-apical)",
        "Thickening_of_interlobar_fissure",
    ],
    "Fibrotic / linear opacity": ["Linear_Density", "Retraction"],
}
CHANNELS = ["Any lesion", *GROUPS]

COLORS = {
    "Consolidation / infiltrate": "#f97316",
    "Nodule(s)": "#eab308",
    "Calcification": "#e5e7eb",
    "Cavity": "#a855f7",
    "Pleural effusion": "#0ea5e9",
    "Pleural thickening": "#14b8a6",
    "Fibrotic / linear opacity": "#f43f5e",
}


# ----------------------------------------------------------------------------- network


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int) -> None:
        super().__init__()
        self.conv = _block(cin + cskip, cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class LesionNet(nn.Module):
    """DenseNet121 encoder (1-channel, xrv units) -> U-Net decoder + image-level head."""

    def __init__(self, n_seg: int = len(CHANNELS), pretrained_encoder: bool = False) -> None:
        super().__init__()
        dn = xrv.models.DenseNet(
            weights="densenet121-res224-all" if pretrained_encoder else None,
            cache_dir=str(get_settings().model_dir / "torchxrayvision"),
        )
        self.enc = dn.features
        self.up4 = Up(1024, 1024, 256)  # s32 -> s16 (denseblock3)
        self.up3 = Up(256, 512, 128)  # -> s8 (denseblock2)
        self.up2 = Up(128, 256, 64)  # -> s4 (denseblock1)
        self.up1 = Up(64, 64, 32)  # -> s2 (relu0)
        self.seg = nn.Conv2d(32, n_seg, 1)
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Linear(1024, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.enc
        x0 = e.relu0(e.norm0(e.conv0(x)))  # s2, 64
        x1 = e.denseblock1(e.pool0(x0))  # s4, 256
        x2 = e.denseblock2(e.transition1(x1))  # s8, 512
        x3 = e.denseblock3(e.transition2(x2))  # s16, 1024
        x4 = F.relu(e.norm5(e.denseblock4(e.transition3(x3))))  # s32, 1024
        logit = self.cls(self.drop(F.adaptive_avg_pool2d(x4, 1).flatten(1)))[:, 0]
        d = self.up1(self.up2(self.up3(self.up4(x4, x3), x2), x1), x0)
        seg = F.interpolate(self.seg(d), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logit, seg


# ----------------------------------------------------------------------------- preprocessing


@dataclass
class Letterbox:
    """Square, padded, 512 px image in xrv units plus the geometry to map outputs back."""

    x: np.ndarray  # (512, 512) float32 in [-1024, 1024]
    pad: tuple[int, int]  # top, left padding in original pixels
    side: int  # padded square side in original pixels
    shape: tuple[int, int]  # original (h, w)


def to_uint8(image: np.ndarray, display: np.ndarray | None = None) -> np.ndarray:
    """Same 8-bit mapping as the xrv classifier path (``cxr.prepare``)."""
    src = display if display is not None else image
    if src.ndim == 3:
        src = src.mean(axis=-1)
    if display is not None:
        lo, hi = float(src.min()), float(src.max())
    elif src.min() >= 0 and src.max() <= 255:
        lo, hi = 0.0, 255.0
    else:
        lo, hi = np.percentile(src, [0.5, 99.5])
    return (np.clip((src - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def letterbox(img8: np.ndarray, size: int = SIZE) -> Letterbox:
    h, w = img8.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    sq = np.zeros((side, side), np.uint8)
    sq[top : top + h, left : left + w] = img8
    small = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA)
    return Letterbox(xrv.utils.normalize(small.astype(np.float32), 255), (top, left), side, (h, w))


def letterbox_mask(mask: np.ndarray, lb: Letterbox, size: int = SIZE) -> np.ndarray:
    """Binary mask in original pixels -> (size, size) bool in model space (area-weighted, >= 0.5)."""
    sq = np.zeros((lb.side, lb.side), np.float32)
    top, left = lb.pad
    sq[top : top + lb.shape[0], left : left + lb.shape[1]] = mask > 0
    return cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA) >= 0.5


def unletterbox(prob: np.ndarray, lb: Letterbox) -> np.ndarray:
    """(512, 512) map -> original image frame (bilinear), cropping the padding."""
    big = cv2.resize(prob.astype(np.float32), (lb.side, lb.side), interpolation=cv2.INTER_LINEAR)
    top, left = lb.pad
    return big[top : top + lb.shape[0], left : left + lb.shape[1]]


# ----------------------------------------------------------------------------- inference


def weights_path() -> Path:
    return get_settings().model_dir / "medvision" / "cxr_lesion_v1.pt"


def config_path() -> Path:
    return weights_path().with_suffix(".json")


def available() -> bool:
    return weights_path().exists() and config_path().exists()


def load_config() -> dict:
    return json.loads(config_path().read_text())


def _load(device: str) -> LesionNet:
    net = LesionNet(pretrained_encoder=False)
    state = torch.load(weights_path(), map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    return net.to(device).eval()


@torch.no_grad()
def predict(
    lb: Letterbox, net: LesionNet | None = None, device: str | None = None
) -> tuple[float, np.ndarray]:
    """Raw outputs: (classification logit, sigmoid lesion maps (C, 512, 512))."""
    x = torch.from_numpy(lb.x)[None, None]
    if net is None:
        net, device, _ = get_manager().get(MODEL_ID, _load, 250)
    x = x.to(device)
    with torch.autocast("cuda", enabled=device == "cuda"):
        logit, seg = net(x)
    return float(logit.float()[0]), torch.sigmoid(seg.float())[0].cpu().numpy()


def calibrated_probability(logit: float, temperature: float) -> float:
    return float(1 / (1 + np.exp(-logit / temperature)))


@dataclass
class Lesion:
    group: str
    channel: int
    mask: np.ndarray  # bool, model space (512, 512)
    peak: float
    mean: float
    area_px: int  # model-space pixels


def lesions(maps: np.ndarray, cfg: dict) -> list[Lesion]:
    """Connected components of the any-lesion map above the validated pixel threshold, each assigned to the
    lesion group with the highest mean probability inside it."""
    thr, min_area = cfg["pixel_threshold"], cfg["min_component_px"]
    lab, n = ndimage.label(maps[0] >= thr)
    out = []
    for k in range(1, n + 1):
        comp = lab == k
        area = int(comp.sum())
        if area < min_area:
            continue
        group_means = [float(maps[c][comp].mean()) for c in range(1, maps.shape[0])]
        g = int(np.argmax(group_means))
        out.append(
            Lesion(
                group=CHANNELS[g + 1],
                channel=g + 1,
                mask=comp,
                peak=float(maps[0][comp].max()),
                mean=float(maps[0][comp].mean()),
                area_px=area,
            )
        )
    return sorted(out, key=lambda le: -le.peak)


def run(image: np.ndarray, display: np.ndarray | None = None) -> tuple[dict, Letterbox, np.ndarray, dict]:
    """Full inference: returns (outputs, letterbox geometry, lesion maps, runtime stats)."""
    cfg = load_config()
    lb = letterbox(to_uint8(image, display))
    mgr = get_manager()
    net, device, warns = mgr.get(MODEL_ID, _load, 250)
    with track_inference(device) as stats:
        logit, maps = predict(lb, net, device)
    stats.update(device=device, warnings=warns)
    prob = calibrated_probability(logit, cfg["temperature"])
    return {"logit": logit, "probability": prob}, lb, maps, stats
