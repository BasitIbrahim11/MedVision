"""MedVision specialist image models: one config-driven implementation for the modality-specific 2D models.

Kinds
* ``classify`` - timm backbone -> softmax over the classes of one diagnostic task (whole image).
* ``segment``  - timm encoder + U-Net decoder -> per-pixel probability of one lesion type (polyp, skin lesion,
  breast mass), returned in the original image frame.
* ``detect``   - torchvision Faster R-CNN -> labelled boxes in original pixel coordinates (cells, parasites).

Every model is two files in ``data/models/medvision``: ``<name>.json`` (architecture, preprocessing, class keys,
decision thresholds and the validation summary, written by ``scripts/train_specialist.py`` from validation data
only) and ``<name>.pt`` (weights). Training, evaluation and inference all call the functions below, so the
preprocessing used in production is the preprocessing that was evaluated. Clinical wording for the class keys lives
in ``app.pipeline.specialist`` - this module only knows numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.ai.manager import get_manager, track_inference
from app.core.config import get_settings

# ------------------------------------------------------------------------------------------------ files


def model_dir() -> Path:
    return get_settings().model_dir / "medvision"


def config_path(name: str) -> Path:
    return model_dir() / f"{name}.json"


def weights_path(name: str) -> Path:
    return model_dir() / f"{name}.pt"


def available(name: str) -> bool:
    return config_path(name).exists() and weights_path(name).exists()


@lru_cache(maxsize=64)
def load_config(name: str) -> dict:
    return json.loads(config_path(name).read_text())


# ------------------------------------------------------------------------------------------------ preprocessing


def to_rgb8(image: np.ndarray) -> np.ndarray:
    """Any stored 2D image -> (H, W, 3) uint8. 8-bit data is used as is; other ranges get a 0.5-99.5 percentile
    window (the same rule for training data and uploads)."""
    a = np.asarray(image)
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    if a.dtype != np.uint8:
        f = a.astype(np.float32)
        if f.min() >= 0 and f.max() <= 255 and np.allclose(f, np.round(f)):
            a = f.astype(np.uint8)
        else:
            lo, hi = np.percentile(f, [0.5, 99.5])
            a = (np.clip((f - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    elif a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    return np.ascontiguousarray(a)


@dataclass(frozen=True)
class Geometry:
    """How a model-space square maps back to the original image: original = (model - pad) / scale."""

    scale_x: float
    scale_y: float
    pad_x: float
    pad_y: float
    shape: tuple[int, int]


def fit(rgb: np.ndarray, size: int, mode: str) -> tuple[np.ndarray, Geometry]:
    """Resize to (size, size). ``letterbox`` keeps the aspect ratio (black padding), ``squash`` stretches."""
    h, w = rgb.shape[:2]
    interp = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR
    if mode == "squash":
        out = cv2.resize(rgb, (size, size), interpolation=interp)
        return out, Geometry(size / w, size / h, 0.0, 0.0, (h, w))
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.zeros((size, size, 3), np.uint8)
    py, px = (size - nh) // 2, (size - nw) // 2
    out[py : py + nh, px : px + nw] = cv2.resize(rgb, (nw, nh), interpolation=interp)
    return out, Geometry(s, s, float(px), float(py), (h, w))


def to_tensor(batch_rgb8: np.ndarray, mean: list[float], std: list[float]) -> torch.Tensor:
    """(N, S, S, 3) uint8 -> normalised float tensor (N, 3, S, S)."""
    t = torch.from_numpy(np.ascontiguousarray(batch_rgb8)).permute(0, 3, 1, 2).float().div(255)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (t - m) / s


def unfit(prob: np.ndarray, g: Geometry) -> np.ndarray:
    """Model-space map (S, S) -> original image frame (H, W)."""
    h, w = g.shape
    x0, y0 = g.pad_x, g.pad_y
    x1, y1 = x0 + w * g.scale_x, y0 + h * g.scale_y
    ya, xa = int(round(y0)), int(round(x0))
    crop = prob[ya : max(int(round(y1)), ya + 1), xa : max(int(round(x1)), xa + 1)]
    return cv2.resize(crop.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------------------------------------ networks


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """timm encoder (5 feature levels) -> U-Net decoder -> ``n_out`` logit maps at input resolution."""

    def __init__(self, backbone: str, n_out: int = 1, pretrained: bool = False) -> None:
        super().__init__()
        self.enc = timm.create_model(backbone, features_only=True, pretrained=pretrained)
        ch = self.enc.feature_info.channels()  # 4 (ConvNeXt) or 5 (ResNet) levels
        widths = [256, 128, 64, 32][: len(ch) - 1]
        self.dec = nn.ModuleList()
        cin = ch[-1]
        for skip, wd in zip(reversed(ch[:-1]), widths, strict=True):
            self.dec.append(_block(cin + skip, wd))
            cin = wd
        self.head = nn.Conv2d(cin, n_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.enc(x)
        d = f[-1]
        for blk, skip in zip(self.dec, reversed(f[:-1]), strict=True):
            d = F.interpolate(d, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            d = blk(torch.cat([d, skip], 1))
        return F.interpolate(self.head(d), size=x.shape[-2:], mode="bilinear", align_corners=False)


def build(cfg: dict, pretrained: bool = False) -> nn.Module:
    kind, arch = cfg["kind"], cfg["arch"]
    if kind == "classify":
        return timm.create_model(
            arch["backbone"], pretrained=pretrained, num_classes=len(cfg["classes"]), drop_rate=0.2
        )
    if kind == "segment":
        return UNet(arch["backbone"], len(cfg["classes"]), pretrained=pretrained)
    if kind == "detect":
        from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        net = fasterrcnn_resnet50_fpn_v2(
            weights="DEFAULT" if pretrained else None,
            weights_backbone=None,
            min_size=arch.get("min_size", 800),
            max_size=arch.get("max_size", 1333),
            box_detections_per_img=arch.get("max_detections", 300),
        )
        net.roi_heads.box_predictor = FastRCNNPredictor(
            net.roi_heads.box_predictor.cls_score.in_features, len(cfg["classes"]) + 1
        )
        return net
    raise ValueError(f"unknown specialist kind {kind}")


# ------------------------------------------------------------------------------------------------ inference


def _model(name: str) -> tuple[nn.Module, str, list[str]]:
    cfg = load_config(name)

    def loader(device: str) -> nn.Module:
        net = build(cfg)
        net.load_state_dict(torch.load(weights_path(name), map_location="cpu", weights_only=True))
        return net.to(device).eval()

    return get_manager().get(cfg["id"] + ":" + name, loader, cfg.get("vram_mb", 400))


def _forward_classify(net: nn.Module, x: torch.Tensor, cfg: dict, device: str) -> np.ndarray:
    """Softmax probabilities with the configured test-time augmentation and temperature."""
    views = [x] + ([torch.flip(x, dims=[3])] if "hflip" in cfg.get("tta", []) else [])
    views += [torch.flip(x, dims=[2])] if "vflip" in cfg.get("tta", []) else []
    t = cfg.get("temperature", 1.0)
    with torch.autocast("cuda", enabled=device == "cuda"):
        logits = torch.stack([net(v.to(device)).float() for v in views]).mean(0)
    return torch.softmax(logits / t, 1).cpu().numpy()


@torch.no_grad()
def classify_batch(net: nn.Module, rgb8: np.ndarray, cfg: dict, device: str) -> np.ndarray:
    """(N, S, S, 3) uint8 already fitted -> (N, classes) probabilities. Used by evaluation and inference."""
    inp = cfg["input"]
    return _forward_classify(net, to_tensor(rgb8, inp["mean"], inp["std"]), cfg, device)


@torch.no_grad()
def segment_batch(net: nn.Module, rgb8: np.ndarray, cfg: dict, device: str) -> np.ndarray:
    """(N, S, S, 3) uint8 fitted -> (N, C, S, S) per-class lesion probability (horizontal-flip TTA if configured)."""
    inp = cfg["input"]
    x = to_tensor(rgb8, inp["mean"], inp["std"]).to(device)
    with torch.autocast("cuda", enabled=device == "cuda"):
        p = torch.sigmoid(net(x).float())
        if "hflip" in cfg.get("tta", []):
            p = (p + torch.flip(torch.sigmoid(net(torch.flip(x, dims=[3])).float()), dims=[3])) / 2
    return p.cpu().numpy()


@torch.no_grad()
def detect_batch(net: nn.Module, rgb8_list: list[np.ndarray], device: str) -> list[dict]:
    """Original-size RGB images -> [{'boxes' (K,4) x0y0x1y1, 'labels' (K,) class index, 'scores' (K,)}]."""
    xs = [
        torch.from_numpy(np.ascontiguousarray(i)).permute(2, 0, 1).float().div(255).to(device)
        for i in rgb8_list
    ]
    with torch.autocast("cuda", enabled=device == "cuda"):
        out = net(xs)
    return [
        {
            "boxes": o["boxes"].float().cpu().numpy(),
            "labels": o["labels"].cpu().numpy() - 1,  # 0 is background in torchvision
            "scores": o["scores"].float().cpu().numpy(),
        }
        for o in out
    ]


def classify(name: str, image: np.ndarray) -> tuple[dict[str, float], dict]:
    """One image -> ({class key: probability}, runtime stats)."""
    cfg = load_config(name)
    rgb, _ = fit(to_rgb8(image), cfg["input"]["size"], cfg["input"]["resize"])
    net, device, warns = _model(name)
    with track_inference(device) as stats:
        p = classify_batch(net, rgb[None], cfg, device)[0]
    stats.update(device=device, warnings=warns)
    return {c: float(v) for c, v in zip(cfg["classes"], p, strict=True)}, stats


def segment(name: str, image: np.ndarray) -> tuple[np.ndarray, dict]:
    """One image -> (probability maps in the original frame: (H, W) for a one-class model, (C, H, W) otherwise,
    runtime stats)."""
    cfg = load_config(name)
    rgb, g = fit(to_rgb8(image), cfg["input"]["size"], cfg["input"]["resize"])
    net, device, warns = _model(name)
    with track_inference(device) as stats:
        p = segment_batch(net, rgb[None], cfg, device)[0]
    stats.update(device=device, warnings=warns)
    maps = np.stack([unfit(c, g) for c in p])
    return (maps[0] if len(maps) == 1 else maps), stats


def pixel_threshold(cfg: dict, cls: str | None = None) -> float:
    t = cfg.get("pixel_threshold", 0.5)
    return float(t.get(cls, 0.5) if isinstance(t, dict) else t)


def detect(name: str, image: np.ndarray) -> tuple[list[dict], dict]:
    """One image -> ([{'label', 'score', 'box'}] above the configured score threshold, runtime stats)."""
    cfg = load_config(name)
    rgb = to_rgb8(image)
    net, device, warns = _model(name)
    with track_inference(device) as stats:
        out = detect_batch(net, [rgb], device)[0]
    stats.update(device=device, warnings=warns)
    thr = cfg.get("score_thresholds", {})
    dets = [
        {"label": cfg["classes"][int(lab)], "score": float(s), "box": [float(v) for v in b]}
        for b, lab, s in zip(out["boxes"], out["labels"], out["scores"], strict=True)
        if s >= thr.get(cfg["classes"][int(lab)], cfg.get("score_threshold", 0.5))
    ]
    return dets, stats


def decide(cfg: dict, probs: dict[str, float]) -> tuple[str, float, bool]:
    """(top class, its probability, decided). Below the validated abstention threshold the result is
    indeterminate rather than forced to a class."""
    top = max(probs, key=probs.get)
    return top, probs[top], probs[top] >= cfg.get("decision", {}).get("abstain_below", 0.0)
