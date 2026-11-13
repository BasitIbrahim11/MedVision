"""Chest radiograph models (TorchXRayVision).

* DenseNet121 ``densenet121-res224-all`` - 18-label multi-label classifier.
* ChestX-Det PSPNet - 14 anatomical structures (segmentation).
* Grad-CAM on the DenseNet's last dense block - *explanatory attribution only*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv

from app.ai.manager import get_manager, track_inference
from app.core.config import get_settings

CLS_ID = "xrv-densenet121-all"
SEG_ID = "xrv-chestxdet-pspnet"

# "Suspected" = at/above the model's published operating point (0.5 after xrv op_norm); 0.4-0.5 is shown as
# "indeterminate". An earlier 0.6 cut-off was rejected after independent evaluation: on PneumoniaMNIST it cut
# Consolidation sensitivity from 0.86 to 0.01 (data/evaluations/cxr_pneumonia_kermany.json).
SUSPECT_ABOVE = 0.5
INDETERMINATE_ABOVE = 0.4

URGENT = {"Pneumothorax"}
FOLLOW_UP = {
    "Mass",
    "Nodule",
    "Lung Lesion",
    "Pneumonia",
    "Consolidation",
    "Effusion",
    "Edema",
    "Cardiomegaly",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Opacity",
    "Atelectasis",
    "Infiltration",
    "Hernia",
}

# display order for overlapping ChestX-Det structures (background first, small organs last)
PAINT_ORDER = [
    "Spine",
    "Mediastinum",
    "Weasand",
    "Facies Diaphragmatica",
    "Aorta",
    "Left Scapula",
    "Right Scapula",
    "Left Clavicle",
    "Right Clavicle",
    "Left Lung",
    "Right Lung",
    "Heart",
    "Left Hilus Pulmonis",
    "Right Hilus Pulmonis",
]

ANATOMY_COLORS = {
    "Left Lung": "#38bdf8",
    "Right Lung": "#22d3ee",
    "Heart": "#f43f5e",
    "Aorta": "#f97316",
    "Mediastinum": "#a78bfa",
    "Left Clavicle": "#facc15",
    "Right Clavicle": "#eab308",
    "Left Scapula": "#84cc16",
    "Right Scapula": "#65a30d",
    "Left Hilus Pulmonis": "#fb7185",
    "Right Hilus Pulmonis": "#e11d48",
    "Facies Diaphragmatica": "#14b8a6",
    "Weasand": "#94a3b8",
    "Spine": "#64748b",
}


def _cache() -> str:
    return str(get_settings().model_dir / "torchxrayvision")


def _load_cls(device: str):
    return xrv.models.DenseNet(weights="densenet121-res224-all", cache_dir=_cache()).to(device).eval()


def _load_seg(device: str):
    return xrv.baseline_models.chestx_det.PSPNet(cache_dir=_cache()).to(device).eval()


@dataclass
class CxrInput:
    """Square, centre-cropped image in xrv units [-1024, 1024] plus the crop geometry."""

    xrv: np.ndarray  # (s, s) float32
    crop: tuple[int, int, int]  # oy, ox, side (in original pixel coordinates)
    shape: tuple[int, int]


def prepare(image: np.ndarray, display: np.ndarray | None = None) -> CxrInput:
    """Map the image to 8-bit as in xrv training data (8-bit exports, xrv.utils.normalize(img, 255)).

    * DICOM: the VOI-LUT'd ``display`` image, min-max scaled.
    * 8-bit rasters (PNG/JPEG): used as is (0..255), exactly the xrv convention.
    * higher bit-depth rasters: 0.5-99.5 percentile window.
    """
    src = display if display is not None else image
    if src.ndim == 3:
        src = src.mean(axis=-1)
    if display is not None:
        lo, hi = float(src.min()), float(src.max())
    elif src.min() >= 0 and src.max() <= 255:
        lo, hi = 0.0, 255.0
    else:
        lo, hi = np.percentile(src, [0.5, 99.5])
    img8 = np.clip((src - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    h, w = img8.shape
    s = min(h, w)
    oy, ox = (h - s) // 2, (w - s) // 2
    crop = img8[oy : oy + s, ox : ox + s]
    return CxrInput(xrv.utils.normalize(crop.astype(np.float32), 255), (oy, ox, s), (h, w))


def _resize_t(arr: np.ndarray, size: int) -> torch.Tensor:
    """Anti-aliased resize. TorchXRayVision's training resizer (skimage) anti-aliases; plain bilinear
    interpolation of a 3000-4000 px radiograph to 224 px samples every ~15th pixel and aliases fine detail."""
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False, antialias=True)


def _uncrop(arr_s: np.ndarray, inp: CxrInput) -> np.ndarray:
    """Place a square uint8 model-space map (already at crop size) back into the image frame."""
    oy, ox, s = inp.crop
    full = np.zeros(inp.shape, np.uint8)
    full[oy : oy + s, ox : ox + s] = arr_s
    return full


# ----------------------------------------------------------------------------- inference


def classify(inp: CxrInput) -> tuple[dict[str, float], dict]:
    mgr = get_manager()
    model, device, warns = mgr.get(CLS_ID, _load_cls, 120)
    x = _resize_t(inp.xrv, 224).to(device)
    with torch.no_grad(), track_inference(device) as stats:
        out = model(x)[0].float().cpu().numpy()
    stats.update(device=device, warnings=warns)
    return {p: float(v) for p, v in zip(model.pathologies, out, strict=True) if p}, stats


def gradcam(inp: CxrInput, label: str) -> np.ndarray:
    """Grad-CAM (Selvaraju et al. 2017) of the raw logit for ``label``; returns (s, s) in [0,1]."""
    model, device, _ = get_manager().get(CLS_ID, _load_cls, 120)
    idx = model.pathologies.index(label)
    x = _resize_t(inp.xrv, 224).to(device).requires_grad_(False)
    with torch.enable_grad():
        feats = model.features(x)
        feats.retain_grad()
        pooled = F.adaptive_avg_pool2d(F.relu(feats), (1, 1)).flatten(1)
        logit = model.classifier(pooled)[0, idx]
        grad = torch.autograd.grad(logit, feats)[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=(inp.crop[2], inp.crop[2]), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def segment(inp: CxrInput) -> tuple[np.ndarray, list[str], dict]:
    """Returns a label map (s, s) uint8 where value k+1 == structure k (argmax over
    overlapping structures, background where all probabilities < 0.5)."""
    mgr = get_manager()
    model, device, warns = mgr.get(SEG_ID, _load_seg, 600)
    x = _resize_t(inp.xrv, 512).to(device)
    with torch.no_grad(), track_inference(device) as stats:
        prob = torch.sigmoid(model(x))[0]
    prob = F.interpolate(prob[None], size=(inp.crop[2],) * 2, mode="bilinear", align_corners=False)[0]
    prob = prob.cpu().numpy()
    stats.update(device=device, warnings=warns)
    return prob, list(model.targets), stats


# ----------------------------------------------------------------------------- measurements


def cardiothoracic_ratio(prob: np.ndarray, targets: list[str]) -> dict | None:
    """CTR = max horizontal heart width / max horizontal width spanned by both lungs.

    Lung outer margins approximate the inner thoracic diameter. Valid for PA films;
    AP projection magnifies the heart.
    """
    heart = prob[targets.index("Heart")] > 0.5
    lungs = (prob[targets.index("Left Lung")] > 0.5) | (prob[targets.index("Right Lung")] > 0.5)
    if heart.sum() < 100 or lungs.sum() < 1000:
        return None
    hc = np.where(heart.any(axis=0))[0]
    lc = np.where(lungs.any(axis=0))[0]
    heart_w = hc.max() - hc.min() + 1
    thorax_w = lc.max() - lc.min() + 1
    return {
        "ctr": float(heart_w / thorax_w),
        "heart_width_px": int(heart_w),
        "thorax_width_px": int(thorax_w),
    }


def laterality_check(prob: np.ndarray, targets: list[str]) -> str | None:
    """Patient-left lung should appear on the image right in a standard PA/AP display."""
    left = prob[targets.index("Left Lung")] > 0.5
    right = prob[targets.index("Right Lung")] > 0.5
    if left.sum() < 500 or right.sum() < 500:
        return "Lung segmentation incomplete; laterality could not be checked."
    lx = np.where(left)[1].mean()
    rx = np.where(right)[1].mean()
    if lx < rx:
        return (
            "Segmented patient-left lung lies on the image left: the image may be flipped "
            "horizontally, or situs anomaly. Left/right statements are unreliable."
        )
    return None


def attribution_location(cam: np.ndarray, prob: np.ndarray, targets: list[str]) -> tuple[str, dict]:
    """Share of Grad-CAM mass (top 20% of pixels) inside each segmented structure."""
    thr = np.quantile(cam, 0.8)
    hot = cam >= thr
    total = float(cam[hot].sum()) or 1.0
    shares = {}
    for name in ("Right Lung", "Left Lung", "Heart", "Mediastinum", "Facies Diaphragmatica"):
        m = prob[targets.index(name)] > 0.5
        shares[name] = round(float(cam[hot & m].sum()) / total, 3)
    top = max(shares, key=shares.get)
    if shares[top] < 0.25:
        return "attribution diffuse / outside segmented thoracic structures", shares
    lung_split = shares["Right Lung"] + shares["Left Lung"]
    if lung_split > 0.5 and min(shares["Right Lung"], shares["Left Lung"]) > 0.35 * lung_split:
        return "attribution over both lungs", shares
    return f"attribution concentrated over the {top.lower()}", shares
