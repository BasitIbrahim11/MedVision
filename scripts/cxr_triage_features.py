"""Per-image model outputs used to select and evaluate the chest radiograph triage rule.

For every image of the labelled CXR sets available locally, computes exactly what the app computes:
* MedVision CXR lesion model: image-level logit, peak lesion-pixel probability, lesion regions (validated
  pixel threshold and minimum size) and their total area;
* TorchXRayVision DenseNet121-all: the 18 label scores (app preprocessing).

Sets: Shenzhen train/val/test (lesion-model split; TB vs normal, adults, China), Montgomery (TB vs normal,
adults, USA; external), PneumoniaMNIST train/val/test (Kermany pneumonia vs normal, children, China).
Cached in data/models/medvision/cxr_triage_features.npz (imported by evaluate_cxr_triage.py).
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torchxrayvision as xrv
from train_cxr_lesion import OUT, build_cache, montgomery_cache

from app.ai import cxr
from app.ai import cxr_lesion as cl
from eval_common import DATASETS, ROOT

DEVICE = "cuda"
CACHE = OUT / "cxr_triage_features.npz"


@torch.no_grad()
def lesion_features(net: cl.LesionNet, images512: np.ndarray, cfg: dict) -> np.ndarray:
    """images512: letterboxed uint8 (N, 512, 512) -> (N, 4): logit, peak pixel prob, n regions, region px."""
    out = []
    for s in range(0, len(images512), 8):
        x = torch.from_numpy(images512[s : s + 8]).float().div(255)[:, None].to(DEVICE) * 2048 - 1024
        with torch.autocast("cuda"):
            lg, seg = net(x)
        maps = torch.sigmoid(seg.float()).cpu().numpy()
        for logit, m in zip(lg.float().cpu().numpy(), maps, strict=True):
            regions = cl.lesions(m, cfg)
            out.append([logit, float(m[0].max()), len(regions), sum(r.area_px for r in regions)])
    return np.array(out, np.float32)


@torch.no_grad()
def xrv_features(model, images: list[np.ndarray]) -> np.ndarray:
    out = []
    for img in images:
        inp = cxr.prepare(img.astype(np.float32))
        out.append(model(cxr._resize_t(inp.xrv, 224).to(DEVICE))[0].float().cpu().numpy())
    return np.stack(out)


def letterboxed(img8: np.ndarray) -> np.ndarray:
    lb = cl.letterbox(img8)
    return np.round((lb.x + 1024) / 2048 * 255).astype(np.uint8)


def compute() -> dict[str, np.ndarray]:
    from PIL import Image

    cfg = cl.load_config()
    net = cl.LesionNet().to(DEVICE)
    net.load_state_dict(torch.load(OUT / "cxr_lesion_v1.pt", map_location="cpu", weights_only=True))
    net.eval()
    model = xrv.models.DenseNet(
        weights="densenet121-res224-all", cache_dir=str(ROOT / "data/models/torchxrayvision")
    ).to(DEVICE)
    model.eval()

    sz, mg = build_cache(), montgomery_cache()
    split = json.loads((OUT / "cxr_lesion_split.json").read_text())
    name_idx = {str(n): i for i, n in enumerate(sz["names"])}
    res: dict[str, np.ndarray] = {"xrv_labels": np.array(model.pathologies)}

    def add(key: str, imgs512: np.ndarray, originals: list[np.ndarray], y: np.ndarray) -> None:
        res[f"{key}_lesion"] = lesion_features(net, imgs512, cfg)
        res[f"{key}_xrv"] = xrv_features(model, originals)
        res[f"{key}_y"] = y.astype(np.int8)
        print(f"{key}: {len(y)} images", flush=True)

    load = lambda p: np.array(Image.open(p).convert("L"))  # noqa: E731
    for k in ("train", "val", "test"):
        ids = [name_idx[n] for n in split[k]]
        add(
            f"shenzhen_{k}",
            sz["images"][ids],
            [load(DATASETS / "shenzhen" / "CXR_png" / f"{sz['names'][i]}.png") for i in ids],
            sz["labels"][ids],
        )
    add(
        "montgomery",
        mg["images"],
        [load(DATASETS / "montgomery" / "MontgomerySet" / "CXR_png" / f"{n}.png") for n in mg["names"]],
        mg["labels"],
    )
    pm = np.load(DATASETS / "medmnist" / "pneumoniamnist_224.npz")
    for k in ("train", "val", "test"):
        imgs = pm[f"{k}_images"]
        add(f"pneumonia_{k}", np.stack([letterboxed(i) for i in imgs]), list(imgs), pm[f"{k}_labels"].ravel())
    np.savez_compressed(CACHE, **res)
    return res


def load() -> dict[str, np.ndarray]:
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    return compute()


if __name__ == "__main__":
    compute()
