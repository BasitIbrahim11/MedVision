"""Train the MedVision CXR lesion model (TB-pattern classification + lesion segmentation).

Data: NLM Shenzhen chest X-ray set (Jaeger et al., Quant Imaging Med Surg 2014; 662 frontal CXRs,
326 normal / 336 tuberculosis) with radiologist lesion masks for every TB image (Yang F et al.,
"Annotations of lung abnormalities in the Shenzhen chest X-ray dataset for computer-aided screening of
pulmonary diseases", Data 2022). Public, from
https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/
-> data/datasets/shenzhen (CXR_png/, Annotations/masks/, Annotations-2/masks/).

Split: stratified 70/15/15 (seed 2026) by image; the dataset provides one radiograph per subject and no
patient identifiers, so the split is image = patient level. A near-duplicate audit (thumbnail correlation)
checks for repeated images across splits and against the external Montgomery set. The split is written to
data/models/medvision/cxr_lesion_split.json and reused by evaluate_cxr_lesion.py. Montgomery (138 CXRs,
USA) is never used for training or model selection.

Usage:  cd scripts && PYTHONPATH=../backend ../backend/.venv/bin/python train_cxr_lesion.py [--epochs 60]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

from app.ai import cxr_lesion as cl
from eval_common import DATASETS, ROOT

SZ = DATASETS / "shenzhen"
MG = DATASETS / "montgomery" / "MontgomerySet"
OUT = ROOT / "data" / "models" / "medvision"
CACHE = SZ / "cache_512.npz"
SEED = 2026
LABEL2GROUP = {lab: i + 1 for i, labs in enumerate(cl.GROUPS.values()) for lab in labs}
MASK_RE = re.compile(r"^(CHNCXR_\d{4}_[01])_(.+)_(\d+)\.png$")


def load_png(path: Path) -> np.ndarray:
    im = np.array(Image.open(path))
    return im.astype(np.float32)


def masks_by_image(folder: Path) -> dict[str, list[tuple[str, Path]]]:
    out: dict[str, list[tuple[str, Path]]] = {}
    for p in sorted(folder.glob("*.png")):
        m = MASK_RE.match(p.name)
        if m:
            out.setdefault(m.group(1), []).append((m.group(2), p))
    return out


def build_cache() -> dict:
    """Letterboxed 512 px uint8 images + bit-packed channel masks (reader 1 and reader 2) + instance masks."""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}
    names = sorted(p.stem for p in (SZ / "CXR_png").glob("*.png"))
    r1, r2 = masks_by_image(SZ / "Annotations" / "masks"), masks_by_image(SZ / "Annotations-2" / "masks")
    imgs, ch1, ch2, inst_img, inst_ch, inst_mask = [], [], [], [], [], []
    for i, name in enumerate(names):
        raw = load_png(SZ / "CXR_png" / f"{name}.png")
        lb = cl.letterbox(cl.to_uint8(raw))
        imgs.append(np.round((lb.x + 1024) / 2048 * 255).astype(np.uint8))
        for reader, store, keep_instances in ((r1, ch1, True), (r2, ch2, False)):
            chans = np.zeros((len(cl.CHANNELS), cl.SIZE, cl.SIZE), bool)
            for label, path in reader.get(name, []):
                m = cl.letterbox_mask(np.array(Image.open(path)), lb)
                chans[0] |= m
                g = LABEL2GROUP.get(label)
                if g:
                    chans[g] |= m
                if keep_instances and m.any():
                    inst_img.append(i)
                    inst_ch.append(g or 0)
                    inst_mask.append(np.packbits(m))
            store.append(np.packbits(chans, axis=0))
        if i % 50 == 0:
            print(f"cache {i}/{len(names)}", flush=True)
    data = {
        "names": np.array(names),
        "labels": np.array([int(n.endswith("_1")) for n in names]),
        "images": np.stack(imgs),
        "masks_r1": np.stack(ch1),
        "masks_r2": np.stack(ch2),
        "has_r2": np.array([n in r2 for n in names]),
        "inst_img": np.array(inst_img),
        "inst_ch": np.array(inst_ch),
        "inst_mask": np.stack(inst_mask),
    }
    np.savez_compressed(CACHE, **data)
    return data


def montgomery_cache() -> dict:
    path = MG / "cache_512.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    files = sorted((MG / "CXR_png").glob("*.png"))
    imgs = []
    for f in files:
        lb = cl.letterbox(cl.to_uint8(load_png(f)))
        imgs.append(np.round((lb.x + 1024) / 2048 * 255).astype(np.uint8))
    data = {
        "names": np.array([f.stem for f in files]),
        "labels": np.array([int(f.stem.endswith("_1")) for f in files]),
        "images": np.stack(imgs),
    }
    np.savez_compressed(path, **data)
    return data


def make_split(labels: np.ndarray) -> dict[str, list[int]]:
    rng = np.random.default_rng(SEED)
    split = {"train": [], "val": [], "test": []}
    for cls in (0, 1):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_val, n_test = round(0.15 * len(idx)), round(0.15 * len(idx))
        split["test"] += idx[:n_test].tolist()
        split["val"] += idx[n_test : n_test + n_val].tolist()
        split["train"] += idx[n_test + n_val :].tolist()
    return {k: sorted(v) for k, v in split.items()}


def duplicate_audit(sz: dict, mg: dict, split: dict, thr: float = 0.985) -> dict:
    """Near-duplicate radiographs across splits / datasets via 32x32 thumbnail correlation."""

    def thumbs(images: np.ndarray) -> np.ndarray:
        t = F.adaptive_avg_pool2d(torch.from_numpy(images).float()[:, None], 32).flatten(1)
        t = t - t.mean(1, keepdim=True)
        return (t / (t.norm(dim=1, keepdim=True) + 1e-6)).numpy()

    a, b = thumbs(sz["images"]), thumbs(mg["images"])
    where = {i: k for k, v in split.items() for i in v}
    sim = a @ a.T
    np.fill_diagonal(sim, 0)
    pairs = [
        (int(i), int(j), float(sim[i, j]))
        for i, j in zip(*np.where(np.triu(sim) > thr), strict=True)
        if where[i] != where[j]
    ]
    cross = a @ b.T
    ext = [(int(i), int(j), float(cross[i, j])) for i, j in zip(*np.where(cross > thr), strict=True)]
    return {
        "threshold": thr,
        "shenzhen_cross_split_pairs": [
            {"a": str(sz["names"][i]), "b": str(sz["names"][j]), "corr": round(c, 4)} for i, j, c in pairs
        ],
        "shenzhen_montgomery_pairs": [
            {"a": str(sz["names"][i]), "b": str(mg["names"][j]), "corr": round(c, 4)} for i, j, c in ext
        ],
    }


# ----------------------------------------------------------------------------- augmentation (GPU)


def augment(x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Random affine (no horizontal flip: laterality is anatomical) + intensity jitter."""
    n = x.shape[0]
    ang = (torch.rand(n, device=x.device) - 0.5) * math.radians(20)
    scale = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    tx, ty = ((torch.rand(2, n, device=x.device) - 0.5) * 0.12).unbind(0)
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    m = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    # intensity in [0,1]: gamma, contrast, brightness, noise
    gamma = torch.exp((torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.6)
    x = x.clamp(0, 1) ** gamma
    c = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    b = (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.12
    x = ((x - 0.5) * c + 0.5 + b + torch.randn_like(x) * 0.01).clamp(0, 1)
    return x, m


def to_xrv(x01: torch.Tensor) -> torch.Tensor:
    return x01 * 2048 - 1024


def batch(data: dict, idx: list[int], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(data["images"][idx]).float().div(255)[:, None].to(device)
    m = np.unpackbits(data["masks_r1"][idx], axis=1)[:, : len(cl.CHANNELS)]
    m = torch.from_numpy(m).float().to(device)
    y = torch.from_numpy(data["labels"][idx]).float().to(device)
    return x, m, y


def seg_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=torch.tensor(3.0, device=logits.device)
    )
    p = torch.sigmoid(logits)
    inter = (p * target).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1)
    w = torch.ones(len(cl.CHANNELS), device=logits.device)
    w[0] = 2.0  # the any-lesion map drives the displayed localisation
    return bce + (dice * w).sum() / w.sum()


@torch.no_grad()
def evaluate(net, data: dict, idx: list[int], device: str) -> dict:
    net.eval()
    logits, inter, denom = [], 0.0, 0.0
    for s in range(0, len(idx), 16):
        x, m, _ = batch(data, idx[s : s + 16], device)
        with torch.autocast("cuda"):
            lg, seg = net(to_xrv(x))
        logits.append(lg.float().cpu())
        p = (torch.sigmoid(seg[:, 0].float()) >= 0.5).float()
        inter += float((p * m[:, 0]).sum())
        denom += float(p.sum() + m[:, 0].sum())
    y = data["labels"][idx]
    lg = torch.cat(logits).numpy()
    return {"auroc": float(roc_auc_score(y, lg)), "dice_any": 2 * inter / max(denom, 1.0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    device = "cuda"

    data = build_cache()
    mg = montgomery_cache()
    split = make_split(data["labels"])
    audit = duplicate_audit(data, mg, split)
    print(
        "duplicate audit:",
        len(audit["shenzhen_cross_split_pairs"]),
        "cross-split pairs,",
        len(audit["shenzhen_montgomery_pairs"]),
        "Shenzhen-Montgomery pairs",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cxr_lesion_split.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "unit": "image (one radiograph per subject; no patient identifiers in the dataset)",
                **{k: [str(data["names"][i]) for i in v] for k, v in split.items()},
                "duplicate_audit": audit,
            },
            indent=1,
        )
    )

    net = cl.LesionNet(pretrained_encoder=True).to(device)
    enc_params = list(net.enc.parameters())
    enc_ids = {id(p) for p in enc_params}
    head_params = [p for p in net.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW(
        [{"params": enc_params, "lr": args.lr / 3}, {"params": head_params, "lr": args.lr}], weight_decay=1e-4
    )
    steps = args.epochs * math.ceil(len(split["train"]) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr / 3, args.lr], total_steps=steps, pct_start=0.1
    )
    scaler = torch.amp.GradScaler()
    best, best_score, log = None, -1.0, []
    train_idx = list(split["train"])
    for epoch in range(args.epochs):
        net.train()
        random.shuffle(train_idx)
        t0, tot = time.time(), 0.0
        for s in range(0, len(train_idx) - args.batch + 1, args.batch):
            x, m, y = batch(data, train_idx[s : s + args.batch], device)
            x, m = augment(x, m)
            with torch.autocast("cuda"):
                lg, seg = net(to_xrv(x))
                loss = F.binary_cross_entropy_with_logits(lg.float(), y) + seg_loss(seg.float(), m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        v = evaluate(net, data, split["val"], device)
        score = v["auroc"] + v["dice_any"]
        log.append({"epoch": epoch, "loss": round(tot, 3), **{k: round(val, 4) for k, val in v.items()}})
        print(
            f"epoch {epoch:3d} loss {tot:8.2f} val AUROC {v['auroc']:.4f} Dice(any) {v['dice_any']:.4f} "
            f"({time.time() - t0:.0f}s)",
            flush=True,
        )
        if score > best_score:
            best_score, best = score, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
            torch.save(best, OUT / "cxr_lesion_v1.pt")
    (OUT / "cxr_lesion_train_log.json").write_text(
        json.dumps({"args": vars(args), "best_val_score": best_score, "epochs": log}, indent=1)
    )
    lock_path = OUT.parent / "weights.lock.json"  # tamper/corruption check (manage.py verify-weights)
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    lock["medvision/cxr_lesion_v1.pt"] = hashlib.sha256((OUT / "cxr_lesion_v1.pt").read_bytes()).hexdigest()
    lock_path.write_text(json.dumps(dict(sorted(lock.items())), indent=2))
    print("saved", OUT / "cxr_lesion_v1.pt", "best val score", round(best_score, 4))


if __name__ == "__main__":
    main()
