"""Train the MedVision single-image brain MRI tumour model (see app/ai/mri_tumor_2d.py).

Data: data/datasets/brain_mri_2d_cache.npz (prepare_brain_mri_2d.py); TRAIN split only. Model selection
(epoch) on the VALIDATION split by mean of tumour-presence balanced accuracy and Dice; the TEST split is
untouched here (evaluate_brain_mri_2d.py).

Loss: cross-entropy (4 classes, class-balanced) + BCE + soft Dice on the tumour mask.
Augmentation: flips, rotation, scaling, gamma / contrast / brightness, blur, noise, JPEG compression - the
user's images arrive as JPEGs/PNGs of variable quality.

Usage: cd scripts && PYTHONPATH=../backend:. ../backend/.venv/bin/python train_brain_mri_2d.py
Writes data/models/medvision/brain_mri_2d_v1.pt and brain_mri_2d_train_log.json.
"""

from __future__ import annotations

import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.ai import mri_tumor_2d as mt
from eval_common import DATASETS, ROOT

DEVICE = "cuda"
OUT = ROOT / "data" / "models" / "medvision"
EPOCHS = 30
BATCH = 16
SEED = 2026


def load() -> dict:
    z = np.load(DATASETS / "brain_mri_2d_cache.npz")
    d = {k: z[k] for k in z.files}
    d["mask"] = np.unpackbits(d["mask"], axis=-1)[..., : mt.SIZE].astype(bool)
    return d


def augment(img: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.2:
        img, mask = img[::-1], mask[::-1]
    ang, sc = rng.uniform(-20, 20), rng.uniform(0.85, 1.15)
    tx, ty = rng.uniform(-0.06, 0.06, 2) * mt.SIZE
    m = cv2.getRotationMatrix2D((mt.SIZE / 2, mt.SIZE / 2), ang, sc)
    m[:, 2] += (tx, ty)
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (mt.SIZE, mt.SIZE), flags=cv2.INTER_LINEAR)
    mask = (
        cv2.warpAffine(
            np.ascontiguousarray(mask).astype(np.uint8), m, (mt.SIZE, mt.SIZE), flags=cv2.INTER_NEAREST
        )
        > 0
    )
    x = img.astype(np.float32) / 255
    x = np.clip(x ** rng.uniform(0.7, 1.4) * rng.uniform(0.85, 1.15) + rng.uniform(-0.08, 0.08), 0, 1)
    if rng.random() < 0.3:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:
        x = np.clip(x + rng.normal(0, rng.uniform(0.01, 0.04), x.shape), 0, 1)
    x8 = (x * 255).astype(np.uint8)
    if rng.random() < 0.4:
        _, enc = cv2.imencode(".jpg", x8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])
        x8 = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return x8, mask


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    has = target.sum((1, 2, 3)) > 0
    d = 1 - (2 * inter + 1) / (den + 1)
    return d[has].mean() if has.any() else logits.sum() * 0


@torch.no_grad()
def predict(net: mt.TumourNet, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs, maps = [], []
    for s in range(0, len(images), 32):
        p, m = mt.predict_batch(net, images[s : s + 32], DEVICE)
        probs.append(p)
        maps.append(m.astype(np.float16))
    return np.concatenate(probs), np.concatenate(maps)


def val_score(probs: np.ndarray, maps: np.ndarray, cls: np.ndarray, masks: np.ndarray) -> dict:
    tum = 1 - probs[:, 0]
    y = cls > 0
    pred = tum >= 0.5
    bal = 0.5 * (pred[y].mean() + (~pred[~y]).mean())
    pm = maps[y] >= 0.5
    gt = masks[y]
    dice = float(2 * (pm & gt).sum() / max(pm.sum() + gt.sum(), 1))
    typed = y & (np.argmax(probs[:, 1:], 1) + 1 == cls)
    return {
        "balanced_accuracy": round(float(bal), 4),
        "pooled_dice": round(dice, 4),
        "type_accuracy": round(float(typed.sum() / max(y.sum(), 1)), 4),
    }


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    d = load()
    tr = np.where(d["split"] == "train")[0]
    va = np.where(d["split"] == "val")[0]
    print(f"train {len(tr)} val {len(va)}", flush=True)
    counts = np.bincount(d["cls"][tr], minlength=4).astype(np.float32)
    cw = torch.tensor(counts.sum() / (4 * counts), device=DEVICE)
    net = mt.TumourNet(pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = EPOCHS * (len(tr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best, log = -1.0, []
    for ep in range(EPOCHS):
        net.train()
        t0 = time.time()
        order = rng.permutation(tr)
        tot = 0.0
        for b in range(len(tr) // BATCH):
            idx = order[b * BATCH : (b + 1) * BATCH]
            xs, ms = zip(*(augment(d["image"][i], d["mask"][i], rng) for i in idx), strict=True)
            x = mt.to_tensor(np.stack(xs)).to(DEVICE)
            m = torch.from_numpy(np.stack(ms)).float()[:, None].to(DEVICE)
            c = torch.from_numpy(d["cls"][idx].astype(np.int64)).to(DEVICE)
            with torch.autocast("cuda"):
                logits, seg = net(x)
                loss = (
                    F.cross_entropy(logits.float(), c, weight=cw)
                    + F.binary_cross_entropy_with_logits(seg.float(), m)
                    + dice_loss(seg.float(), m)
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        net.eval()
        probs, maps = predict(net, d["image"][va])
        v = val_score(probs, maps.astype(np.float32), d["cls"][va], d["mask"][va])
        score = (v["balanced_accuracy"] + v["pooled_dice"]) / 2
        log.append(
            {
                "epoch": ep + 1,
                "loss": round(tot / (len(tr) // BATCH), 4),
                **v,
                "seconds": round(time.time() - t0, 1),
            }
        )
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best = score
            torch.save(net.state_dict(), OUT / "brain_mri_2d_v1.pt")
    (OUT / "brain_mri_2d_train_log.json").write_text(
        json.dumps({"epochs": log, "best_val_score": best}, indent=1)
    )


if __name__ == "__main__":
    main()
