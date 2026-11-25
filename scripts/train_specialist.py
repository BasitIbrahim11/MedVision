"""Train, select and evaluate a MedVision specialist model (see backend/app/ai/specialist.py).

Protocol (identical for every task in specialist_data.TASKS)
* Data come from the task's adapter as group-separated train / validation / test splits (patient, slide or lesion
  groups where the dataset provides them; the adapter documents what it could and could not separate).
* Train on TRAIN only. The epoch, the softmax temperature (NLL on validation), the abstention threshold (largest
  top-probability cut-off keeping >= 90 % of validation images decided), segmentation pixel thresholds and
  detection score thresholds (max F1 per class) are all chosen on VALIDATION only.
* The TEST split (and any external test set) is evaluated once, after selection, with the deployed inference code.

Writes data/models/medvision/<task>.json + .pt (deployed configuration) and data/evaluations/<task>.json.
Usage: PYTHONPATH=backend backend/.venv/bin/python scripts/train_specialist.py <task> [--epochs N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import specialist_data as sd  # noqa: E402

from app.ai import specialist as sp  # noqa: E402
from eval_common import ROOT, bootstrap_ci, write_result  # noqa: E402

DEVICE = "cuda"
OUT = ROOT / "data" / "models" / "medvision"
COVERAGE = 0.90  # share of validation images that must stay decided when the abstention threshold is chosen


# ----------------------------------------------------------------------------------------------- augmentation


def _color(img: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    x = img.astype(np.float32)
    x = x * rng.uniform(1 - 0.25 * strength, 1 + 0.25 * strength) + rng.uniform(-20, 20) * strength
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * rng.uniform(1 - 0.3 * strength, 1 + 0.3 * strength) + mean
    if strength > 0.5:  # stain / white-balance variation (per-channel gain)
        x = x * rng.uniform(1 - 0.12 * strength, 1 + 0.12 * strength, (1, 1, 3))
    return np.clip(x, 0, 255).astype(np.uint8)


def _warp(mask: np.ndarray, m: np.ndarray, s: int) -> np.ndarray:
    """Nearest-neighbour warp of an (S, S) or (S, S, C) mask (cv2 warps at most 4 channels at once)."""
    if mask.ndim == 2 or mask.shape[2] <= 4:
        return cv2.warpAffine(
            np.ascontiguousarray(mask), m, (s, s), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT
        )
    return np.stack([_warp(mask[..., c], m, s) for c in range(mask.shape[2])], -1)


def augment(img: np.ndarray, mask: np.ndarray | None, preset: str, rng: np.random.Generator):
    """Geometric + photometric augmentation on a fitted (S, S, 3) image (and its (S, S) or (C, S, S) mask)."""
    s = img.shape[0]
    multi = mask is not None and mask.ndim == 3
    if multi:
        mask = mask.transpose(1, 2, 0)
    rot90 = preset in ("micro", "histo", "derm")
    pet = preset == "pet"  # channels are neighbouring slices: geometry and a global gain only, no colour/JPEG
    if preset != "cxr" and rng.random() < 0.5:  # chest films are never mirrored (laterality matters)
        img, mask = img[:, ::-1], None if mask is None else mask[:, ::-1]
    if preset not in ("gray", "cxr", "pet") and rng.random() < 0.5:
        img, mask = img[::-1], None if mask is None else mask[::-1]
    if rot90:
        k = int(rng.integers(4))
        img, mask = np.rot90(img, k), None if mask is None else np.rot90(mask, k)
    ang = rng.uniform(-10, 10) if preset in ("gray", "cxr", "pet") else rng.uniform(-25, 25)
    sc = rng.uniform(0.85, 1.2) if preset != "histo" else rng.uniform(0.8, 1.25)
    m = cv2.getRotationMatrix2D((s / 2, s / 2), ang, sc)
    m[:, 2] += rng.uniform(-0.06, 0.06, 2) * s
    img = cv2.warpAffine(
        np.ascontiguousarray(img), m, (s, s), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )
    if mask is not None:
        mask = _warp(np.ascontiguousarray(mask).astype(np.uint8), m, s)
    if pet:
        gain = rng.uniform(0.9, 1.1)  # reference-uptake uncertainty: one gain for all three slices
        img = np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if mask is not None and multi:
            mask = mask.reshape(s, s, -1).transpose(2, 0, 1)
        return np.ascontiguousarray(img), None if mask is None else np.ascontiguousarray(mask)
    img = _color(
        img, rng, {"micro": 1.0, "histo": 1.0, "derm": 0.8, "endo": 0.6, "gray": 0.5, "cxr": 0.4}[preset]
    )
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    if preset == "gray" and rng.random() < 0.3:  # speckle-like multiplicative noise (OCT / ultrasound)
        img = np.clip(img * rng.normal(1, 0.08, img.shape[:2])[..., None], 0, 255).astype(np.uint8)
    if rng.random() < 0.3:  # user uploads are often JPEG re-encodes
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))])
        img = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED) if ok else img
    if multi:
        mask = mask.reshape(s, s, -1).transpose(2, 0, 1)
    return np.ascontiguousarray(img), None if mask is None else np.ascontiguousarray(mask)


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(
        self, x: np.ndarray, y: np.ndarray, preset: str | None, masks: np.ndarray | None = None
    ) -> None:
        self.x, self.y, self.preset, self.masks = x, y, preset, masks

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        rng = np.random.default_rng()
        img = self.x[i]
        mask = None if self.masks is None else self.masks[i]
        if self.preset:
            img, mask = augment(img, mask, self.preset, rng)
        out = [torch.from_numpy(img), torch.tensor(self.y[i])]
        if mask is not None:
            out.append(torch.from_numpy(mask.astype(np.float32)))
        return out


def _loader(ds, batch: int, shuffle: bool, sampler=None):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=shuffle and sampler is None, sampler=sampler, num_workers=6,
        drop_last=shuffle, persistent_workers=False, pin_memory=True,
    )  # fmt: skip


# ----------------------------------------------------------------------------------------------- metrics


def classification_metrics(y: np.ndarray, p: np.ndarray, classes: list[str], negatives: list[str]) -> dict:
    pred = p.argmax(1)
    out: dict = {"n": int(len(y)), "accuracy": round(float((pred == y).mean()), 4)}
    per = {}
    for k, c in enumerate(classes):
        t, q = y == k, pred == k
        tp, fn, fp, tn = int((t & q).sum()), int((t & ~q).sum()), int((~t & q).sum()), int((~t & ~q).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        per[c] = {
            "n_pos": tp + fn,
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "recall": round(sens, 4),
            "f1": round(2 * prec * sens / max(prec + sens, 1e-9), 4),
            "false_positive_rate": round(1 - spec, 4),
            "false_negative_rate": round(1 - sens, 4),
            "auroc": round(float(roc_auc_score(t, p[:, k])), 4) if 0 < t.sum() < len(t) else None,
        }
    out["per_class"] = per
    present = [c for c in classes if per[c]["n_pos"]]
    out["balanced_accuracy"] = round(float(np.mean([per[c]["sensitivity"] for c in present])), 4)
    out["macro_f1"] = round(float(np.mean([per[c]["f1"] for c in present])), 4)
    aucs = [per[c]["auroc"] for c in present if per[c]["auroc"] is not None]
    out["macro_auroc"] = round(float(np.mean(aucs)), 4) if aucs else None
    out["confusion_matrix"] = {
        "labels": classes,
        "rows_true_cols_pred": confusion_matrix(y, pred, labels=range(len(classes))).tolist(),
    }
    hit = (pred == y).astype(float)
    out["accuracy_ci95"] = bootstrap_ci(hit)
    if negatives:  # abnormal (any non-negative class) vs normal
        neg = [classes.index(c) for c in negatives]
        ty = ~np.isin(y, neg)
        score = 1 - p[:, neg].sum(1)
        tq = ~np.isin(pred, neg)
        tp, fn = int((ty & tq).sum()), int((ty & ~tq).sum())
        fp, tn = int((~ty & tq).sum()), int((~ty & ~tq).sum())
        sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        prec = tp / max(tp + fp, 1)
        out["abnormal_vs_normal"] = {
            "n_abnormal": tp + fn,
            "n_normal": tn + fp,
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "precision": round(prec, 4),
            "f1": round(2 * prec * sens / max(prec + sens, 1e-9), 4),
            "auroc": round(float(roc_auc_score(ty, score)), 4) if 0 < ty.sum() < len(ty) else None,
            "false_positive_rate": round(1 - spec, 4),
            "false_negative_rate": round(1 - sens, 4),
        }
    return out


def abstention(p: np.ndarray, y: np.ndarray, thr: float) -> dict:
    top = p.max(1)
    keep = top >= thr
    return {
        "threshold": round(thr, 3),
        "coverage": round(float(keep.mean()), 4),
        "accuracy_when_decided": round(float((p.argmax(1)[keep] == y[keep]).mean()), 4)
        if keep.any()
        else None,
    }


def choose_abstain(p: np.ndarray, y: np.ndarray) -> float:
    """Largest top-probability cut-off (0.05 grid) that keeps >= COVERAGE of validation images decided."""
    best = 0.0
    for t in np.arange(0.0, 1.0, 0.05):
        if (p.max(1) >= t).mean() >= COVERAGE:
            best = float(t)
    return round(best, 2)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lt, yt = torch.tensor(logits), torch.tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lt / log_t.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return round(float(log_t.exp()), 4)


# ----------------------------------------------------------------------------------------------- classify


@torch.no_grad()
def logits_of(net, x: np.ndarray, cfg: dict) -> np.ndarray:
    """Raw logits with the deployed TTA (temperature 1); used to fit the temperature."""
    inp = cfg["input"]
    out = []
    for s in range(0, len(x), 128):
        t = sp.to_tensor(x[s : s + 128], inp["mean"], inp["std"]).to(DEVICE)
        views = [t] + ([torch.flip(t, dims=[3])] if "hflip" in cfg.get("tta", []) else [])
        views += [torch.flip(t, dims=[2])] if "vflip" in cfg.get("tta", []) else []
        with torch.autocast("cuda"):
            out.append(torch.stack([net(v).float() for v in views]).mean(0).cpu().numpy())
    return np.concatenate(out)


def probs_of(net, x: np.ndarray, cfg: dict) -> np.ndarray:
    return np.concatenate(
        [sp.classify_batch(net, x[s : s + 128], cfg, DEVICE) for s in range(0, len(x), 128)]
    )


def train_classifier(task: sd.Task, data: dict, cfg: dict, epochs: int) -> tuple[torch.nn.Module, list]:
    xtr, ytr = data["train"]["x"], data["train"]["y"]
    net = sp.build(cfg, pretrained=True).to(DEVICE)
    counts = np.bincount(ytr, minlength=len(task.classes)).astype(float)
    w = torch.tensor((counts.max() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=task.lr, weight_decay=0.05)
    steps = epochs * (len(xtr) // task.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, task.lr, total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    dl = _loader(ArrayDataset(xtr, ytr, task.augment), task.batch, True)
    inp = cfg["input"]
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for xb, yb in dl:
            x = sp.to_tensor(xb.numpy(), inp["mean"], inp["std"]).to(DEVICE, non_blocking=True)
            with torch.autocast("cuda"):
                loss = F.cross_entropy(net(x).float(), yb.to(DEVICE), weight=w, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        net.eval()
        pv = probs_of(net, data["val"]["x"], {**cfg, "temperature": 1.0})
        m = classification_metrics(data["val"]["y"], pv, task.classes, task.negatives)
        score = m["macro_auroc"] if task.select == "macro_auroc" else m["balanced_accuracy"]
        log.append({"epoch": ep + 1, "loss": round(tot / max(len(dl), 1), 4), "val_" + task.select: score,
                    "val_balanced_accuracy": m["balanced_accuracy"], "seconds": round(time.time() - t0, 1)})  # fmt: skip
        print(json.dumps(log[-1]), flush=True)
        if score is not None and score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.eval(), log


def group_eval(task: sd.Task, data: dict, cfg: dict, net, result: dict) -> None:
    """Group-level reporting (task.groups): group probability = sum of its classes; the group abstention threshold is
    chosen on validation with the same coverage rule; group metrics are measured on every test split."""
    names = list(task.groups)
    idx = [[task.classes.index(c) for c in task.groups[g]] for g in names]

    def to_groups(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gp = np.stack([p[:, i].sum(1) for i in idx], 1)
        gy = np.array([next(k for k, i in enumerate(idx) if v in i) for v in y])
        return gp, gy

    gp, gy = to_groups(probs_of(net, data["val"]["x"], cfg), data["val"]["y"])
    cfg["groups"] = task.groups
    cfg["report_level"] = "group"
    cfg["group_decision"] = {"abstain_below": choose_abstain(gp, gy)}
    negatives = [g for g in names if all(c in task.negatives for c in task.groups[g])]
    result["validation_groups"] = classification_metrics(gy, gp, names, negatives)
    for name, d in {"test": data["test"], **data.get("external", {})}.items():
        tp, ty = to_groups(probs_of(net, d["x"], cfg), d["y"])
        m = classification_metrics(ty, tp, names, negatives)
        m["abstention"] = abstention(tp, ty, cfg["group_decision"]["abstain_below"])
        result[f"{name}_groups"] = m


def run_classify(task: sd.Task, data: dict, cfg: dict, epochs: int) -> tuple[dict, dict, torch.nn.Module]:
    net, log = train_classifier(task, data, cfg, epochs)
    cfg["temperature"] = fit_temperature(logits_of(net, data["val"]["x"], cfg), data["val"]["y"])
    pv = probs_of(net, data["val"]["x"], cfg)
    cfg["decision"] = {"abstain_below": choose_abstain(pv, data["val"]["y"])}
    result = {
        "validation": classification_metrics(data["val"]["y"], pv, task.classes, task.negatives),
        "train_log": log,
    }
    tests = {"test": data["test"], **data.get("external", {})}
    for name, d in tests.items():
        p = probs_of(net, d["x"], cfg)
        m = classification_metrics(d["y"], p, task.classes, task.negatives)
        m["abstention"] = abstention(p, d["y"], cfg["decision"]["abstain_below"])
        result[name] = m
    if task.groups:
        group_eval(task, data, cfg, net, result)
    return cfg, result, net


# ----------------------------------------------------------------------------------------------- segment


def _dice_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    inter, s, u = (pred & gt).sum(), pred.sum() + gt.sum(), (pred | gt).sum()
    return (2 * inter / s if s else 1.0), (inter / u if u else 1.0)


def seg_probs(net, x: np.ndarray, cfg: dict) -> np.ndarray:
    """(N, C, S, S) probabilities."""
    return np.concatenate([sp.segment_batch(net, x[s : s + 32], cfg, DEVICE) for s in range(0, len(x), 32)])


def _channels(mask: np.ndarray) -> np.ndarray:
    return mask[:, None] if mask.ndim == 3 else mask  # (N, S, S) -> (N, 1, S, S)


def seg_metrics(p: np.ndarray, gt: np.ndarray, thr: float) -> dict:
    """One class: p, gt (N, S, S). Dice/IoU over all images, plus lesion-level detection and false regions."""
    d, j = zip(*[_dice_iou(pi >= thr, gi > 0) for pi, gi in zip(p, gt, strict=True)], strict=True)
    has = np.array([g.any() for g in gt])
    detected = np.array([((pi >= thr) & (gi > 0)).any() for pi, gi in zip(p, gt, strict=True)])
    empty_fp = np.array([(pi >= thr).any() for pi, gi in zip(p, gt, strict=True)])[~has]
    dpos = np.array(d)[has]
    return {
        "n": int(len(gt)),
        "n_with_lesion": int(has.sum()),
        "dice_mean": round(float(np.mean(d)), 4),
        "dice_ci95": bootstrap_ci(np.array(d)),
        "dice_mean_on_lesion_images": round(float(dpos.mean()), 4) if has.any() else None,
        "iou_mean": round(float(np.mean(j)), 4),
        "lesion_detected_rate": round(float(detected[has].mean()), 4) if has.any() else None,
        "false_region_rate_on_lesion_free_images": round(float(empty_fp.mean()), 4) if (~has).any() else None,
    }


def seg_report(p: np.ndarray, gt: np.ndarray, classes: list[str], thr: dict[str, float]) -> dict:
    gt = _channels(gt)
    if len(classes) == 1:
        return seg_metrics(p[:, 0], gt[:, 0], thr[classes[0]])
    per = {c: seg_metrics(p[:, k], gt[:, k], thr[c]) for k, c in enumerate(classes)}
    dices = [
        v["dice_mean_on_lesion_images"] for v in per.values() if v["dice_mean_on_lesion_images"] is not None
    ]
    found = [v["lesion_detected_rate"] for v in per.values() if v["lesion_detected_rate"] is not None]
    return {"n": int(len(gt)), "per_class": per, "dice_mean": round(float(np.mean(dices)), 4), "iou_mean": None,
            "lesion_detected_rate": round(float(np.mean(found)), 4)}  # fmt: skip


def _select_score(p: np.ndarray, gt: np.ndarray, classes: list[str]) -> float:
    """Epoch selection: Dice over all images for one class; mean Dice on lesion images for several classes."""
    gt = _channels(gt)
    if len(classes) == 1:
        return seg_metrics(p[:, 0], gt[:, 0], 0.5)["dice_mean"]
    return float(
        np.mean(
            [
                seg_metrics(p[:, k], gt[:, k], 0.5)["dice_mean_on_lesion_images"] or 0
                for k in range(len(classes))
            ]
        )
    )


def run_segment(task: sd.Task, data: dict, cfg: dict, epochs: int) -> tuple[dict, dict, torch.nn.Module]:
    xtr, mtr = data["train"]["x"], data["train"]["mask"]
    net = sp.build(cfg, pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=task.lr, weight_decay=0.01)
    steps = epochs * (len(xtr) // task.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, task.lr, total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    dl = _loader(ArrayDataset(xtr, np.zeros(len(xtr), np.int64), task.augment, masks=mtr), task.batch, True)
    inp = cfg["input"]
    best, best_state, log = -1.0, None, []
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for xb, _, mb in dl:
            x = sp.to_tensor(xb.numpy(), inp["mean"], inp["std"]).to(DEVICE, non_blocking=True)
            m = (mb > 0).float().to(DEVICE)
            m = m[:, None] if m.ndim == 3 else m
            with torch.autocast("cuda"):
                logit = net(x).float()
            prob = torch.sigmoid(logit)
            inter = (prob * m).sum((2, 3))
            dice = 1 - (2 * inter + 1) / (prob.sum((2, 3)) + m.sum((2, 3)) + 1)  # per image and class
            loss = F.binary_cross_entropy_with_logits(logit, m) + dice.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
        net.eval()
        score = _select_score(seg_probs(net, data["val"]["x"], cfg), data["val"]["mask"], task.classes)
        log.append({"epoch": ep + 1, "loss": round(tot / max(len(dl), 1), 4), "val_dice": round(score, 4), "seconds": round(time.time() - t0, 1)})  # fmt: skip
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    pv, gv = seg_probs(net, data["val"]["x"], cfg), _channels(data["val"]["mask"])
    grid = [round(t, 2) for t in np.arange(0.3, 0.75, 0.05)]
    key = "dice_mean" if len(task.classes) == 1 else "dice_mean_on_lesion_images"
    thr = {
        c: max(grid, key=lambda t, k=k: seg_metrics(pv[:, k], gv[:, k], t)[key] or 0)
        for k, c in enumerate(task.classes)
    }
    cfg["pixel_threshold"] = thr[task.classes[0]] if len(task.classes) == 1 else thr
    cfg["min_region_fraction"] = task.min_region_fraction
    result = {"validation": seg_report(pv, data["val"]["mask"], task.classes, thr), "train_log": log}
    for name, d in {"test": data["test"], **data.get("external", {})}.items():
        result[name] = seg_report(seg_probs(net, d["x"], cfg), d["mask"], task.classes, thr)
    return cfg, result, net


# ----------------------------------------------------------------------------------------------- detect


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _match(pred: dict, gt: dict, k: int, thr: float) -> tuple[list[tuple[float, bool]], int]:
    """Greedy IoU>=0.5 matching of class-k predictions (score >= thr) to class-k ground truth."""
    pm = (pred["labels"] == k) & (pred["scores"] >= thr)
    pb, ps = pred["boxes"][pm], pred["scores"][pm]
    gb = gt["boxes"][gt["labels"] == k]
    order = np.argsort(-ps)
    iou = _iou_matrix(pb[order], gb)
    used, out = set(), []
    for i in range(len(order)):
        j = int(np.argmax(iou[i])) if iou.shape[1] else -1
        ok = j >= 0 and iou[i, j] >= 0.5 and j not in used
        if ok:
            used.add(j)
        out.append((float(ps[order[i]]), ok))
    return out, len(gb)


def ap50(preds: list[dict], gts: list[dict], k: int) -> float | None:
    hits, n_gt = [], 0
    for p, g in zip(preds, gts, strict=True):
        h, n = _match(p, g, k, 0.0)
        hits += h
        n_gt += n
    if not n_gt:
        return None
    hits.sort(key=lambda t: -t[0])
    tp = np.cumsum([h for _, h in hits])
    prec, rec = tp / np.arange(1, len(hits) + 1), tp / n_gt
    mrec, mpre = np.concatenate([[0], rec, [1]]), np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return round(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), 4)


def det_metrics(preds: list[dict], gts: list[dict], classes: list[str], thresholds: dict[str, float]) -> dict:
    out = {"n_images": len(gts), "per_class": {}}
    for k, c in enumerate(classes):
        thr = thresholds[c]
        tp = fp = n_gt = 0
        count_err = []
        for p, g in zip(preds, gts, strict=True):
            h, n = _match(p, g, k, thr)
            tp += sum(ok for _, ok in h)
            fp += sum(not ok for _, ok in h)
            n_gt += n
            count_err.append(abs(len(h) - n))
        prec, rec = tp / max(tp + fp, 1), tp / max(n_gt, 1)
        out["per_class"][c] = {
            "n_objects": n_gt,
            "ap50": ap50(preds, gts, k),
            "score_threshold": thr,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
            "count_mae_per_image": round(float(np.mean(count_err)), 3),
            "mean_objects_per_image": round(n_gt / max(len(gts), 1), 2),
        }
    aps = [v["ap50"] for v in out["per_class"].values() if v["ap50"] is not None]
    out["map50"] = round(float(np.mean(aps)), 4) if aps else None
    return out


def image_level(
    preds: list[dict], gts: list[dict], positive: list[int], thresholds: dict, classes: list[str]
) -> dict:
    """Image-level detection of any positive-class object (e.g. 'parasite-infected cell present')."""
    y = np.array([np.isin(g["labels"], positive).any() for g in gts])
    q = np.array(
        [any(lab in positive and s >= thresholds[classes[lab]] for lab, s in zip(p["labels"], p["scores"], strict=True)) for p in preds]
    )  # fmt: skip
    tp, fn, fp, tn = (y & q).sum(), (y & ~q).sum(), (~y & q).sum(), (~y & ~q).sum()
    return {
        "n_positive_images": int(y.sum()),
        "n_negative_images": int((~y).sum()),
        "sensitivity": round(float(tp / max(tp + fn, 1)), 4),
        "specificity": round(float(tn / max(tn + fp, 1)), 4) if (~y).any() else None,
    }


class DetDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], train: bool) -> None:
        self.items, self.train = items, train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        img = sp.to_rgb8(sd.read_rgb(it["path"]))
        boxes, labels = it["boxes"].copy().astype(np.float32), it["labels"].copy()
        if self.train:
            rng = np.random.default_rng()
            h, w = img.shape[:2]
            if rng.random() < 0.5:
                img = img[:, ::-1]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            if rng.random() < 0.5:
                img = img[::-1]
                boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
            img = _color(np.ascontiguousarray(img), rng, 0.8)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255)
        return t, {"boxes": torch.from_numpy(boxes), "labels": torch.from_numpy(labels.astype(np.int64) + 1)}


@torch.no_grad()
def det_predict(net, items: list[dict]) -> list[dict]:
    out = []
    for s in range(0, len(items), 4):
        imgs = [sp.to_rgb8(sd.read_rgb(it["path"])) for it in items[s : s + 4]]
        out += sp.detect_batch(net, imgs, DEVICE)
    return out


def run_detect(task: sd.Task, data: dict, cfg: dict, epochs: int) -> tuple[dict, dict, torch.nn.Module]:
    net = sp.build(cfg, pretrained=True).to(DEVICE)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=task.lr, momentum=0.9, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(
        DetDataset(data["train"]["items"], True), batch_size=task.batch, shuffle=True, num_workers=6,
        collate_fn=lambda b: tuple(zip(*b, strict=True)),
    )  # fmt: skip
    steps = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, task.lr, total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best, best_state, log = -1.0, None, []
    half = {c: 0.5 for c in task.classes}
    for ep in range(epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for xs, ts in dl:
            xs = [x.to(DEVICE) for x in xs]
            ts = [{k: v.to(DEVICE) for k, v in t.items()} for t in ts]
            with torch.autocast("cuda"):
                loss = sum(net(xs, ts).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss)
        net.eval()
        mv = det_metrics(det_predict(net, data["val"]["items"]), data["val"]["items"], task.classes, half)
        log.append({"epoch": ep + 1, "loss": round(tot / max(len(dl), 1), 4), "val_map50": mv["map50"],
                    "seconds": round(time.time() - t0, 1)})  # fmt: skip
        print(json.dumps(log[-1]), flush=True)
        if (mv["map50"] or 0) > best:
            best, best_state = (
                mv["map50"] or 0,
                {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            )
    net.load_state_dict(best_state)
    net.eval()
    pv = det_predict(net, data["val"]["items"])
    thresholds = _per_class_thresholds(
        pv, data["val"]["items"], task.classes
    )  # max F1 per class on validation
    cfg["score_thresholds"] = thresholds
    result = {"validation": det_metrics(pv, data["val"]["items"], task.classes, thresholds), "train_log": log}
    pos = [task.classes.index(c) for c in task.positive_classes]
    for name, d in {"test": data["test"], **data.get("external", {})}.items():
        pt = det_predict(net, d["items"])
        result[name] = det_metrics(pt, d["items"], task.classes, thresholds)
        if pos:
            result[name]["image_level_positive"] = image_level(pt, d["items"], pos, thresholds, task.classes)
    return cfg, result, net


def _per_class_thresholds(preds: list[dict], gts: list[dict], classes: list[str]) -> dict[str, float]:
    grid = [round(t, 2) for t in np.arange(0.2, 0.95, 0.05)]
    out = {}
    for c in classes:
        f1 = {
            t: det_metrics(preds, gts, classes, {**{x: 0.5 for x in classes}, c: t})["per_class"][c]["f1"]
            for t in grid
        }
        out[c] = max(f1, key=f1.get)
    return out


# ----------------------------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=sorted(sd.TASKS))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument(
        "--groups-only", action="store_true", help="add group-level reporting to an already trained model"
    )
    ap.add_argument(
        "--external-only", action="store_true", help="evaluate an already trained model on its external sets"
    )
    args = ap.parse_args()
    task = sd.TASKS[args.task]
    if args.groups_only:
        return add_groups(task)
    if args.external_only:
        return add_external(task)
    torch.manual_seed(2026)
    np.random.seed(2026)
    t0 = time.time()
    data = task.prepare()
    data["external"] = {**data.get("external", {}), **{k: load() for k, load in task.external.items()}}
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    cfg = {
        "id": task.model_id,
        "name": task.name,
        "version": task.version,
        "kind": task.kind,
        "arch": {"backbone": task.backbone, **task.arch},
        "input": {"size": task.size, "resize": task.resize, "mean": list(mean), "std": list(std)},
        "classes": task.classes,
        "tta": task.tta,
        "vram_mb": task.vram_mb,
    }
    epochs = args.epochs or task.epochs
    runner = {"classify": run_classify, "segment": run_segment, "detect": run_detect}[task.kind]
    cfg, result, net = runner(task, data, cfg, epochs)
    for k in ("test", *data.get("external", {})):
        print(
            k,
            json.dumps({kk: v for kk, v in result[k].items() if kk not in ("per_class", "confusion_matrix")}),
        )
    splits = ("test", *data.get("external", {}))
    cfg["validation"] = {k: _summary(task, result[k]) for k in splits}
    cfg["validation"] |= {
        f"{k}_groups": _summary(task, result[f"{k}_groups"]) for k in splits if f"{k}_groups" in result
    }
    cfg["evaluation_file"] = f"{task.name}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), OUT / f"{task.name}.pt")
    (OUT / f"{task.name}.json").write_text(json.dumps(cfg, indent=2))
    write_result(
        f"{task.name}.json",
        {
            "model_id": task.model_id,
            "task": task.description,
            "dataset": data["provenance"],
            "split": data["split_note"],
            "n": {k: _size(data[k]) for k in ("train", "val", "test")}
            | {f"external:{k}": _size(v) for k, v in data.get("external", {}).items()},
            "protocol": __doc__.split("Protocol")[1].split("Writes")[0].strip(),
            "deployed_config": {k: cfg[k] for k in ("temperature", "decision", "pixel_threshold", "score_thresholds") if k in cfg},
            "metrics": result,
            "training_minutes": round((time.time() - t0) / 60, 1),
        },
    )  # fmt: skip


def add_groups(task: sd.Task) -> None:
    """Group-level reporting for a trained model (inference only): updates its config and evaluation record."""
    data = task.prepare()
    cfg = json.loads((OUT / f"{task.name}.json").read_text())
    net = sp.build(cfg).to(DEVICE)
    net.load_state_dict(torch.load(OUT / f"{task.name}.pt", map_location="cpu", weights_only=True))
    net.eval()
    result: dict = {}
    group_eval(task, data, cfg, net, result)
    splits = ("test", *data.get("external", {}))
    cfg["validation"] |= {f"{k}_groups": _summary(task, result[f"{k}_groups"]) for k in splits}
    (OUT / f"{task.name}.json").write_text(json.dumps(cfg, indent=2))
    ev_path = ROOT / "data" / "evaluations" / f"{task.name}.json"
    ev = json.loads(ev_path.read_text())
    ev["metrics"] |= result
    ev["deployed_config"]["group_decision"] = cfg["group_decision"]
    ev["group_reporting"] = (
        f"Reported at group level {list(task.groups)} (group probability = sum of member classes); the group abstention "
        "threshold was chosen on validation data only (same coverage rule) and the test split evaluated once."
    )
    ev_path.write_text(json.dumps(ev, indent=2))
    print(
        "test groups",
        json.dumps(
            {k: v for k, v in result["test_groups"].items() if k not in ("per_class", "confusion_matrix")}
        ),
    )


def add_external(task: sd.Task) -> None:
    """Evaluate a trained classifier on the task's external sets (inference only; nothing is fitted on them)."""
    cfg = json.loads((OUT / f"{task.name}.json").read_text())
    net = sp.build(cfg).to(DEVICE)
    net.load_state_dict(torch.load(OUT / f"{task.name}.pt", map_location="cpu", weights_only=True))
    net.eval()
    ev_path = ROOT / "data" / "evaluations" / f"{task.name}.json"
    ev = json.loads(ev_path.read_text())
    for name, load in task.external.items():
        d = load()
        p = probs_of(net, d["x"], cfg)
        m = classification_metrics(d["y"], p, task.classes, task.negatives)
        m["abstention"] = abstention(p, d["y"], cfg["decision"]["abstain_below"])
        ev["metrics"][name] = m
        ev["n"][f"external:{name}"] = int(len(d["y"]))
        cfg["validation"][name] = _summary(task, m)
        print(name, json.dumps({k: v for k, v in m.items() if k not in ("per_class", "confusion_matrix")}))
    (OUT / f"{task.name}.json").write_text(json.dumps(cfg, indent=2))
    ev_path.write_text(json.dumps(ev, indent=2))


def _size(d: dict) -> int:
    return len(d.get("y", d.get("items", d.get("x", []))))


def _summary(task: sd.Task, m: dict) -> dict:
    """The few numbers the clinical interface quotes (full metrics stay in the evaluation file)."""
    if task.kind == "classify":
        s = {"n": m["n"], "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
             "macro_auroc": m["macro_auroc"], "per_class": {c: {k: v[k] for k in ("n_pos", "sensitivity", "specificity", "precision", "f1", "auroc")} for c, v in m["per_class"].items()}}  # fmt: skip
        if "abnormal_vs_normal" in m:
            s["abnormal_vs_normal"] = m["abnormal_vs_normal"]
        if "abstention" in m:
            s["abstention"] = m["abstention"]
        return s
    if task.kind == "segment":
        s = {k: m[k] for k in ("n", "dice_mean", "iou_mean", "lesion_detected_rate")}
        if "per_class" in m:
            keep = (
                "n_with_lesion",
                "dice_mean_on_lesion_images",
                "lesion_detected_rate",
                "false_region_rate_on_lesion_free_images",
            )
            s["per_class"] = {c: {k: v[k] for k in keep} for c, v in m["per_class"].items()}
        return s
    return {"n_images": m["n_images"], "map50": m["map50"], "per_class": m["per_class"],
            **({"image_level_positive": m["image_level_positive"]} if "image_level_positive" in m else {})}  # fmt: skip


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for training")
    main()
