"""Select thresholds for and evaluate the single-image brain MRI model on patient-held-out data.

Protocol (pre-specified; the TEST split is used once, after every choice is fixed on VALIDATION):
* pixel threshold: maximises pooled Dice on validation tumour slices;
* minimum region size, presence threshold and the indeterminate band: presence decision = tumour probability
  >= threshold AND an outlined region >= minimum size (at least one pixel); threshold and size by balanced
  accuracy on validation; band edges at the 95 % sensitivity / 95 % specificity operating points of validation
  (absent below the lower edge, present at/above the upper edge with a region, otherwise indeterminate);
* tumour-type confidence: the smallest share of the tumour-type probability at which validation type accuracy
  (Figshare, contrast-enhanced T1) is >= 90 %; below it the type is reported as uncertain.
Test metrics: presence sensitivity / specificity (binary and three-way), tumour outline Dice, tumour-type accuracy,
broken down by source (Figshare T1-CE tumours, BraTS slices of four sequences, IXI normal T1/T2).

Usage: cd scripts && PYTHONPATH=../backend:. ../backend/.venv/bin/python evaluate_brain_mri_2d.py
Writes data/models/medvision/brain_mri_2d_v1.json and data/evaluations/brain_mri_2d.json.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from evaluate_cxr_lesion import binary_metrics, wilson
from scipy import ndimage
from train_brain_mri_2d import DEVICE, OUT, load, predict

from app.ai import mri_tumor_2d as mt
from eval_common import write_result


def largest_area(maps: np.ndarray, thr: float) -> np.ndarray:
    out = np.zeros(len(maps))
    for i, m in enumerate(maps):
        lab, n = ndimage.label(m >= thr)
        if n:
            out[i] = np.bincount(lab.ravel())[1:].max()
    return out


def dice(maps: np.ndarray, gt: np.ndarray, thr: float) -> tuple[float, float]:
    pred = maps >= thr
    inter = (pred & gt).sum((1, 2))
    per = 2 * inter / np.maximum(pred.sum((1, 2)) + gt.sum((1, 2)), 1)
    pooled = 2 * inter.sum() / max(pred.sum() + gt.sum(), 1)
    return float(pooled), float(per.mean())


def main() -> None:
    d = load()
    net = mt.TumourNet().to(DEVICE)
    net.load_state_dict(torch.load(OUT / "brain_mri_2d_v1.pt", map_location="cpu", weights_only=True))
    net.eval()
    idx = {k: np.where(d["split"] == k)[0] for k in ("val", "test")}
    probs, maps = {}, {}
    for k, ii in idx.items():
        p, m = predict(net, d["image"][ii])
        probs[k], maps[k] = p, m.astype(np.float32)
    y = {k: d["cls"][idx[k]] > 0 for k in idx}
    gt = {k: d["mask"][idx[k]] for k in idx}

    # ---------------- selection on VALIDATION
    pv, mv, yv = probs["val"], maps["val"], y["val"]
    pix = max(np.arange(0.3, 0.75, 0.05), key=lambda t: dice(mv[yv], gt["val"][yv], t)[0])
    area_v = largest_area(mv, pix)
    tum_v = 1 - pv[:, 0]

    def bal(pred: np.ndarray, yy: np.ndarray) -> float:
        return 0.5 * (pred[yy].mean() + (~pred[~yy]).mean())

    grid = np.linspace(0.05, 0.95, 91)
    best = (-1.0, 0.5, 0)
    for min_px in (0, 25, 50, 100, 200):
        for t in grid:
            b = bal((tum_v >= t) & (area_v >= min_px), yv)
            if b > best[0]:
                best = (b, float(t), min_px)
    _, thr, min_px = best
    lo = float(min(np.quantile(tum_v[yv], 0.05), thr))
    hi = float(max(np.quantile(tum_v[~yv], 0.95), thr))
    fig_v = (d["source"][idx["val"]] == "figshare") & yv
    true_t = d["cls"][idx["val"]][fig_v]
    tp = pv[fig_v][:, 1:]
    share = tp.max(1) / np.maximum(tp.sum(1), 1e-9)
    correct = (tp.argmax(1) + 1) == true_t
    share_cut = next(
        (
            float(c)
            for c in np.arange(0.4, 0.96, 0.05)
            if correct[share >= c].mean() >= 0.9 and (share >= c).any()
        ),
        0.95,
    )
    cfg = {
        "model_id": mt.MODEL_ID,
        "version": "1.0",
        "input": f"{mt.SIZE}x{mt.SIZE}, 0.5-99.5 percentile window",
        "classes": mt.CLASSES,
        "pixel_threshold": round(float(pix), 3),
        "min_region_px": int(min_px),
        "decision_threshold": round(thr, 4),
        "absent_below": round(lo, 4),
        "present_at_or_above": round(hi, 4),
        "type_confident_share": round(share_cut, 3),
        "selected_on": "validation split (patients disjoint from training and test)",
    }
    (OUT / "brain_mri_2d_v1.json").write_text(json.dumps(cfg, indent=1))

    # ---------------- TEST (once)
    pt, mt_, yt = probs["test"], maps["test"], y["test"]
    tum_t = 1 - pt[:, 0]
    area_t = largest_area(mt_, pix)
    present = (tum_t >= hi) & (area_t >= max(min_px, 1))
    absent = tum_t < lo
    ind = ~(present | absent)
    binary = (tum_t >= thr) & (area_t >= min_px)
    src = d["source"][idx["test"]]
    seq = d["sequence"][idx["test"]]
    pooled, per_img = dice(mt_[yt], gt["test"][yt], pix)
    cls_t = d["cls"][idx["test"]]
    typed = yt & (src == "figshare")
    type_pred = pt[typed][:, 1:].argmax(1) + 1
    type_share = pt[typed][:, 1:].max(1) / np.maximum(pt[typed][:, 1:].sum(1), 1e-9)
    type_acc = float((type_pred == cls_t[typed]).mean())
    conf = type_share >= share_cut
    breakdown = {}
    for name, sel in {
        "figshare_T1CE_tumour": src == "figshare",
        "brats_tumour_slices": (src == "brats") & yt,
        "brats_tumour_free_slices": (src == "brats") & ~yt,
        "ixi_normal_T1": (src == "ixi") & (seq == "T1"),
        "ixi_normal_T2": (src == "ixi") & (seq == "T2"),
    }.items():
        n = int(sel.sum())
        rate = float(binary[sel].mean()) if n else 0.0
        breakdown[name] = {
            "n": n,
            "called_tumour_rate": round(rate, 4),
            "called_tumour_95ci": wilson(int(binary[sel].sum()), n) if n else None,
            "indeterminate_rate": round(float(ind[sel].mean()), 4) if n else None,
        }
    for s in ("FLAIR", "T1", "T1-Gd", "T2"):
        sel = (src == "brats") & yt & (seq == s)
        breakdown[f"brats_tumour_{s}"] = {
            "n": int(sel.sum()),
            "sensitivity": round(float(binary[sel].mean()), 4),
        }
    binm = binary_metrics(yt.astype(int), binary.astype(float), 0.5)
    payload = {
        "model_id": mt.MODEL_ID,
        "task": "Single-slice brain MRI: tumour presence, outline and type",
        "dataset": "Figshare brain tumour (T1-CE), MSD BraTS slices (FLAIR/T1/T1-Gd/T2), IXI normal T1/T2",
        "independent_of_training_data": True,
        "n": int(len(yt)),
        "split": {k: int(len(v)) for k, v in idx.items()},
        "selection": cfg,
        "presence_binary": binm,
        "presence_three_way": {
            "present": int(present.sum()),
            "absent": int(absent.sum()),
            "indeterminate": int(ind.sum()),
            "indeterminate_rate": round(float(ind.mean()), 4),
            "accuracy_of_determinate": round(
                float(((present & yt) | (absent & ~yt)).sum() / max(int((~ind).sum()), 1)), 4
            ),
            "tumour_called_absent": int((absent & yt).sum()),
            "normal_called_present": int((present & ~yt).sum()),
        },
        "segmentation": {"dice_pooled": round(pooled, 4), "dice_mean_per_slice": round(per_img, 4)},
        "tumour_type": {
            "n": int(typed.sum()),
            "accuracy": round(type_acc, 4),
            "accuracy_95ci": wilson(int((type_pred == cls_t[typed]).sum()), int(typed.sum())),
            "confident_fraction": round(float(conf.mean()), 4),
            "accuracy_when_confident": round(float((type_pred == cls_t[typed])[conf].mean()), 4)
            if conf.any()
            else None,
            "confusion": {
                mt.CLASSES[t]: {
                    mt.CLASSES[p]: int(((cls_t[typed] == t) & (type_pred == p)).sum()) for p in (1, 2, 3)
                }
                for t in (1, 2, 3)
            },
        },
        "breakdown": breakdown,
        "metrics": {
            "presence_accuracy": binm["accuracy"],
            "presence_sensitivity": binm["sensitivity"],
            "presence_specificity": binm["specificity"],
            "presence_indeterminate_rate": round(float(ind.mean()), 4),
            "dice_pooled": round(pooled, 4),
            "type_accuracy": round(type_acc, 4),
        },
    }
    write_result("brain_mri_2d.json", payload)
    print(
        json.dumps(
            {k: payload[k] for k in ("metrics", "presence_three_way", "tumour_type", "breakdown")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
