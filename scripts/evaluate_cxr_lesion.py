"""Evaluate the MedVision CXR lesion model and recalibrate the xrv label thresholds.

Protocol (pre-specified; see docs/EVALUATION.md):
* Thresholds are chosen on Shenzhen VALIDATION images only (temperature scaling, decision threshold by
  Youden's J, lesion pixel threshold by Dice, minimum lesion size by lesion-level F1) and stored next to the
  weights. They are then applied once to:
  - Shenzhen TEST (held out, same hospital: internal test), and
  - Montgomery County (USA, 138 CXRs: external test, never used for training or selection).
* Localisation is measured on Shenzhen TEST against reader-1 masks (the training reference) and, as a
  human baseline, reader 2 vs reader 1 on the same images.
* The previous MedVision CXR decision rule (abnormal if any xrv label >= 0.5) is evaluated on the same
  held-out images for a like-for-like before/after comparison.
* xrv label thresholds are recalibrated to 95 % specificity on NORMAL radiographs of the Shenzhen TRAIN
  split, then tested on held-out normals (false positives per image) and on held-out TB images whose
  radiologist lesion labels correspond to the xrv label (sensitivity).

Usage: cd scripts && PYTHONPATH=../backend ../backend/.venv/bin/python evaluate_cxr_lesion.py
Writes data/evaluations/cxr_lesion_shenzhen_montgomery.json, data/models/medvision/cxr_lesion_v1.json
(inference config) and data/models/medvision/xrv_label_thresholds.json.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torchxrayvision as xrv
from scipy import ndimage
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from train_cxr_lesion import MG, OUT, SZ, build_cache, montgomery_cache

from app.ai import cxr_lesion as cl
from eval_common import ROOT, bootstrap_auc_ci, write_result

DEVICE = "cuda"
XRV_TO_GROUP = {  # xrv label -> Shenzhen lesion group (radiologist masks) used as its reference standard
    "Effusion": "Pleural effusion",
    "Pleural_Thickening": "Pleural thickening",
    "Nodule": "Nodule(s)",
    "Consolidation": "Consolidation / infiltrate",
    "Infiltration": "Consolidation / infiltrate",
    "Lung Opacity": "Consolidation / infiltrate",
    "Fibrosis": "Fibrotic / linear opacity",
}


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 4), round(float(c + h), 4)]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges, tot = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def binary_metrics(y: np.ndarray, score: np.ndarray, thr: float, prob: np.ndarray | None = None) -> dict:
    pred = score >= thr
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    out = {
        "n": int(len(y)),
        "positives": int(y.sum()),
        "auroc": round(float(roc_auc_score(y, score)), 4),
        "auroc_95ci": bootstrap_auc_ci(y, score),
        "accuracy": round((tp + tn) / len(y), 4),
        "accuracy_95ci": wilson(tp + tn, len(y)),
        "sensitivity": round(sens, 4),
        "sensitivity_95ci": wilson(tp, tp + fn),
        "specificity": round(spec, 4),
        "specificity_95ci": wilson(tn, tn + fp),
        "ppv": round(ppv, 4),
        "npv": round(tn / max(tn + fn, 1), 4),
        "f1": round(2 * ppv * sens / max(ppv + sens, 1e-9), 4),
        "balanced_accuracy": round((sens + spec) / 2, 4),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }
    if prob is not None:
        out["ece_10bin"] = round(ece(y, prob), 4)
        out["brier"] = round(float(np.mean((prob - y) ** 2)), 4)
    return out


@torch.no_grad()
def infer(net, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logits, maps = [], []
    for s in range(0, len(images), 8):
        x = torch.from_numpy(images[s : s + 8]).float().div(255)[:, None].to(DEVICE) * 2048 - 1024
        with torch.autocast("cuda"):
            lg, seg = net(x)
        logits.append(lg.float().cpu().numpy())
        maps.append(torch.sigmoid(seg.float()).half().cpu().numpy())
    return np.concatenate(logits), np.concatenate(maps)


@torch.no_grad()
def xrv_scores(paths: list, cache_name: str) -> tuple[np.ndarray, list[str]]:
    """xrv label scores computed exactly as the app computes them (cxr.prepare centre crop + anti-aliased
    resize via cxr.classify's preprocessing), from the original image files. Cached per dataset."""
    from PIL import Image

    from app.ai import cxr

    cache = OUT / f"xrv_scores_{cache_name}.npz"
    model = xrv.models.DenseNet(
        weights="densenet121-res224-all", cache_dir=str(ROOT / "data/models/torchxrayvision")
    )
    labels = list(model.pathologies)
    if cache.exists():
        z = np.load(cache)
        if list(z["names"]) == [str(p) for p in paths]:
            return z["scores"], labels
    model = model.to(DEVICE).eval()
    out = []
    for i, p in enumerate(paths):
        inp = cxr.prepare(np.array(Image.open(p)).astype(np.float32))
        out.append(model(cxr._resize_t(inp.xrv, 224).to(DEVICE))[0].float().cpu().numpy())
        if i % 100 == 0:
            print(f"xrv {cache_name} {i}/{len(paths)}", flush=True)
    scores = np.stack(out)
    np.savez(cache, names=np.array([str(p) for p in paths]), scores=scores)
    return scores, labels


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = 1 / (1 + np.exp(-logits / t))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    return float(minimize_scalar(nll, bounds=(0.25, 10), method="bounded").x)


def youden(y: np.ndarray, p: np.ndarray) -> float:
    cands = np.unique(p)
    best = max(
        cands,
        key=lambda t: ((p >= t) & (y == 1)).sum() / y.sum() + ((p < t) & (y == 0)).sum() / (1 - y).sum(),
    )
    return float(best)


def components(prob: np.ndarray, thr: float, min_area: int) -> list[np.ndarray]:
    lab, n = ndimage.label(prob >= thr)
    comps = [lab == k for k in range(1, n + 1)]
    return [c for c in comps if c.sum() >= min_area]


def lesion_eval(maps0, gt_any, instances, thr, min_area, hit_frac=0.1):
    """Lesion-level detection: a reference lesion is detected when >= hit_frac of its area is covered by a
    predicted lesion region; a predicted region is a false positive when < hit_frac of it overlaps any
    reference lesion. Also top-1 pointing: does the highest-peak predicted region hit a reference lesion?"""
    det = tot = fp = n_pred = top_hit = top_n = 0
    per_inst = []
    for i in range(len(maps0)):
        comps = components(maps0[i].astype(np.float32), thr, min_area)
        pred_union = np.zeros_like(gt_any[i]) if not comps else np.logical_or.reduce(comps)
        for inst, ch in instances.get(i, []):
            hit = (inst & pred_union).sum() >= hit_frac * inst.sum()
            det += hit
            tot += 1
            per_inst.append((ch, bool(hit)))
        for c in comps:
            n_pred += 1
            if (c & gt_any[i]).sum() < hit_frac * c.sum():
                fp += 1
        if gt_any[i].any():
            top_n += 1
            if comps:
                peak = max(comps, key=lambda c: float(maps0[i][c].max()))
                top_hit += (peak & gt_any[i]).sum() >= hit_frac * peak.sum()
    det, tot, fp, n_pred, top_hit, top_n = (int(v) for v in (det, tot, fp, n_pred, top_hit, top_n))
    return {
        "lesion_sensitivity": det / max(tot, 1),
        "reference_lesions": tot,
        "detected": det,
        "fp_regions_per_image": fp / len(maps0),
        "predicted_regions": n_pred,
        "top1_localisation_accuracy": top_hit / max(top_n, 1),
        "abnormal_images": top_n,
        "_per_instance": per_inst,
    }


def dice_stats(pred: np.ndarray, ref: np.ndarray) -> dict:
    per = []
    for p, r in zip(pred, ref, strict=True):
        if r.any():
            per.append(2 * (p & r).sum() / (p.sum() + r.sum()))
    inter = sum(int((p & r).sum()) for p, r in zip(pred, ref, strict=True) if r.any())
    den = sum(int(p.sum() + r.sum()) for p, r in zip(pred, ref, strict=True) if r.any())
    return {
        "mean_dice_per_image": round(float(np.mean(per)), 4) if per else None,
        "pooled_dice": round(2 * inter / max(den, 1), 4),
        "n_images": len(per),
    }


def main() -> None:
    data, mg = build_cache(), montgomery_cache()
    split = json.loads((OUT / "cxr_lesion_split.json").read_text())
    name_idx = {str(n): i for i, n in enumerate(data["names"])}
    idx = {k: [name_idx[n] for n in split[k]] for k in ("train", "val", "test")}
    y = data["labels"]
    unpack = lambda arr: np.unpackbits(arr, axis=1)[:, : len(cl.CHANNELS)].astype(bool)  # noqa: E731

    net = cl.LesionNet().to(DEVICE)
    net.load_state_dict(torch.load(OUT / "cxr_lesion_v1.pt", map_location="cpu", weights_only=True))
    net.eval()
    lg = {k: None for k in idx}
    maps = {}
    for k in ("val", "test"):
        lg[k], maps[k] = infer(net, data["images"][idx[k]])
    lg_mg, _ = infer(net, mg["images"])

    # ---------------- thresholds on VALIDATION only
    yv = y[idx["val"]]
    temp = fit_temperature(lg["val"], yv)
    pv = 1 / (1 + np.exp(-lg["val"] / temp))
    thr = youden(yv, pv)
    gt_val = unpack(data["masks_r1"][idx["val"]])
    best_pix = max(
        np.arange(0.2, 0.81, 0.05),
        key=lambda t: dice_stats(maps["val"][:, 0] >= t, gt_val[:, 0])["pooled_dice"],
    )

    def instances_for(which: str) -> dict[int, list[tuple[np.ndarray, int]]]:
        pos = {g: j for j, g in enumerate(idx[which])}
        out: dict[int, list] = {}
        for gi, ch, packed in zip(data["inst_img"], data["inst_ch"], data["inst_mask"], strict=True):
            if gi in pos:
                m = np.unpackbits(packed)[: cl.SIZE * cl.SIZE].reshape(cl.SIZE, cl.SIZE).astype(bool)
                out.setdefault(pos[gi], []).append((m, int(ch)))
        return out

    inst_val = instances_for("val")

    def f1_for(min_area: int) -> float:
        r = lesion_eval(maps["val"][:, 0], gt_val[:, 0], inst_val, float(best_pix), min_area)
        prec = 1 - r["fp_regions_per_image"] * len(idx["val"]) / max(r["predicted_regions"], 1)
        sens = r["lesion_sensitivity"]
        return 2 * prec * sens / max(prec + sens, 1e-9)

    min_area = max([0, 25, 50, 100, 200, 400], key=f1_for)
    cfg = {
        "model_id": cl.MODEL_ID,
        "version": "1.0",
        "input": f"{cl.SIZE}x{cl.SIZE} letterboxed, xrv units",
        "channels": cl.CHANNELS,
        "temperature": round(temp, 4),
        "decision_threshold": round(thr, 4),
        "pixel_threshold": round(float(best_pix), 3),
        "min_component_px": int(min_area),
        "selected_on": "Shenzhen validation split (99 images)",
    }
    (OUT / "cxr_lesion_v1.json").write_text(json.dumps(cfg, indent=1))
    print("config", cfg)

    # ---------------- classification: internal + external test
    yt = y[idx["test"]]
    pt = 1 / (1 + np.exp(-lg["test"] / temp))
    pm = 1 / (1 + np.exp(-lg_mg / temp))
    cls = {
        "shenzhen_test": binary_metrics(yt, pt, thr, pt),
        "montgomery_external": binary_metrics(mg["labels"], pm, thr, pm),
    }

    # ---------------- site calibration analysis (reported separately; the deployed threshold is unchanged)
    # WHO guidance on CAD for TB screening recommends calibrating the threshold to the local population. Here:
    # stratified 5-fold cross-calibration on Montgomery - each image is scored with a Youden threshold chosen
    # on the other 4 folds, so no image influences its own threshold.
    rng = np.random.default_rng(7)
    ym = mg["labels"]
    fold = np.zeros(len(ym), int)
    for c in (0, 1):
        idc = np.where(ym == c)[0]
        rng.shuffle(idc)
        fold[idc] = np.arange(len(idc)) % 5
    pred_local = np.zeros(len(ym), bool)
    local_thr = []
    for k in range(5):
        t = youden(ym[fold != k], pm[fold != k])
        local_thr.append(round(t, 4))
        pred_local[fold == k] = pm[fold == k] >= t
    site = binary_metrics(ym, pred_local.astype(float), 0.5)
    site.pop("auroc"), site.pop("auroc_95ci")
    site["fold_thresholds"] = local_thr
    site["note"] = (
        "Montgomery after cross-validated local threshold calibration (5 folds). Not the deployed setting: a site "
        "would calibrate on its own labelled radiographs."
    )
    cls["montgomery_site_calibrated_cv"] = site
    cls["montgomery_external"]["probability_quartiles_tb"] = [
        round(float(q), 3) for q in np.quantile(pm[ym == 1], [0.25, 0.5, 0.75])
    ]
    cls["montgomery_external"]["probability_quartiles_normal"] = [
        round(float(q), 3) for q in np.quantile(pm[ym == 0], [0.25, 0.5, 0.75])
    ]

    # ---------------- previous decision rule on the same images (before/after)
    sz_paths = lambda k: [SZ / "CXR_png" / f"{data['names'][i]}.png" for i in idx[k]]  # noqa: E731
    xs_test, labels = xrv_scores(sz_paths("test"), "shenzhen_test")
    xs_mg, _ = xrv_scores([MG / "CXR_png" / f"{n}.png" for n in mg["names"]], "montgomery")
    path_idx = [i for i, p in enumerate(labels) if p]
    any_t, any_m = xs_test[:, path_idx].max(1), xs_mg[:, path_idx].max(1)
    baseline = {
        "rule": "abnormal if any of the 18 xrv labels >= 0.5 (previous MedVision 'suspected' rule)",
        "shenzhen_test": binary_metrics(yt, any_t, 0.5),
        "montgomery_external": binary_metrics(mg["labels"], any_m, 0.5),
        "mean_suspected_labels_per_normal_image": {
            "shenzhen_test": round(float((xs_test[yt == 0][:, path_idx] >= 0.5).sum(1).mean()), 2),
            "montgomery_external": round(
                float((xs_mg[mg["labels"] == 0][:, path_idx] >= 0.5).sum(1).mean()), 2
            ),
        },
    }

    # ---------------- xrv label recalibration (95 % specificity on TRAIN normals)
    xs_train, _ = xrv_scores(sz_paths("train"), "shenzhen_train")
    tr_norm = xs_train[y[idx["train"]] == 0]
    new_thr = {labels[i]: float(np.quantile(tr_norm[:, i], 0.95)) for i in path_idx}
    (OUT / "xrv_label_thresholds.json").write_text(
        json.dumps(
            {
                "rule": "95th percentile of the label score on 228 normal radiographs (Shenzhen train split)",
                "thresholds": {k: round(v, 4) for k, v in new_thr.items()},
            },
            indent=1,
        )
    )
    thr_vec = np.array([new_thr[labels[i]] for i in path_idx])
    gt_test = unpack(data["masks_r1"][idx["test"]])
    recal = {
        "false_positive_labels_per_normal_image": {
            "shenzhen_test_before": baseline["mean_suspected_labels_per_normal_image"]["shenzhen_test"],
            "shenzhen_test_after": round(float((xs_test[yt == 0][:, path_idx] >= thr_vec).sum(1).mean()), 2),
            "montgomery_before": baseline["mean_suspected_labels_per_normal_image"]["montgomery_external"],
            "montgomery_after": round(
                float((xs_mg[mg["labels"] == 0][:, path_idx] >= thr_vec).sum(1).mean()), 2
            ),
        },
        "per_label_vs_radiologist_masks": {},
    }
    for label, group in XRV_TO_GROUP.items():
        gch = cl.CHANNELS.index(group)
        has = gt_test[:, gch].any((1, 2))
        keep = has | (yt == 0)  # positives: TB images with that lesion type; negatives: normal images
        if has.sum() < 3:
            continue
        li = labels.index(label)
        yy, ss = has[keep].astype(int), xs_test[keep, li]
        recal["per_label_vs_radiologist_masks"][label] = {
            "reference": f"Shenzhen test images with a '{group}' mask vs normal images",
            "positives": int(yy.sum()),
            "negatives": int((1 - yy).sum()),
            "auroc": round(float(roc_auc_score(yy, ss)), 4),
            "at_0.5": {
                "sensitivity": round(float((ss[yy == 1] >= 0.5).mean()), 4),
                "specificity": round(float((ss[yy == 0] < 0.5).mean()), 4),
            },
            "at_recalibrated": {
                "threshold": round(new_thr[label], 4),
                "sensitivity": round(float((ss[yy == 1] >= new_thr[label]).mean()), 4),
                "specificity": round(float((ss[yy == 0] < new_thr[label]).mean()), 4),
            },
        }

    # ---------------- localisation on TEST
    pred_any = maps["test"][:, 0].astype(np.float32) >= cfg["pixel_threshold"]
    loc = {"vs_reader1": dice_stats(pred_any, gt_test[:, 0])}
    has_r2 = data["has_r2"][idx["test"]]
    gt_r2 = unpack(data["masks_r2"][idx["test"]])
    tb_both = (yt == 1) & has_r2
    loc["vs_reader2"] = dice_stats(pred_any[tb_both], gt_r2[tb_both, 0])
    loc["reader2_vs_reader1_human_baseline"] = dice_stats(gt_r2[tb_both, 0], gt_test[tb_both, 0])
    inst_test = instances_for("test")
    le = lesion_eval(
        maps["test"][:, 0], gt_test[:, 0], inst_test, cfg["pixel_threshold"], cfg["min_component_px"]
    )
    per_inst = le.pop("_per_instance")
    by_group = {}
    for ch in sorted({c for c, _ in per_inst}):
        hits = [h for c, h in per_inst if c == ch]
        by_group[cl.CHANNELS[ch] if ch else "Other / unknown"] = {
            "reference_lesions": len(hits),
            "sensitivity": round(float(np.mean(hits)), 4),
        }
    loc["lesion_detection"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in le.items()}
    loc["lesion_detection"]["by_group"] = by_group
    loc["definitions"] = (
        "Masks compared in the 512x512 letterboxed model space. A reference lesion counts as detected when >= 10% "
        "of its area lies inside a predicted lesion region; a predicted region is a false positive when < 10% of "
        "it overlaps any reference lesion (normal images included). Top-1 localisation: the region with the "
        "highest lesion probability overlaps a reference lesion (TB images)."
    )

    write_result(
        "cxr_lesion_shenzhen_montgomery.json",
        {
            "model_id": cl.MODEL_ID,
            "task": "TB-pattern abnormality classification + lesion localisation on frontal chest radiographs",
            "dataset": "NLM Shenzhen (internal held-out test, 100 images) and NLM Montgomery County (external, 138)",
            "dataset_url": "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/",
            "independent_of_training_data": True,
            "split": {k: len(v) for k, v in idx.items()},
            "n": len(idx["test"]) + len(mg["labels"]),
            "metrics": {  # flat summary for the model registry UI and docs/MODEL_CARDS.md
                **{
                    f"{ds}_{m}": cls[ds][m]
                    for ds in ("shenzhen_test", "montgomery_external")
                    for m in ("accuracy", "sensitivity", "specificity", "f1", "auroc", "ece_10bin")
                },
                **{
                    f"previous_rule_{ds}_accuracy": baseline[ds]["accuracy"]
                    for ds in ("shenzhen_test", "montgomery_external")
                },
                "montgomery_site_calibrated_cv_accuracy": cls["montgomery_site_calibrated_cv"]["accuracy"],
                "montgomery_site_calibrated_cv_sensitivity": cls["montgomery_site_calibrated_cv"][
                    "sensitivity"
                ],
                "montgomery_site_calibrated_cv_specificity": cls["montgomery_site_calibrated_cv"][
                    "specificity"
                ],
                "lesion_sensitivity": loc["lesion_detection"]["lesion_sensitivity"],
                "lesion_fp_regions_per_image": loc["lesion_detection"]["fp_regions_per_image"],
                "top1_localisation_accuracy": loc["lesion_detection"]["top1_localisation_accuracy"],
                "lesion_pooled_dice_vs_reader1": loc["vs_reader1"]["pooled_dice"],
                "human_reader2_vs_reader1_pooled_dice": loc["reader2_vs_reader1_human_baseline"][
                    "pooled_dice"
                ],
            },
            "selection": cfg,
            "classification": cls,
            "previous_rule_same_images": baseline,
            "xrv_label_recalibration": recal,
            "localisation": loc,
            "notes": [
                "Shenzhen test images come from the same hospital and scanners as the training images (internal "
                "test); Montgomery is a different country, population and scanner (external test).",
                "Both datasets are TB screening sets: 'abnormal' means TB-related findings. Performance on other "
                "chest diseases (e.g. heart failure, pneumothorax) is not measured.",
                "Split unit is the image; the dataset documents one radiograph per subject but has no patient IDs.",
                "Localisation reference = reader-1 masks (used for training); reader 2 vs reader 1 shows the human "
                "agreement ceiling on the same images.",
            ],
        },
    )
    print(
        json.dumps(
            {
                "classification": cls,
                "baseline": baseline,
                "localisation": loc,
                "xrv_recal": recal["false_positive_labels_per_normal_image"],
            },
            indent=1,
        )[:6000]
    )


if __name__ == "__main__":
    main()
