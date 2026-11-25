"""Chest disease layer v2: per-category choice between the NIH-trained MedVision DenseNet (train_cxr_disease.py) and
the NIH-independent TorchXRayVision PadChest DenseNet (the v1 model), selected on VALIDATION patients only.

Why: on the official NIH test split the NIH-trained model improved consolidation, pneumothorax, effusion,
atelectasis and nodule/mass but was worse than the v1 model for oedema and cardiomegaly, and its sensitivity-first
operating points reported a disease on 54 % of 'No Finding' test films. Both models are therefore scored on the same
images; per category the model with the higher VALIDATION AUROC is selected and its threshold is the maximum-F1 point
with validation specificity >= 0.85. The reporting rule is unchanged (test AUROC >= 0.70). TEST is evaluated once.

Inputs: the image cache and validation/test split of train_cxr_disease.py (same seed). PadChest-model scores on NIH are
computed from the 320 px images resized to 224 px (the deployed path resizes the original crop directly); a sanity check
against the v1 evaluation's exact cached scores is recorded.
Writes data/models/medvision/cxr_disease_v2.json and data/evaluations/cxr_disease_v2_selection.json.
Run: PYTHONPATH=backend backend/.venv/bin/python scripts/select_cxr_disease.py
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torchxrayvision as xrv
from evaluate_cxr_diseases import CATEGORIES, NIH_LABELS, binary_metrics
from sklearn.metrics import roc_auc_score
from train_cxr_disease import CACHE, OUT, ROOT, build_model, category_truth, external_sets, predict, to_xrv

from eval_common import write_result

DEVICE = "cuda"
SPEC_MIN, MIN_TEST_AUROC = 0.85, 0.70


@torch.no_grad()
def pc_scores(model, images: np.ndarray, idx: np.ndarray) -> np.ndarray:
    labs = list(model.pathologies)
    out = []
    for s in range(0, len(idx), 128):
        x = to_xrv(torch.from_numpy(np.ascontiguousarray(images[idx[s : s + 128]]))[:, None])
        x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", align_corners=False, antialias=True)
        with torch.autocast("cuda"):
            out.append(model(x.to(DEVICE)).float().cpu().numpy())
    p = np.concatenate(out)
    return {
        c: p[:, [labs.index(lab) for lab in members if lab in labs]].max(1)
        for c, (_, members) in CATEGORIES.items()
    }


def v2_scores(p: np.ndarray) -> dict:
    return {c: p[:, [NIH_LABELS.index(lab) for lab in labs]].max(1) for c, (labs, _) in CATEGORIES.items()}


def threshold(y: np.ndarray, s: np.ndarray) -> float:
    grid = np.unique(np.quantile(s, np.linspace(0.0, 0.999, 1000)))
    best, best_f1 = float(grid[-1]), -1.0
    for t in grid:
        p = s >= t
        if (~p[y == 0]).mean() < SPEC_MIN:
            continue
        f1 = 2 * (p & (y == 1)).sum() / max(p.sum() + y.sum(), 1)
        if f1 > best_f1:
            best, best_f1 = float(t), f1
    return best


def main() -> None:
    meta = dict(np.load(CACHE / "nih_320_meta.npz", allow_pickle=True))
    images = np.load(CACHE / "nih_320_images.npy", mmap_mode="r")
    test = meta["test"]
    pats = np.unique(meta["patient"][~test])
    rng = np.random.default_rng(2026)  # identical to train_cxr_disease.py
    val_pats = set(rng.choice(pats, size=len(pats) // 10, replace=False).tolist())
    va = np.where(np.isin(meta["patient"], list(val_pats)) & ~test)[0]
    te = np.where(test)[0]

    net = build_model(pretrained=False)
    net.load_state_dict(torch.load(OUT / "cxr_disease_v2.pt", map_location="cpu", weights_only=True))
    net = net.to(DEVICE).eval()
    pc = (
        xrv.models.DenseNet(
            weights="densenet121-res224-pc", cache_dir=str(ROOT / "data" / "models" / "torchxrayvision")
        )
        .to(DEVICE)
        .eval()
    )
    score = {
        ("medvision_v2", "val"): v2_scores(predict(net, images, va)),
        ("medvision_v2", "test"): v2_scores(predict(net, images, te)),
        ("pc", "val"): pc_scores(pc, images, va),
        ("pc", "test"): pc_scores(pc, images, te),
    }
    yv, yt = category_truth(meta["y"][va]), category_truth(meta["y"][te])

    # sanity check of the cache-based PadChest scores against the v1 evaluation's exact scores (same images)
    v1 = np.load(OUT / "cxr_disease_scores.npz", allow_pickle=True)
    pos = {n: i for i, n in enumerate(meta["names"])}
    common = [n for n in v1["nih_names"] if n in pos]
    v1_idx = np.array([list(v1["nih_names"]).index(n) for n in common[:2000]])
    cache_idx = np.array([pos[n] for n in common[:2000]])
    approx = pc_scores(pc, images, cache_idx)
    labs = list(v1["labels_pc"])
    sanity = {
        c: round(
            float(
                np.corrcoef(
                    approx[c],
                    v1["nih_score_pc"][v1_idx][
                        :, [labs.index(lab) for lab in CATEGORIES[c][1] if lab in labs]
                    ].max(1),
                )[0, 1]
            ),
            4,
        )
        for c in CATEGORIES
    }

    chosen, thresholds, per_test, selection = {}, {}, {}, {}
    for c in CATEGORIES:
        aucs = {m: float(roc_auc_score(yv[c], score[(m, "val")][c])) for m in ("medvision_v2", "pc")}
        m = max(aucs, key=aucs.get)
        chosen[c] = m
        thresholds[c] = threshold(yv[c], score[(m, "val")][c])
        st = score[(m, "test")][c]
        per_test[c] = binary_metrics(yt[c], st >= thresholds[c], st)
        selection[c] = {"validation_auroc": {k: round(v, 4) for k, v in aucs.items()}, "selected": m,
                        "test_auroc_both": {k: round(float(roc_auc_score(yt[c], score[(k, "test")][c])), 4) for k in ("medvision_v2", "pc")}}  # fmt: skip
    reported = [c for c in CATEGORIES if per_test[c]["auroc"] >= MIN_TEST_AUROC]
    nf = meta["y"][te].sum(1) == 0
    rep = np.stack([score[(chosen[c], "test")][c] >= thresholds[c] for c in reported], 1)
    nih_nf = round(float(rep[nf].any(1).mean()), 4)

    ext = {}
    for name, (x320, y) in external_sets().items():
        sv2 = v2_scores(predict(net, x320))
        spc = pc_scores(pc, x320, np.arange(len(x320)))
        sc = {c: (sv2 if chosen[c] == "medvision_v2" else spc)[c] for c in CATEGORIES}
        r = np.stack([sc[c] >= thresholds[c] for c in reported], 1)
        d = {"n": int(len(y)), "any_disease_reported_on_normal_films": round(float(r[y == 0].any(1).mean()), 4),
             "any_disease_reported_on_abnormal_films": round(float(r[y == 1].any(1).mean()), 4)}  # fmt: skip
        if name == "pneumonia_test":
            d["consolidation_vs_pneumonia_label"] = binary_metrics(
                y, sc["consolidation"] >= thresholds["consolidation"], sc["consolidation"]
            )
        ext[name] = d

    members = {"pc": "densenet121-res224-pc"}
    members["medvision_v2"] = {
        "kind": "medvision",
        "file": "cxr_disease_v2.pt",
        "size": 320,
        "pathologies": NIH_LABELS,
    }
    cfg = {
        "version": "cxr_disease_v2",
        "models": members,
        "categories": {
            c: {
                "classifier_labels": CATEGORIES[c][0] if chosen[c] == "medvision_v2" else CATEGORIES[c][1],
                "members": [chosen[c]],
                "threshold": round(thresholds[c], 6),
                "rule": f"maximum F1 with specificity >= {SPEC_MIN} on validation patients",
            }
            for c in reported
        },  # fmt: skip
        "not_reported": {
            c: f"test AUROC {per_test[c]['auroc']:.4f} < {MIN_TEST_AUROC}"
            for c in CATEGORIES
            if c not in reported
        },
        "policy": "independent",
        "overlay": {c: c == "cardiomegaly" for c in reported},
        "validation": {
            c: {
                k: per_test[c][k]
                for k in (
                    "n_pos",
                    "n_neg",
                    "sensitivity",
                    "specificity",
                    "precision",
                    "f1",
                    "false_positive_rate",
                    "false_negative_rate",
                    "sensitivity_ci95",
                    "specificity_ci95",
                    "auroc",
                )
                if k in per_test[c]
            }
            for c in reported
        },  # fmt: skip
    }
    (OUT / "cxr_disease_v2.json").write_text(json.dumps(cfg, indent=2))
    write_result(
        "cxr_disease_v2_selection.json",
        {
            "model_id": "medvision-cxr-disease",
            "task": "Disease-specific findings on frontal chest radiographs (7 clinical categories), deployed configuration",
            "dataset": "NIH ChestX-ray14 archives "
            + ", ".join(meta["archives"].tolist())
            + " (official patient split)",
            "split": "Validation: 10% of train_val patients held out from training; test: official test list.",
            "n": {"validation": int(len(va)), "test": int(len(te))},
            "independent_of_training_data": "Test patients are disjoint from training and validation patients; the PadChest "
            "model never saw NIH.",
            "protocol": __doc__.split("Why:")[1].split("Inputs:")[0].strip(),
            "metrics": {
                "per_category_test": per_test,
                "reported_categories": reported,
                "selection": selection,
                "nih_test_no_finding": {
                    "no_finding_films": int(nf.sum()),
                    "any_disease_reported_on_no_finding": nih_nf,
                },
                "external": ext,
                "padchest_cache_score_correlation_with_exact": sanity,
            },  # fmt: skip
        },
    )
    print(
        json.dumps(
            {
                c: {
                    "model": chosen[c],
                    **{k: per_test[c][k] for k in ("auroc", "sensitivity", "specificity", "precision")},
                }
                for c in CATEGORIES
            },
            indent=1,
        )
    )
    print("reported", reported, "no-finding flagged", nih_nf, "external", json.dumps(ext), "sanity", sanity)


if __name__ == "__main__":
    main()
