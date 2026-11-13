"""External evaluation of the TorchXRayVision 'all' classifier on paediatric pneumonia.

Dataset: PneumoniaMNIST (MedMNIST v2, CC BY 4.0) test split, 624 images (234 normal,
390 pneumonia) at 224 px, derived from Kermany et al., Cell 2018 (Guangzhou paediatric
CXRs, ages 1-5). The xrv 'all' model was NOT trained on this dataset, so this is an
external, out-of-domain (paediatric) evaluation. Adult performance is not measured here.

Metrics: AUROC (bootstrap 95% CI) for the labels that can express pneumonia; sensitivity /
specificity at the model operating point (0.5, MedVision's 'suspected' threshold) and at 0.6
(a stricter cut-off evaluated and rejected); expected calibration error (ECE, 10 bins) to quantify how far the
operating-point-normalised scores are from probabilities.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from app.ai import cxr
from eval_common import DATASETS, bootstrap_auc_ci, write_result

LABELS = ["Pneumonia", "Lung Opacity", "Consolidation", "Infiltration"]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def main() -> None:
    z = np.load(DATASETS / "medmnist" / "pneumoniamnist_224.npz")
    images, labels = z["test_images"], z["test_labels"].reshape(-1)
    scores = {k: [] for k in LABELS}
    for i, img in enumerate(images):
        s, _ = cxr.classify(cxr.prepare(img.astype(np.float32)))
        for k in LABELS:
            scores[k].append(s[k])
        if i % 100 == 0:
            print(f"{i}/{len(images)}")
    y = labels.astype(int)
    metrics = {}
    for k in LABELS:
        p = np.array(scores[k])
        entry = {"auroc": round(float(roc_auc_score(y, p)), 4), "auroc_95ci": bootstrap_auc_ci(y, p)}
        for th in (0.5, 0.6):
            pred = p >= th
            entry[f"sensitivity_at_{th}"] = round(float(pred[y == 1].mean()), 4)
            entry[f"specificity_at_{th}"] = round(float((~pred)[y == 0].mean()), 4)
        entry["ece_10bin"] = round(ece(y, p), 4)
        metrics[k] = entry
    write_result(
        "cxr_pneumonia_kermany.json",
        {
            "model_id": "xrv-densenet121-all",
            "task": "Pneumonia vs normal (paediatric) - external evaluation",
            "dataset": "PneumoniaMNIST test split (Kermany et al. 2018, paediatric, 224 px)",
            "dataset_url": "https://zenodo.org/records/10519652",
            "independent_of_training_data": True,
            "n": int(len(y)),
            "class_balance": {"pneumonia": int(y.sum()), "normal": int((1 - y).sum())},
            "metrics": {
                f"{k.lower().replace(' ', '_')}_{m}": v for k, d in metrics.items() for m, v in d.items()
            },
            "notes": [
                "Paediatric population (ages 1-5) differs from the adult training data: an out-of-domain test.",
                "MedMNIST images are downsampled and 8-bit; full-resolution performance may differ.",
                "High ECE means the normalised scores must not be read as probabilities (they are not calibrated).",
                "Adult chest X-ray performance was not independently measured by MedVision.",
            ],
        },
    )


if __name__ == "__main__":
    main()
