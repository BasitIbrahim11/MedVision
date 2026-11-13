"""Experiment (REJECTED component): autoencoder reconstruction error as a chest X-ray OOD gate.

Result: AUROC 0.43 for CXR vs non-CXR images - worse than chance (colour images converted to
grey reconstruct *better* than real CXRs). The gate was therefore removed from MedVision; CXR
input validation relies on the BiomedCLIP modality check (scripts/evaluate_modality.py).
This script is kept so the decision is reproducible.

The candidate gate rejected an image when its reconstruction MSE exceeds a threshold. The threshold is
set at the 99th percentile of in-distribution errors on a *calibration* set and then tested on
held-out in-distribution and out-of-distribution images:

  calibration ID : Montgomery CXRs (138) + PneumoniaMNIST validation (524)
  test ID        : PneumoniaMNIST test (624)
  test OOD       : MedMNIST BreastMNIST (ultrasound), OrganAMNIST (abdominal CT), DermaMNIST,
                   BloodMNIST (microscopy), RetinaMNIST (fundus) - up to 300 test images each

Output: data/evaluations/cxr_ood_calibration.json (documentation only; not used by the app).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from PIL import Image
from sklearn.metrics import roc_auc_score

from app.ai import cxr
from app.core.config import get_settings
from eval_common import DATASETS, write_result

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AE = xrv.autoencoders.ResNetAE(
    weights="101-elastic", cache_dir=str(get_settings().model_dir / "torchxrayvision")
)
AE = AE.to(DEVICE).eval()


def reconstruction_error(inp: cxr.CxrInput) -> float:
    x = cxr._resize_t(inp.xrv, 224).to(DEVICE)
    with torch.no_grad():
        return float(F.mse_loss(AE(x)["out"], x).item())


OOD_SETS = {
    "breastmnist_224": "ultrasound",
    "organamnist_128": "abdominal CT",
    "dermamnist_128": "dermatology",
    "bloodmnist_128": "blood microscopy",
    "retinamnist_224": "retinal fundus",
}


def errors(images) -> list[float]:
    out = []
    for img in images:
        arr = img.astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(-1)
        out.append(reconstruction_error(cxr.prepare(arr)))
    return out


def main() -> None:
    mont = [
        np.asarray(Image.open(p)).astype(np.float32)
        for p in sorted((DATASETS / "montgomery" / "MontgomerySet" / "CXR_png").glob("*.png"))
    ]
    pm = np.load(DATASETS / "medmnist" / "pneumoniamnist_224.npz")
    calib = errors(mont) + errors(pm["val_images"])
    threshold = float(np.percentile(calib, 99))
    test_id = errors(pm["test_images"])
    rng = np.random.default_rng(0)
    ood_results, all_ood = {}, []
    for name, desc in OOD_SETS.items():
        path = DATASETS / "medmnist" / f"{name}.npz"
        if not path.exists():
            continue
        imgs = np.load(path)["test_images"]
        imgs = imgs[rng.choice(len(imgs), size=min(300, len(imgs)), replace=False)]
        e = errors(imgs)
        all_ood.extend(e)
        ood_results[desc] = {
            "n": len(e),
            "rejected_fraction": round(float(np.mean(np.array(e) > threshold)), 4),
        }
        print(desc, ood_results[desc])
    y = np.r_[np.zeros(len(test_id)), np.ones(len(all_ood))]
    s = np.r_[test_id, all_ood]
    write_result(
        "cxr_ood_calibration.json",
        {
            "model_id": "xrv-resnet-ae-101-elastic",
            "task": "Out-of-distribution gate for the chest X-ray classifier (REJECTED - not used by the app)",
            "dataset": "Montgomery + PneumoniaMNIST (in-distribution); MedMNIST non-CXR sets (out-of-distribution)",
            "independent_of_training_data": True,
            "n": int(len(calib) + len(s)),
            "threshold": threshold,
            "description": "99th percentile of reconstruction MSE on 662 in-distribution calibration CXRs",
            "metrics": {
                "threshold_mse": round(threshold, 2),
                "test_in_distribution_false_rejection_rate": round(
                    float(np.mean(np.array(test_id) > threshold)), 4
                ),
                "ood_rejection_rate_overall": round(float(np.mean(np.array(all_ood) > threshold)), 4),
                "auroc_id_vs_ood": round(float(roc_auc_score(y, s)), 4),
                **{
                    f"ood_rejected_{k.replace(' ', '_')}": v["rejected_fraction"]
                    for k, v in ood_results.items()
                },
            },
            "notes": [
                "Low-resolution MedMNIST images (128-224 px) stand in for real out-of-domain uploads.",
                "The gate detects inputs unlike frontal CXRs; it cannot detect CXRs that are merely unusual "
                "(e.g. paediatric, post-operative) - those can still pass and be misclassified.",
            ],
            "per_set": ood_results,
        },
    )


if __name__ == "__main__":
    main()
