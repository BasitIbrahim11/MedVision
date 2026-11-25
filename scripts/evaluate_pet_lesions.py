"""Per-scan 3D evaluation and operating point of the PET lesion model (pet_lesion_segment_v2), on whole volumes.

Every validation and test patient's full PET volume goes through exactly the deployed path (app.ai.pet_lesion:
normalise -> 2.5D slices -> probabilities -> back to the original voxel grid -> connected regions). Expert tumour
outlines are split into 3D connected lesions.

Operating point (validation patients only): the region cut-off (peak probability a region must reach) and minimum
region volume that maximise the MEAN PER-SCAN lesion F1 (lesions found vs regions drawn on no lesion, per scan).
v1 pooled lesions over all validation scans, so one patient with ~1,000 lesions decided the operating point (no
filtering; 24 false regions per validation scan) and v1 failed the rule on test (precision 0.38): v2 averages per scan.
The v1 test patients were seen once; v2 is reported on all test patients and on those added after v1 ("fresh").

Pre-specified reporting rule, evaluated once on the TEST patients: the model is deployed as a localiser when the
lesion-level precision (drawn regions that overlap an expert lesion) is >= 0.50 AND lesions are found on >= 70 % of
test scans. Otherwise it is not used for findings.

Metrics: lesion sensitivity (share of expert lesions overlapped by a drawn region; also for lesions >= 1 mL),
false regions per scan, scans with >= 1 lesion found, Dice per scan (drawn vs expert voxels), autoPET false-positive
and false-negative volumes (mL). All studies contain tumour (autoPET-III-Lite), so tumour-free scans are not tested.

Writes region_min_score / min_volume_ml / region_validation into data/models/medvision/pet_lesion_segment_v2.json
and data/evaluations/pet_lesion_regions_v2.json.
Run: PYTHONPATH=backend:scripts backend/.venv/bin/python -W ignore scripts/evaluate_pet_lesions.py
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy import ndimage
from specialist_data import load_pet_case, pet_cases

from app.ai import pet_lesion as pl
from app.ai import specialist as sp
from eval_common import EVAL_DIR, write_result

CUTS = [round(c, 2) for c in np.arange(0.5, 0.991, 0.02)]
MIN_VOL = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
RULE = {"precision": 0.50, "scans_with_lesion_found": 0.70}
# the test patients already scored with v1 (their results were seen): the rest of the test split is "fresh"
V1_TEST = set(json.loads((EVAL_DIR / "pet_v1_test_patients.json").read_text())["patients"])


def scan(c: dict, net, cfg: dict, device: str) -> dict:
    """Candidate regions (peak, volume, overlaps expert?, mask) and expert lesions of one patient's volume."""
    vol, mask, spacing = load_pet_case(c)
    enc, g, ref = pl.normalise(vol, spacing)
    prob = pl.from_grid(pl.predict(net, enc, cfg, device), g)
    vox_ml = float(np.prod(spacing)) / 1000.0
    lab, n = ndimage.label(prob >= sp.pixel_threshold(cfg))
    regs = []
    if n:
        idx = range(1, n + 1)
        peaks = ndimage.maximum(prob, lab, idx)
        sizes = ndimage.sum(np.ones_like(prob), lab, idx)
        inter = ndimage.sum(mask.astype(np.float32), lab, idx)  # expert voxels inside each region
        regs = [{"peak": float(peaks[i]), "ml": float(sizes[i]) * vox_ml, "vox": float(sizes[i]), "inter": float(inter[i]),
                 "hit": inter[i] > 0, "label": i + 1} for i in range(n)]  # fmt: skip
    glab, gn = ndimage.label(mask)
    gsize = ndimage.sum(np.ones_like(prob), glab, range(1, gn + 1)) * vox_ml if gn else []
    # which region labels touch each expert lesion
    touch = [set(np.unique(lab[glab == j + 1])) - {0} for j in range(gn)]
    # regions are disjoint, so per-region voxel counts give the exact Dice for any subset of kept regions
    return {
        "regs": regs,
        "lesions_ml": [float(v) for v in gsize],
        "touch": touch,
        "mask_vox": float(mask.sum()),
    }


def scan_f1(scans: list[dict], cut: float, min_ml: float) -> float:
    """Mean over scans of the per-scan lesion F1 (each patient weighs the same)."""
    return float(np.mean([rates([s], cut, min_ml)["lesion_f1"] for s in scans]))


def rates(scans: list[dict], cut: float, min_ml: float) -> dict:
    found = big_found = big_n = drawn = true_drawn = scans_found = 0
    dices, fp_ml, fn_ml, lesions = [], [], [], 0
    for s in scans:
        kept = {r["label"] for r in s["regs"] if r["peak"] >= cut and r["ml"] >= min_ml}
        kept_hit = {r["label"] for r in s["regs"] if r["label"] in kept and r["hit"]}
        drawn += len(kept)
        true_drawn += len(kept_hit)
        f = [bool(t & kept) for t in s["touch"]]
        found += sum(f)
        lesions += len(f)
        big = [fi for fi, ml in zip(f, s["lesions_ml"], strict=True) if ml >= 1.0]
        big_found, big_n = big_found + sum(big), big_n + len(big)
        scans_found += any(f)
        inter = sum(r["inter"] for r in s["regs"] if r["label"] in kept)
        size = sum(r["vox"] for r in s["regs"] if r["label"] in kept)
        dices.append(float(2 * inter / max(size + s["mask_vox"], 1)))
        fp_ml.append(float(sum(r["ml"] for r in s["regs"] if r["label"] in kept and not r["hit"])))
        fn_ml.append(float(sum(ml for fi, ml in zip(f, s["lesions_ml"], strict=True) if not fi)))
    sens = found / max(lesions, 1)
    prec = true_drawn / drawn if drawn else 0.0
    return {
        "scans": len(scans),
        "expert_lesions": lesions,
        "lesion_sensitivity": round(sens, 4),
        "lesion_sensitivity_ge_1ml": round(big_found / max(big_n, 1), 4),
        "regions_drawn": drawn,
        "region_precision": round(prec, 4),
        "false_regions_per_scan": round((drawn - true_drawn) / max(len(scans), 1), 3),
        "scans_with_lesion_found": round(scans_found / max(len(scans), 1), 4),
        "dice_per_scan_mean": round(float(np.mean(dices)), 4),
        "dice_per_scan_median": round(float(np.median(dices)), 4),
        "false_positive_volume_ml_mean": round(float(np.mean(fp_ml)), 2),
        "false_negative_volume_ml_mean": round(float(np.mean(fn_ml)), 2),
        "lesion_f1": round(2 * sens * prec / max(sens + prec, 1e-9), 4),
    }


def main() -> None:
    cfg = sp.load_config(pl.NAME)
    net, device, _ = sp._model(pl.NAME)
    cases = pet_cases()
    t0 = time.time()
    by = {k: [scan(c, net, cfg, device) for c in cases if c["split"] == k] for k in ("val", "test")}
    print("scanned", {k: len(v) for k, v in by.items()}, round(time.time() - t0), "s", flush=True)
    sweep = {(c, v): scan_f1(by["val"], c, v) for c in CUTS for v in MIN_VOL}
    cut, min_ml = max(sweep, key=lambda k: (sweep[k], k[0]))
    val = rates(by["val"], cut, min_ml) | {"mean_scan_f1": round(sweep[(cut, min_ml)], 4)}
    test = rates(by["test"], cut, min_ml) | {"mean_scan_f1": round(scan_f1(by["test"], cut, min_ml), 4)}
    fresh = [
        s
        for c, s in zip([c for c in cases if c["split"] == "test"], by["test"], strict=True)
        if c["patient"] not in V1_TEST
    ]
    test_fresh = rates(fresh, cut, min_ml) if fresh else None
    deploy = (
        test["region_precision"] >= RULE["precision"]
        and test["scans_with_lesion_found"] >= RULE["scans_with_lesion_found"]
    )
    print(
        "val",
        json.dumps(val),
        "\ntest",
        json.dumps(test),
        "\nfresh",
        json.dumps(test_fresh),
        "\ndeploy",
        deploy,
        flush=True,
    )
    path = sp.config_path(pl.NAME)
    full = json.loads(path.read_text())
    full["region_min_score"], full["min_volume_ml"] = cut, min_ml
    full["region_validation"] = test
    full["deployed"] = deploy
    path.write_text(json.dumps(full, indent=2))
    write_result(
        "pet_lesion_regions_v2.json",
        {
            "model_id": cfg["id"],
            "task": "FDG PET tumour outlines per scan in 3D (whole volumes through the deployed preprocessing)",
            "protocol": __doc__.split("Writes")[0].strip(),
            "metrics": {
                "operating_point": {
                    "region_min_score": cut,
                    "min_volume_ml": min_ml,
                    "pixel_threshold": sp.pixel_threshold(cfg),
                },
                "validation": val,
                "test": test,
                "test_fresh_patients_not_seen_in_v1": test_fresh,
                "test_at_pixel_threshold_only": rates(by["test"], 0.0, 0.0),
                "reporting_rule": RULE,
                "deployed": deploy,
            },
        },
    )


if __name__ == "__main__":
    main()
