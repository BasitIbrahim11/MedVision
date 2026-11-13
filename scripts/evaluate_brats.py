"""Dice of the MONAI BraTS SegResNet through MedVision's adapter on MSD Task01 BrainTumour.

IMPORTANT: MSD Task01 is drawn from the BraTS 2016/2017 cohorts, which are contained in the
BraTS 2018 training data the bundle was trained/validated on. This is therefore a
*reproduction / integration check* (does MedVision's preprocessing, channel mapping and
orientation handling reproduce the published performance?), NOT an independent estimate of
generalisation. It is reported with `independent_of_training_data: false`.

Data: https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar -> data/datasets/msd
MSD channels: 0 FLAIR, 1 T1w, 2 T1gd, 3 T2w. Labels: 1 oedema, 2 non-enhancing tumour, 3 enhancing.
BraTS regions: WT = labels {1,2,3}; TC = {2,3}; ET = {3}.
"""

from __future__ import annotations

import argparse
import time

import nibabel as nib
import numpy as np

from app.ai import mri_brats
from eval_common import DATASETS, bootstrap_ci, dice, write_result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    base = DATASETS / "msd" / "Task01_BrainTumour"
    cases = sorted((base / "imagesTr").glob("BRATS_*.nii.gz"))
    cases = [
        cases[i]
        for i in np.random.default_rng(0).choice(len(cases), size=min(args.n, len(cases)), replace=False)
    ]
    rows = []
    for i, path in enumerate(cases):
        img = nib.as_closest_canonical(nib.load(path))
        data = np.asarray(img.dataobj, dtype=np.float32)
        lab = np.asarray(nib.as_closest_canonical(nib.load(base / "labelsTr" / path.name)).dataobj)
        spacing = [float(v) for v in img.header.get_zooms()[:3]]
        vols = [data[..., 2], data[..., 1], data[..., 3], data[..., 0]]  # -> T1c, T1, T2, FLAIR
        problems = mri_brats.preflight(vols, [spacing] * 4)
        t0 = time.perf_counter()
        pred, stats = mri_brats.segment(vols, spacing)
        secs = time.perf_counter() - t0
        regions = {
            "WT": (pred > 0, lab > 0),
            "TC": ((pred == 1) | (pred == 3), (lab == 2) | (lab == 3)),
            "ET": (pred == 3, lab == 3),
        }
        row = {
            "case": path.name,
            "seconds": round(secs, 2),
            "device": stats["device"],
            "peak_vram_mb": stats.get("peak_vram_mb"),
            "preflight_problems": problems,
        }
        for name, (p, g) in regions.items():
            row[f"dice_{name}"] = dice(p, g)
        row["wt_volume_ml_pred"] = round(float((pred > 0).sum() * np.prod(spacing) / 1000), 2)
        row["wt_volume_ml_ref"] = round(float((lab > 0).sum() * np.prod(spacing) / 1000), 2)
        rows.append(row)
        print(
            f"[{i + 1}/{len(cases)}] {path.name} WT {row['dice_WT']:.3f} TC {row['dice_TC']:.3f} "
            f"ET {row['dice_ET']:.3f} {secs:.1f}s",
            flush=True,
        )
    metrics = {}
    for r in ("WT", "TC", "ET"):
        d = np.array([row[f"dice_{r}"] for row in rows])
        metrics[f"dice_{r}_mean"] = round(float(d.mean()), 4)
        metrics[f"dice_{r}_mean_95ci"] = bootstrap_ci(d)
        metrics[f"dice_{r}_median"] = round(float(np.median(d)), 4)
    vp = np.array([r["wt_volume_ml_pred"] for r in rows])
    vr = np.array([r["wt_volume_ml_ref"] for r in rows])
    metrics["wt_volume_mean_abs_error_ml"] = round(float(np.mean(np.abs(vp - vr))), 2)
    metrics["mean_seconds_per_case"] = round(float(np.mean([r["seconds"] for r in rows])), 2)
    write_result(
        "mri_brats_msd_task01.json",
        {
            "model_id": "monai-brats-segresnet",
            "task": "Glioma sub-region segmentation (WT/TC/ET Dice)",
            "dataset": f"MSD Task01 BrainTumour, {len(rows)} randomly sampled training cases (seed 0)",
            "dataset_url": "http://medicaldecathlon.com/",
            "independent_of_training_data": False,
            "n": len(rows),
            "metrics": metrics,
            "notes": [
                "MSD Task01 overlaps the BraTS 2018 data used to train/validate this model: this verifies MedVision's "
                "integration (channel order, orientation, normalisation), it does not measure generalisation.",
                "Published validation Dice (bundle README): TC 0.8559, WT 0.9026, ET 0.7905.",
                "Dice = 2|A∩B| / (|A|+|B|) per case; 95% CI by bootstrap over cases.",
            ],
            "per_case": rows,
        },
    )


if __name__ == "__main__":
    main()
