"""Lung segmentation accuracy of the ChestX-Det PSPNet on the NLM Montgomery County set.

Dataset: 138 frontal CXRs with manual lung masks (Jaeger et al., Quant Imaging Med Surg 2014),
https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip -> data/datasets/montgomery.
Not part of ChestX-Det training data (ChestX-Det is derived from NIH ChestX-ray14).

The model runs exactly as in the app (centre crop -> 512 px -> PSPNet, threshold 0.5), and
predictions are compared with ground truth at original resolution inside the crop region
(regions outside the centre crop are not seen by the model and are reported separately).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.ai import cxr
from eval_common import DATASETS, bootstrap_ci, dice, iou, write_result


def main() -> None:
    base = DATASETS / "montgomery" / "MontgomerySet"
    files = sorted((base / "CXR_png").glob("*.png"))
    rows = []
    for f in files:
        img = np.asarray(Image.open(f)).astype(np.float32)
        gt_l = np.asarray(Image.open(base / "ManualMask" / "leftMask" / f.name)) > 0
        gt_r = np.asarray(Image.open(base / "ManualMask" / "rightMask" / f.name)) > 0
        inp = cxr.prepare(img)
        prob, targets, _ = cxr.segment(inp)
        oy, ox, s = inp.crop
        pred = {
            name: cxr._uncrop((prob[targets.index(name)] > 0.5).astype(np.uint8), inp) > 0
            for name in ("Left Lung", "Right Lung")
        }
        crop = np.zeros_like(gt_l)
        crop[oy : oy + s, ox : ox + s] = True
        # Montgomery "leftMask" lies on the image left = patient's right lung (verified via centroids below)
        gt_patient_right, gt_patient_left = gt_l, gt_r
        both_gt = gt_l | gt_r
        both_pred = pred["Left Lung"] | pred["Right Lung"]
        rows.append(
            {
                "file": f.name,
                "dice_both": dice(both_pred, both_gt),
                "iou_both": iou(both_pred, both_gt),
                "dice_right": dice(pred["Right Lung"], gt_patient_right),
                "dice_left": dice(pred["Left Lung"], gt_patient_left),
                "gt_outside_crop_fraction": float((both_gt & ~crop).sum() / max(both_gt.sum(), 1)),
                "gt_left_mask_centroid_x_frac": float(np.where(gt_l)[1].mean() / gt_l.shape[1]),
            }
        )
        print(f"{f.name}: dice {rows[-1]['dice_both']:.3f}")
    d = np.array([r["dice_both"] for r in rows])
    centroid = np.mean([r["gt_left_mask_centroid_x_frac"] for r in rows])
    write_result(
        "cxr_lung_segmentation_montgomery.json",
        {
            "model_id": "xrv-chestxdet-pspnet",
            "task": "Lung field segmentation (both lungs, and per side)",
            "dataset": "NLM Montgomery County CXR set (138 images, manual lung masks)",
            "dataset_url": "https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip",
            "independent_of_training_data": True,
            "n": len(rows),
            "metrics": {
                "dice_both_lungs_mean": round(float(d.mean()), 4),
                "dice_both_lungs_mean_95ci": bootstrap_ci(d),
                "dice_both_lungs_median": round(float(np.median(d)), 4),
                "dice_both_lungs_min": round(float(d.min()), 4),
                "iou_both_lungs_mean": round(float(np.mean([r["iou_both"] for r in rows])), 4),
                "dice_patient_right_lung_mean": round(float(np.mean([r["dice_right"] for r in rows])), 4),
                "dice_patient_left_lung_mean": round(float(np.mean([r["dice_left"] for r in rows])), 4),
                "mean_gt_fraction_outside_centre_crop": round(
                    float(np.mean([r["gt_outside_crop_fraction"] for r in rows])), 4
                ),
            },
            "notes": [
                f"Montgomery 'leftMask' centroid lies at x = {centroid:.2f} of image width (image left), i.e. the "
                "patient's right lung in a PA film; per-side Dice uses that mapping.",
                "Lung tissue outside the square centre crop is never seen by the model and counts as false negative.",
                "Dice = 2|A∩B| / (|A|+|B|); 95% CI by 2000-sample bootstrap over images.",
            ],
            "per_image": rows,
        },
    )


if __name__ == "__main__":
    main()
