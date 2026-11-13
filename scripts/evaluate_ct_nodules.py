"""Independent FROC evaluation of the MONAI lung nodule detector on LUNA16 subset0.

subset0 (89 scans, 67 with nodules) is the LUNA16 fold-0 split that the bundle's
authors held out from training (they used it for validation / model selection).
The detector runs through MedVision's own adapter (app.ai.ct_nodule.detect) on volumes
loaded exactly as an upload would be (canonical RAS), so this measures the system as
deployed rather than the bundle in isolation.

Hit criterion (LUNA16 challenge): a detection is a true positive when its centre lies
within the radius of a reference nodule (annotations.csv, nodules >= 3 mm agreed by
>= 3 of 4 radiologists). Each nodule counts once; extra hits on the same nodule are ignored.
CPM = mean sensitivity at 1/8, 1/4, 1/2, 1, 2, 4, 8 false positives per scan.

Data: https://zenodo.org/records/3723295 (subset0.zip, annotations.csv) -> data/datasets/luna16
"""

from __future__ import annotations

import csv
import time
from collections import defaultdict

import nibabel as nib
import numpy as np
import SimpleITK as sitk

from app.ai import ct_nodule
from eval_common import DATASETS, write_result

FP_RATES = [0.125, 0.25, 0.5, 1, 2, 4, 8]


def load_mhd(path) -> tuple[np.ndarray, np.ndarray]:
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32).transpose(2, 1, 0)  # -> (x, y, z) == (i, j, k)
    sp = np.array(img.GetSpacing())
    direction = np.array(img.GetDirection()).reshape(3, 3)
    aff_lps = np.eye(4)
    aff_lps[:3, :3] = direction * sp
    aff_lps[:3, 3] = img.GetOrigin()
    aff_ras = np.diag([-1.0, -1.0, 1.0, 1.0]) @ aff_lps
    can = nib.as_closest_canonical(nib.Nifti1Image(arr, aff_ras))
    return np.asarray(can.dataobj, dtype=np.float32), can.affine


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", type=int, nargs=3, default=list(ct_nodule.PATCH_REDUCED))
    args = ap.parse_args()
    patch = tuple(args.patch)
    deployed = patch == ct_nodule.PATCH_REDUCED  # file name kept for the reduced window
    base = DATASETS / "luna16"
    gt: dict[str, list[tuple[np.ndarray, float]]] = defaultdict(list)
    for r in csv.DictReader(open(base / "annotations.csv")):
        # annotations are LPS world mm (ITK); convert to RAS to match MedVision's convention
        lps = np.array([float(r["coordX"]), float(r["coordY"]), float(r["coordZ"])])
        gt[r["seriesuid"]].append((lps * np.array([-1, -1, 1]), float(r["diameter_mm"])))
    # findings excluded from scoring (official LUNA16 script: hits on them are ignored, not FPs;
    # unknown diameters (-1) use 10 mm)
    excluded: dict[str, list[tuple[np.ndarray, float]]] = defaultdict(list)
    exc_file = base / "evalscript" / "evaluationScript" / "annotations" / "annotations_excluded.csv"
    for r in csv.DictReader(open(exc_file)):
        lps = np.array([float(r["coordX"]), float(r["coordY"]), float(r["coordZ"])])
        d = float(r["diameter_mm"])
        excluded[r["seriesuid"]].append((lps * np.array([-1, -1, 1]), d if d > 0 else 10.0))
    scans = sorted((base / "subset0").glob("*.mhd"))
    detections, times, n_nodules, ignored = (
        [],
        [],
        0,
        0,
    )  # detections: (score, scan, matched_nodule_idx | None)
    per_scan = []
    for i, path in enumerate(scans):
        uid = path.stem
        vol, aff = load_mhd(path)
        t0 = time.perf_counter()
        dets, stats = ct_nodule.detect(vol, aff, min_score=0.02, patch=patch)
        times.append(time.perf_counter() - t0)
        nods = gt.get(uid, [])
        n_nodules += len(nods)
        hit_best: dict[int, float] = {}
        for d in dets:
            c = np.array(d["center_ras_mm"])
            match = None
            for j, (center, diam) in enumerate(nods):
                if np.linalg.norm(c - center) <= diam / 2:
                    match = j
                    break
            if match is None:
                if any(np.linalg.norm(c - center) <= diam / 2 for center, diam in excluded.get(uid, [])):
                    ignored += 1  # irrelevant finding per LUNA16 protocol
                    continue
                detections.append((d["score"], uid, None))
            else:
                hit_best[match] = max(hit_best.get(match, 0.0), d["score"])
        for j, s in hit_best.items():
            detections.append((s, uid, j))
        per_scan.append(
            {
                "uid": uid,
                "nodules": len(nods),
                "detections": len(dets),
                "hits": len(hit_best),
                "device": stats["device"],
                "seconds": round(times[-1], 2),
            }
        )
        print(flush=True, end="")
        print(
            f"[{i + 1}/{len(scans)}] {uid[-12:]}: nodules {len(nods)} hits {len(hit_best)} dets {len(dets)} "
            f"{times[-1]:.1f}s on {stats['device']}"
        )

    n_scans = len(scans)
    scores = np.array([d[0] for d in detections])
    is_tp = np.array([d[2] is not None for d in detections])
    order = np.argsort(-scores)
    tp_cum = np.cumsum(is_tp[order])
    fp_cum = np.cumsum(~is_tp[order])
    sens = tp_cum / n_nodules
    fpps = fp_cum / n_scans
    froc = {}
    for rate in FP_RATES:
        idx = np.where(fpps <= rate)[0]
        froc[str(rate)] = round(float(sens[idx[-1]]) if len(idx) else 0.0, 4)
    cpm = float(np.mean(list(froc.values())))

    def at_threshold(th: float) -> dict:
        sel = scores >= th
        return {
            "sensitivity": round(float(is_tp[sel].sum() / n_nodules), 4),
            "false_positives_per_scan": round(float((~is_tp[sel]).sum() / n_scans), 3),
        }

    nodule_free = [s for s in per_scan if s["nodules"] == 0]

    # scan-level: "does this scan contain a reference nodule?" answered by "any non-excluded detection >= 0.5"
    max_score = {s["uid"]: 0.0 for s in per_scan}
    for sc, uid, _ in detections:
        max_score[uid] = max(max_score[uid], sc)
    y_scan = np.array([int(s["nodules"] > 0) for s in per_scan])
    m_scan = np.array([max_score[s["uid"]] for s in per_scan])
    pred = m_scan >= ct_nodule.DETECT_SCORE
    tp, tn = int((pred & (y_scan == 1)).sum()), int((~pred & (y_scan == 0)).sum())
    from sklearn.metrics import roc_auc_score

    scan_level = {
        "definition": "scan positive if any detection (excluded findings ignored) scores >= 0.5; reference "
        "positive if the scan has >= 1 LUNA16 nodule (>= 3 mm, >= 3 of 4 readers)",
        "positives": int(y_scan.sum()),
        "negatives": int((1 - y_scan).sum()),
        "sensitivity": round(tp / max(int(y_scan.sum()), 1), 4),
        "specificity": round(tn / max(int((1 - y_scan).sum()), 1), 4),
        "accuracy": round((tp + tn) / len(y_scan), 4),
        "auroc_max_detection_score": round(float(roc_auc_score(y_scan, m_scan)), 4),
    }
    for s in per_scan:
        s["max_score"] = round(max_score[s["uid"]], 4)
    write_result(
        "ct_nodule_luna16_subset0.json"
        if deployed
        else f"ct_nodule_luna16_subset0_patch{'x'.join(map(str, args.patch))}.json",
        {
            "model_id": "monai-lung-nodule-retinanet",
            "task": "Lung nodule detection (FROC, LUNA16 hit criterion)",
            "configuration": {
                "sliding_window_patch": list(args.patch),
                "role_in_medvision": "fallback when GPU memory is limited"
                if deployed
                else "default when the GPU has room",
            },
            "dataset": "LUNA16 subset0 (= bundle fold-0 validation split + nodule-free scans)",
            "dataset_url": "https://zenodo.org/records/3723295",
            "independent_of_training_data": True,
            "n": n_scans,
            "metrics": {
                "scans": n_scans,
                "nodules": n_nodules,
                "cpm": round(cpm, 4),
                "froc_sensitivity_at_fp_per_scan": froc,
                "at_display_threshold_0.5": at_threshold(ct_nodule.DETECT_SCORE),
                "at_candidate_threshold_0.3": at_threshold(ct_nodule.CANDIDATE_SCORE),
                "max_sensitivity_at_score_0.02": round(float(is_tp.sum() / n_nodules), 4),
                "mean_seconds_per_scan": round(float(np.mean(times)), 2),
                "detections_ignored_on_excluded_findings": ignored,
                "scan_level_at_0.5": scan_level,
                "nodule_free_scans": len(nodule_free),
                "detections_per_nodule_free_scan_at_0.5": round(
                    float(
                        np.mean(
                            [
                                sum(1 for d in detections if d[1] == s["uid"] and d[0] >= 0.5)
                                for s in nodule_free
                            ]
                        )
                    )
                    if nodule_free
                    else 0.0,
                    3,
                ),
            },
            "notes": [
                "subset0 was never used for training, but it was the authors' validation fold (model selection), "
                "so results may be slightly optimistic relative to truly external data.",
                "Inference used MedVision's adapter (resample 0.703x0.703x1.25 mm, HU window [-1024, 300], AMP on GPU).",
                "Sensitivity counts each reference nodule once. As in the official LUNA16 script, detections on "
                "excluded findings (annotations_excluded.csv: < 3 mm or < 3 readers) are ignored; all other "
                "unmatched detections are false positives.",
            ],
            "per_scan": per_scan,
        },
    )


if __name__ == "__main__":
    main()
