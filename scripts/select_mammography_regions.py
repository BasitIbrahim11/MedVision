"""Region-level operating point of the mammography lesion model, chosen on VALIDATION mammograms only.

Why: at its pixel threshold the model (train_specialist.py mammography_lesion_segment_v1) found 81 % of test masses but
also drew a mass region on 68 % of test mammograms without a mass, and a calcification region on 98 % of mammograms
without calcifications. Each outlined region is therefore scored by its highest pixel probability and kept only above
a per-class cut-off. Pre-specified rule: the cut-off maximises (images with the lesion found - lesion-free images with
a false region) on validation; a class is reported only if that difference is >= 0.30 on TEST (evaluated once).
"Lesion-free" means a CBIS-DDSM mammogram whose lesions are of the other type: every CBIS-DDSM image contains a lesion,
so behaviour on normal screening mammograms is NOT measured. TEST means the patient-disjoint part of the official test
list: the official mass and calcification splits share 25 patients, whose 39 test images are reported separately
(first version of this script scored them too: mass 60.4 % / 25.3 %, calcification 43.7 % / 18.8 %).

Writes region_min_score / not_reported into data/models/medvision/mammography_lesion_segment_v1.json and
data/evaluations/mammography_lesion_regions_v1.json.
Run: PYTHONPATH=backend:scripts backend/.venv/bin/python -W ignore scripts/select_mammography_regions.py
"""

from __future__ import annotations

import json

import numpy as np
from scipy import ndimage
from specialist_data import cbis_train_patients, mammography_cases, mammography_lesions

from app.ai import specialist as sp
from eval_common import write_result

NAME = "mammography_lesion_segment_v1"
MIN_TEST_J = 0.30


def regions(prob: np.ndarray, thr: float, min_px: float) -> list[tuple[float, np.ndarray]]:
    lab, n = ndimage.label(prob >= thr)
    if not n:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    peaks = ndimage.maximum(prob, lab, range(1, n + 1))
    return [(float(peaks[i]), lab == i + 1) for i in range(n) if sizes[i] >= min_px]


def score_split(maps: np.ndarray, masks: np.ndarray, ci: int, thr: float, min_px: float) -> list[dict]:
    """Per image: regions (peak score, overlaps expert outline?) and whether the image has this lesion type."""
    out = []
    for p, m in zip(maps[:, ci], masks[:, ci], strict=True):
        regs = [(s, bool((r & m).any())) for s, r in regions(p, thr, min_px)]
        out.append({"has": bool(m.any()), "regs": regs})
    return out


def rates(items: list[dict], cut: float) -> dict:
    pos = [i for i in items if i["has"]]
    neg = [i for i in items if not i["has"]]
    found = np.mean([any(s >= cut and hit for s, hit in i["regs"]) for i in pos]) if pos else float("nan")
    false = np.mean([any(s >= cut for s, _ in i["regs"]) for i in neg]) if neg else float("nan")
    kept = [hit for i in items for s, hit in i["regs"] if s >= cut]
    return {
        "n_with_lesion": len(pos),
        "n_lesion_free": len(neg),
        "lesion_found_rate": round(float(found), 4),
        "false_region_rate_on_lesion_free": round(float(false), 4),
        "regions_kept": len(kept),
        "region_precision": round(float(np.mean(kept)), 4) if kept else None,
        "j": round(float(found - false), 4),
    }


def predict(net, x: np.ndarray, cfg: dict, device: str) -> np.ndarray:
    return np.concatenate([sp.segment_batch(net, x[s : s + 8], cfg, device) for s in range(0, len(x), 8)])


def main() -> None:
    cfg = sp.load_config(NAME)
    d = mammography_lesions()
    net, device, _ = sp._model(NAME)
    size = cfg["input"]["size"]
    min_px = cfg.get("min_region_fraction", 0.0005) * size * size
    result, chosen, not_reported = {}, {}, {}
    pv, pt = predict(net, d["val"]["x"], cfg, device), predict(net, d["test"]["x"], cfg, device)
    keys, cases = mammography_cases()  # same order as the cached test images
    train_pats = cbis_train_patients()
    independent = [cases[k]["patient"] not in train_pats for k in keys if cases[k]["split"] == "test"]
    assert len(independent) == len(pt), (len(independent), len(pt))
    for ci, cls in enumerate(cfg["classes"]):
        thr = sp.pixel_threshold(cfg, cls)
        val = score_split(pv, d["val"]["mask"], ci, thr, min_px)
        test_all = score_split(pt, d["test"]["mask"], ci, thr, min_px)
        test = [t for t, ok in zip(test_all, independent, strict=True) if ok]
        grid = np.round(np.arange(thr, 0.991, 0.01), 2)
        sweep = {float(c): rates(val, c) for c in grid}
        cut = max(sweep, key=lambda c: sweep[c]["j"])
        t = rates(test, cut)
        chosen[cls] = cut
        result[cls] = {
            "cut_off": cut,
            "validation": sweep[cut],
            "test": t,
            "test_at_pixel_threshold_only": rates(test, thr),
            "test_including_patients_in_training": rates(test_all, cut),
        }
        if t["j"] < MIN_TEST_J:
            not_reported[cls] = (
                f"test: {t['lesion_found_rate']:.0%} of lesions found but a false region on "
                f"{t['false_region_rate_on_lesion_free']:.0%} of mammograms without this lesion type"
            )
        print(cls, json.dumps(result[cls]))
    path = sp.config_path(NAME)
    full = json.loads(path.read_text())
    full["region_min_score"] = {c: v for c, v in chosen.items() if c not in not_reported}
    full["not_reported"] = not_reported
    full["region_validation"] = {c: result[c]["test"] for c in chosen if c not in not_reported}
    path.write_text(json.dumps(full, indent=2))
    write_result(
        "mammography_lesion_regions_v1.json",
        {
            "model_id": cfg["id"],
            "task": "Region-level operating point of the mammography lesion outlines (mass, calcification cluster)",
            "dataset": d["provenance"],
            "split": d["split_note"],
            "protocol": __doc__.split("Why:")[1].split("Writes")[0].strip(),
            "metrics": {
                "test_images": {
                    "patient_disjoint": int(sum(independent)),
                    "excluded_patients_in_training": int(len(independent) - sum(independent)),
                },
                "per_class": result,
                "reported": [c for c in cfg["classes"] if c not in not_reported],
                "not_reported": not_reported,
            },  # fmt: skip
        },
    )


if __name__ == "__main__":
    main()
