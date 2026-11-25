"""Check that the deployed chest radiograph pipeline reproduces the evaluated disease decisions.

Runs the full CXR handler (the code path of a real analysis: raster decoding, anatomy, lesion model, triage, disease
ensemble, findings) on a random sample of NIH ChestX-ray14 *test* images and compares, per image and category,
the reported findings with the decisions recomputed from the evaluation cache (``cxr_disease_scores.npz``) and the
configuration (``cxr_disease_v1.json``). Differences come from batched mixed-precision scoring in the evaluation vs
single-image full precision in the pipeline; they are counted, not hidden. Also reports agreement with the NIH
labels on the same sample.

Usage (from backend/): PYTHONPATH=.:../scripts MEDVISION_DATA_DIR=<tmp dir> python ../scripts/verify_cxr_pipeline_consistency.py [n]
Writes data/evaluations/cxr_disease_pipeline_consistency.json.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import evaluate_cxr_diseases as ev
import numpy as np

from app.ai import cxr_disease
from app.imaging import io as mio
from app.pipeline import cxr_handler
from app.pipeline.context import Context, SeriesData
from eval_common import ROOT, environment, write_result


def main(n: int) -> None:
    F = np.load(ev.CACHE, allow_pickle=False)
    cfg = cxr_disease.load_config()
    cats = list(cfg["categories"])
    members = list(cfg["models"])
    names = list(F["nih_names"])
    test_idx = np.flatnonzero(F["nih_test"])
    rng = np.random.default_rng(0)
    sample = sorted(rng.choice(test_idx, size=min(n, len(test_idx)), replace=False).tolist())
    items, _, _ = ev.nih_index()
    lookup = {Path(nm).name: (z, nm) for z, nm in items}
    Fd = {k: F[k] for k in F.files}
    exp = {c: ev.category_score(Fd, "nih", members, c) >= cfg["categories"][c]["threshold"] for c in cats}
    gated = cfg["policy"] == "gated"
    agree = {c: 0 for c in cats}
    overall_agree = 0
    label_hits = {c: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for c in cats}
    diffs = []
    for k, i in enumerate(sample):
        z, nm = lookup[names[i]]
        with zipfile.ZipFile(z) as zf:
            data = zf.read(nm)
        d = mio._decode_raster(names[i], data)
        s = SeriesData(
            id="S1", label=names[i], ndim=2, image=d.image, affine=np.eye(3), spacing=[1.0, 1.0], meta={}
        )
        ctx = Context(
            analysis_id=f"chk{k}", owner_id="consistency", study_id="nih", modality="CXR", series=[s]
        )
        cxr_handler.handle_cxr(ctx)
        got = {
            c: any(f.info_key == f"cxr:disease:{c}" and f.status == "suspected" for f in ctx.findings)
            for c in cats
        }
        tri = str(F["nih_triage_cat"][i])
        want = {c: bool(exp[c][i]) and not (gated and tri == "normal") for c in cats}
        want_overall = "abnormal" if any(want.values()) or tri == "abnormal" else tri
        overall_agree += int(ctx.assessment.category == want_overall)
        for c in cats:
            agree[c] += int(got[c] == want[c])
            y = int(ev.truth(Fd, np.arange(len(names)) == i, c)[0])
            key = ("tp" if got[c] else "fn") if y else ("fp" if got[c] else "tn")
            label_hits[c][key] += 1
        if got != want or ctx.assessment.category != want_overall:
            diffs.append({"image": names[i], "pipeline": ctx.assessment.category, "evaluation": want_overall,
                          "categories": {c: [got[c], want[c]] for c in cats if got[c] != want[c]}})  # fmt: skip
        if (k + 1) % 25 == 0:
            print(f"{k + 1}/{len(sample)}", flush=True)
    m = len(sample)
    payload = {
        "task": "Deployed CXR pipeline vs evaluated decisions (NIH ChestX-ray14 test sample)",
        "dataset": "NIH ChestX-ray14 official test split, random sample (seed 0)",
        "n": m,
        "independent_of_training_data": True,
        "metrics": {
            "overall_assessment_agreement": round(overall_agree / m, 4),
            "per_category_decision_agreement": {c: round(agree[c] / m, 4) for c in cats},
            "pipeline_vs_nih_labels_on_sample": label_hits,
        },
        "differences": diffs,
        "notes": [
            "Evaluation scores were computed in batches with fp16 autocast on GPU; the pipeline scores one image in "
            "full precision, so scores near a threshold can fall on the other side."
        ],  # fmt: skip
        "environment": environment(),
    }
    write_result("cxr_disease_pipeline_consistency.json", payload)
    print(json.dumps(payload["metrics"], indent=1))
    print(f"{len(diffs)} images differ; written to {ROOT / 'data' / 'evaluations'}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
