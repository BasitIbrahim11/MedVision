"""Disease-level decision for abstained classifications, chosen on VALIDATION data only.

Why: a classifier abstains ("Indeterminate") when its top class is below the validated abstention cut-off, even when
every likely class is a disease (e.g. oesophagitis vs Barrett's oesophagus): the specific class is uncertain but the
image is clearly abnormal. For images the class-level decision abstains on, the summed probability of the abnormal
classes, P(abnormal), is compared with two cut-offs:

* P(abnormal) >= hi -> "abnormality present, type uncertain" (the candidate diseases are named, none is asserted);
* P(abnormal) <= lo -> "no abnormality identified";
* otherwise the result stays indeterminate.

hi is the smallest cut-off whose precision (truly abnormal among abstained validation images at or above it) is
>= 0.95; lo the largest whose negative predictive value is >= 0.95; each needs >= 15 validation images on its side.
Pre-specified rule, evaluated once on TEST: a side is used only if its test precision / NPV is >= 0.90.

Writes ``disease_level`` into each classifier config and data/evaluations/disease_level_v1.json.
Run: PYTHONPATH=backend:scripts backend/.venv/bin/python -W ignore scripts/select_disease_level.py
"""

from __future__ import annotations

import json

import numpy as np
import specialist_data as sd
from train_specialist import DEVICE, probs_of

from app.ai import specialist as sp
from app.pipeline.specialist import SPECS
from eval_common import write_result

TARGET, MIN_N, TEST_MIN = 0.95, 15, 0.90


def abnormal_classes(stem: str) -> list[int]:
    cfg = sp.load_config(stem)
    labels = SPECS[stem].labels
    is_abn = lambda lab: lab.abnormal_study if lab.abnormal_study is not None else lab.kind == "disease"  # noqa: E731
    return [i for i, c in enumerate(cfg["classes"]) if is_abn(labels[c])]


def side_rates(pa: np.ndarray, y: np.ndarray, hi: float | None, lo: float | None) -> dict:
    out = {"abstained": int(len(pa))}
    if hi is not None:
        m = pa >= hi
        out["abnormal_side"] = {
            "n": int(m.sum()),
            "precision": round(float(y[m].mean()), 4) if m.any() else None,
        }
    if lo is not None:
        m = pa <= lo
        out["normal_side"] = {"n": int(m.sum()), "npv": round(float(1 - y[m].mean()), 4) if m.any() else None}
    return out


def main() -> None:
    report = {}
    for stem in sorted(SPECS):
        cfg = sp.load_config(stem) if sp.available(stem) else None
        if (
            not cfg
            or cfg.get("kind") != "classify"
            or cfg.get("report_level") == "group"
            or stem not in sd.TASKS
        ):
            continue
        abn = abnormal_classes(stem)
        if not abn or len(abn) == len(cfg["classes"]):
            continue  # nothing to separate (all disease, or no disease class)
        data = sd.TASKS[stem].prepare()
        net, _, _ = sp._model(stem)
        thr = cfg["decision"]["abstain_below"]
        res = {}
        for split in ("val", "test"):
            p = probs_of(net, data[split]["x"], cfg)
            keep = p.max(1) < thr  # the images the class-level decision abstains on
            res[split] = (p[keep][:, abn].sum(1), np.isin(data[split]["y"][keep], abn).astype(float))
        pa, y = res["val"]
        grid = np.round(np.arange(0.5, 1.0, 0.01), 2)
        his = [t for t in grid if (pa >= t).sum() >= MIN_N and y[pa >= t].mean() >= TARGET]
        los = [t for t in 1 - grid if (pa <= t).sum() >= MIN_N and (1 - y[pa <= t]).mean() >= TARGET]
        hi, lo = (min(his) if his else None), (max(los) if los else None)
        t = side_rates(*res["test"], hi, lo)
        use_hi = hi is not None and (t.get("abnormal_side", {}).get("precision") or 0) >= TEST_MIN
        use_lo = lo is not None and (t.get("normal_side", {}).get("npv") or 0) >= TEST_MIN
        entry = {"abnormal_at_or_above": float(hi) if use_hi else None, "normal_at_or_below": float(lo) if use_lo else None,
                 "validation": side_rates(pa, y, hi, lo), "test": t, "candidates": {"hi": hi, "lo": lo}}  # fmt: skip
        report[stem] = entry
        print(stem, json.dumps(entry), flush=True)
        path = sp.config_path(stem)
        full = json.loads(path.read_text())
        full["disease_level"] = {k: entry[k] for k in ("abnormal_at_or_above", "normal_at_or_below", "test")}
        path.write_text(json.dumps(full, indent=2))
    write_result(
        "disease_level_v1.json",
        {
            "task": "Disease-level (abnormal vs normal) decision for images the class-level decision abstains on",
            "protocol": __doc__.split("Writes")[0].strip(),
            "device": DEVICE,
            "metrics": report,
        },
    )


if __name__ == "__main__":
    main()
