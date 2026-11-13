"""Fit, select and evaluate the chest radiograph triage model (normal / indeterminate / abnormal).

Why: the previous decision layer showed a disease label whenever one model crossed its threshold. The
TB-pattern head was trained on one hospital (Shenzhen) and is unreliable elsewhere (Montgomery sensitivity
0.16; confident false positives on clean normal films), and the secondary TorchXRayVision label thresholds
flagged >90 % of external normal films as abnormal.

Model: L2-regularised logistic regression on the outputs of the two image models that already run for every
chest radiograph (no new image model):
* MedVision CXR lesion model: image-level logit (temperature-scaled), peak lesion-pixel logit, any lesion region
  (validated pixel threshold and minimum size), log total region area;
* TorchXRayVision DenseNet121-all: logits of its 18 label scores.

Protocol (pre-specified; nothing is chosen on a test set):
* Fit on Shenzhen VALIDATION (99; held out from lesion-model training so its outputs are not over-fitted) and
  PneumoniaMNIST TRAIN (4708), each dataset weighted equally.
* Regularisation strength, decision threshold and the indeterminate band are chosen on Shenzhen VALIDATION +
  PneumoniaMNIST VALIDATION (mean balanced accuracy; band edges = 95 % sensitivity and 95 % specificity
  operating points).
* Tested once on Shenzhen TEST (internal, 99), Montgomery (external site, 138, never used for anything else)
  and PneumoniaMNIST TEST (external population: children, 624).
* Disease-pattern labels are only shown on films the triage calls abnormal:
  - TB pattern: triage abnormal AND TB-pattern head >= its validated threshold AND no airspace consolidation
    (with consolidation, TB is named as a consideration instead); previous rule: head only;
  - pneumonia pattern (airspace consolidation): triage abnormal AND xrv Consolidation score >= a cut-off chosen
    by Youden's J on PneumoniaMNIST VALIDATION. Measured on every test set (on the TB sets as a false-label
    rate on normal films).

Usage: cd scripts && PYTHONPATH=../backend:. ../backend/.venv/bin/python evaluate_cxr_triage.py
Writes data/models/medvision/cxr_triage_v1.json and data/evaluations/cxr_triage.json.
"""

from __future__ import annotations

import json

import numpy as np
from cxr_triage_features import load
from evaluate_cxr_lesion import binary_metrics, wilson
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from train_cxr_lesion import OUT

from app.ai import cxr_triage
from eval_common import write_result

FIT = ["shenzhen_val", "pneumonia_train"]
SELECT = ["shenzhen_val", "pneumonia_val"]
TEST = {
    "shenzhen_test": "Shenzhen held-out test (adults, TB vs normal; internal site)",
    "montgomery": "Montgomery County (adults, TB vs normal; external site)",
    "pneumonia_test": "PneumoniaMNIST / Kermany test (children, pneumonia vs normal; external population)",
}


def features(F: dict, key: str, cfg: dict) -> np.ndarray:
    les = F[f"{key}_lesion"]
    labels = [str(x) for x in F["xrv_labels"]]
    rows = []
    for lr, xr in zip(les, F[f"{key}_xrv"], strict=True):
        xrv = {lab: float(v) for lab, v in zip(labels, xr, strict=True) if lab}
        rows.append(
            cxr_triage.feature_vector(
                logit=float(lr[0]),
                peak=float(lr[1]),
                n_regions=int(lr[2]),
                region_px=float(lr[3]),
                xrv_scores=xrv,
                temperature=cfg["temperature"],
            )
        )
    return np.array(rows)


def balanced(y: np.ndarray, s: np.ndarray, t: float) -> float:
    pred = s >= t
    return 0.5 * (pred[y == 1].mean() + (~pred[y == 0]).mean())


def three_way(y: np.ndarray, s: np.ndarray, lo: float, hi: float) -> dict:
    abnormal, normal = s >= hi, s < lo
    ind = ~(abnormal | normal)
    det = ~ind
    n = len(y)
    correct = int(((abnormal & (y == 1)) | (normal & (y == 0))).sum())
    return {
        "n": n,
        "abnormal": int(abnormal.sum()),
        "normal": int(normal.sum()),
        "indeterminate": int(ind.sum()),
        "indeterminate_rate": round(float(ind.mean()), 4),
        "accuracy_of_determinate": round(correct / max(int(det.sum()), 1), 4),
        "abnormal_called_normal": int((normal & (y == 1)).sum()),
        "normal_called_abnormal": int((abnormal & (y == 0)).sum()),
        "missed_abnormal_rate": round(float((normal & (y == 1)).sum() / max((y == 1).sum(), 1)), 4),
        "false_abnormal_rate": round(float((abnormal & (y == 0)).sum() / max((y == 0).sum(), 1)), 4),
        "sensitivity_indeterminate_as_flagged": round(float((~normal)[y == 1].mean()), 4),
        "specificity_indeterminate_as_flagged": round(float(normal[y == 0].mean()), 4),
    }


def main() -> None:
    F = load()
    cfg = json.loads((OUT / "cxr_lesion_v1.json").read_text())
    X = {k: features(F, k, cfg) for k in {*FIT, *SELECT, *TEST}}
    y = {k: F[f"{k}_y"].astype(int) for k in X}
    w = np.concatenate([np.full(len(y[k]), 1000 / len(y[k])) for k in FIT])

    def fit(c: float) -> LogisticRegression:
        return LogisticRegression(C=c, max_iter=10000).fit(
            np.vstack([X[k] for k in FIT]), np.concatenate([y[k] for k in FIT]), sample_weight=w
        )

    grid = np.linspace(0.05, 0.95, 181)

    def select_score(model: LogisticRegression) -> tuple[float, float]:
        s = {k: model.predict_proba(X[k])[:, 1] for k in SELECT}
        t = max(grid, key=lambda t: np.mean([balanced(y[k], s[k], t) for k in SELECT]))
        return float(np.mean([balanced(y[k], s[k], t) for k in SELECT])), float(t)

    candidates = {c: select_score(fit(c)) for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)}
    c_best = max(candidates, key=lambda c: candidates[c][0])
    model = fit(c_best)
    thr = candidates[c_best][1]
    sel = {k: model.predict_proba(X[k])[:, 1] for k in SELECT}
    pos = np.concatenate([sel[k][y[k] == 1] for k in SELECT])
    neg = np.concatenate([sel[k][y[k] == 0] for k in SELECT])
    lo = float(min(np.quantile(pos, 0.05), thr))  # 95 % of validation abnormal films score above
    hi = float(max(np.quantile(neg, 0.95), thr))  # 95 % of validation normal films score below

    config = {
        "model_id": cxr_triage.MODEL_ID,
        "version": "1.0",
        "features": cxr_triage.FEATURES,
        "coef": [round(float(v), 6) for v in model.coef_[0]],
        "intercept": round(float(model.intercept_[0]), 6),
        "threshold": round(thr, 4),
        "normal_below": round(lo, 4),
        "abnormal_at_or_above": round(hi, 4),
        "fit_on": "Shenzhen validation (99) + PneumoniaMNIST train (4708), equal dataset weight",
        "selected_on": "Shenzhen validation + PneumoniaMNIST validation (mean balanced accuracy)",
        "regularisation_C": c_best,
    }
    (OUT / "cxr_triage_v1.json").write_text(json.dumps(config, indent=1))

    results, tb, pneumonia = {}, {}, {}
    lesion_thr = cfg["decision_threshold"]
    labels = [str(x) for x in F["xrv_labels"]]
    pv_cons = F["pneumonia_val_xrv"][:, labels.index("Consolidation")]
    cons_cut = float(max(np.unique(pv_cons), key=lambda t: balanced(y["pneumonia_val"], pv_cons, t)))
    config["pneumonia_consolidation_cut"] = round(cons_cut, 4)
    config["tb_rule"] = "triage abnormal AND TB-pattern head >= threshold AND no airspace consolidation"
    (OUT / "cxr_triage_v1.json").write_text(json.dumps(config, indent=1))
    for k, desc in TEST.items():
        s = model.predict_proba(X[k])[:, 1]
        yy = y[k]
        binm = binary_metrics(yy, s, thr, prob=s)
        binm["auroc"] = round(float(roc_auc_score(yy, s)), 4)
        les = F[f"{k}_lesion"]
        p_tb = 1 / (1 + np.exp(-les[:, 0] / cfg["temperature"]))
        old_x = json.loads((OUT / "xrv_label_thresholds.json").read_text())["thresholds"]
        old_any = np.array(
            [
                any(v >= old_x.get(lab, 0.5) for lab, v in zip(labels, row, strict=True) if lab)
                for row in F[f"{k}_xrv"]
            ]
        )
        old_abn = (p_tb >= lesion_thr) | old_any
        results[k] = {
            "description": desc,
            "triage_binary": binm,
            "triage_three_way": three_way(yy, s, lo, hi),
            "previous_rule": {
                "rule": "abnormal if the TB-pattern head or any secondary label crossed its threshold",
                **binary_metrics(yy, old_abn.astype(float), 0.5),
            },
        }
        cons = F[f"{k}_xrv"][:, labels.index("Consolidation")]
        pna = (s >= hi) & (cons >= cons_cut)
        tb_considered = (s >= hi) & (p_tb >= lesion_thr)
        new_tb = tb_considered & ~pna
        if k != "pneumonia_test":
            tb[k] = {
                "previous_rule": {
                    "rule": "TB-pattern head >= threshold",
                    **binary_metrics(yy, p_tb, lesion_thr),
                },
                "new_rule": {
                    "rule": "triage abnormal AND TB-pattern head >= threshold AND no airspace consolidation",
                    **binary_metrics(yy, new_tb.astype(float), 0.5),
                },
                "tb_named_or_considered": {
                    "rule": "triage abnormal AND TB-pattern head >= threshold (label, or consideration under "
                    "consolidation)",
                    **binary_metrics(yy, tb_considered.astype(float), 0.5),
                },
            }
            pneumonia[k] = {
                "pneumonia_label_rate_on_normal_films": round(float(pna[yy == 0].mean()), 4),
                "pneumonia_label_rate_on_tb_films": round(float(pna[yy == 1].mean()), 4),
            }
        else:
            tb[k] = {
                "note": "Pneumonia, not TB: rate at which a TB-pattern label is shown",
                "tb_label_rate_previous": round(float((p_tb >= lesion_thr).mean()), 4),
                "tb_label_rate_new": round(float(new_tb.mean()), 4),
                "tb_label_rate_new_95ci": wilson(int(new_tb.sum()), len(new_tb)),
            }
            pneumonia[k] = {
                "rule": f"triage abnormal AND xrv Consolidation >= {cons_cut:.3f}",
                **binary_metrics(yy, pna.astype(float), 0.5),
            }
    payload = {
        "model_id": cxr_triage.MODEL_ID,
        "task": "Chest radiograph triage: normal / indeterminate / abnormal (any radiographic abnormality)",
        "dataset": "Shenzhen test, Montgomery (external), PneumoniaMNIST test (external population)",
        "independent_of_training_data": True,
        "n": int(sum(len(y[k]) for k in TEST)),
        "selection": config,
        "regularisation_candidates": {str(c): round(v[0], 4) for c, v in candidates.items()},
        "triage": results,
        "tb_pattern": tb,
        "pneumonia_pattern": pneumonia,
        "metrics": {
            **{f"{k}_accuracy": results[k]["triage_binary"]["accuracy"] for k in TEST},
            **{f"{k}_sensitivity": results[k]["triage_binary"]["sensitivity"] for k in TEST},
            **{f"{k}_specificity": results[k]["triage_binary"]["specificity"] for k in TEST},
            **{f"{k}_auroc": results[k]["triage_binary"]["auroc"] for k in TEST},
            **{f"{k}_previous_accuracy": results[k]["previous_rule"]["accuracy"] for k in TEST},
            **{f"{k}_indeterminate_rate": results[k]["triage_three_way"]["indeterminate_rate"] for k in TEST},
        },
    }
    write_result("cxr_triage.json", payload)
    print(json.dumps(payload["metrics"], indent=1))
    print(
        json.dumps(
            {
                k: {
                    r: {m: v.get(m) for m in ("accuracy", "sensitivity", "specificity")}
                    if isinstance(v, dict)
                    else v
                    for r, v in d.items()
                }
                for k, d in tb.items()
            },
            indent=1,
        )
    )
    print(
        json.dumps(
            {
                k: {m: d.get(m) for m in d if m not in ("confusion",) and not m.endswith("ci")}
                for k, d in pneumonia.items()
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
