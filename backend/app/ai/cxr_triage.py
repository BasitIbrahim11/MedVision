"""Chest radiograph triage: normal / indeterminate / abnormal.

A logistic model over the outputs of the two image models that run on every chest radiograph (the MedVision CXR
lesion model and the TorchXRayVision DenseNet121-all classifier). It was fitted and its cut-offs chosen on
validation data from two populations (Shenzhen adults with TB, Kermany children with pneumonia), then tested on
held-out and external sets by ``scripts/evaluate_cxr_triage.py``. Feature construction lives here so that
evaluation and inference cannot drift apart.

The triage decides whether the film is reported as abnormal at all; disease-pattern labels are only shown on
films the triage calls abnormal (see ``pipeline/cxr_handler``).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.core.config import get_settings

MODEL_ID = "medvision-cxr-triage"
XRV_LABELS = [
    "Atelectasis",
    "Consolidation",
    "Infiltration",
    "Pneumothorax",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Effusion",
    "Pneumonia",
    "Pleural_Thickening",
    "Cardiomegaly",
    "Nodule",
    "Mass",
    "Hernia",
    "Lung Lesion",
    "Fracture",
    "Lung Opacity",
    "Enlarged Cardiomediastinum",
]
FEATURES = [
    "lesion_logit_scaled",
    "lesion_peak_logit",
    "lesion_region_present",
    "lesion_region_log_area",
    *[f"xrv_logit:{lab}" for lab in XRV_LABELS],
]


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def feature_vector(
    *,
    logit: float,
    peak: float,
    n_regions: int,
    region_px: float,
    xrv_scores: dict[str, float],
    temperature: float,
) -> list[float]:
    return [
        logit / temperature,
        _logit(peak),
        float(n_regions > 0),
        float(np.log1p(region_px)),
        *[_logit(xrv_scores[lab]) for lab in XRV_LABELS],
    ]


def config_path() -> Path:
    return get_settings().model_dir / "medvision" / "cxr_triage_v1.json"


def available() -> bool:
    return config_path().exists()


@lru_cache(maxsize=1)
def load_config() -> dict:
    return json.loads(config_path().read_text())


def assess(features: list[float]) -> dict:
    """{'probability', 'category': normal|indeterminate|abnormal} for one feature vector."""
    cfg = load_config()
    z = float(np.dot(cfg["coef"], features) + cfg["intercept"])
    p = float(1 / (1 + np.exp(-z)))
    category = (
        "abnormal"
        if p >= cfg["abnormal_at_or_above"]
        else ("normal" if p < cfg["normal_below"] else "indeterminate")
    )
    return {"probability": round(p, 4), "category": category}
