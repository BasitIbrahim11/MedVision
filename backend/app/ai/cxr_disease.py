"""Disease-specific chest radiograph findings (multi-label).

Per clinical category (consolidation / pneumonia, pneumothorax, pleural effusion, pulmonary oedema, atelectasis,
cardiomegaly, nodule or mass) one score from the configured classifier(s): the MedVision DenseNet-121 trained on NIH
ChestX-ray14 (``scripts/train_cxr_disease.py``, v2) or public TorchXRayVision models (v1). Members, per-category
thresholds, the gating rule with the triage and which categories may show an image overlay all come from the newest
``data/models/medvision/cxr_disease_v*.json``; thresholds were selected on validation patients only and each category
was measured once on the official NIH test split. Categories that failed the evaluation are absent from the
configuration and are never reported.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch
import torchxrayvision as xrv

from app.ai import cxr
from app.ai.manager import get_manager, track_inference
from app.core.config import get_settings

MODEL_ID = "medvision-cxr-disease"

# clinical presentation of each category: name, anatomical compartment (where the finding lies by definition; the
# side is stated only when a region was outlined on the image), urgency
CATEGORY = {
    "consolidation": ("Airspace consolidation (possible pneumonia)", "Lung parenchyma", "follow_up"),
    "pneumothorax": ("Pneumothorax", "Pleural space", "urgent"),
    "effusion": ("Pleural effusion", "Pleural space", "follow_up"),
    "edema": ("Pulmonary oedema", "Lungs (interstitium and air spaces)", "urgent"),
    "atelectasis": ("Atelectasis", "Lung", "routine"),
    "cardiomegaly": ("Cardiomegaly", "Cardiac silhouette", "routine"),
    "nodule_mass": ("Pulmonary nodule or mass", "Lung", "follow_up"),
}


VERSIONS = ("cxr_disease_v2", "cxr_disease_v1")  # newest installed configuration wins


def config_path():
    root = get_settings().model_dir / "medvision"
    return next(
        (root / f"{v}.json" for v in VERSIONS if (root / f"{v}.json").exists()), root / f"{VERSIONS[-1]}.json"
    )


def available() -> bool:
    return config_path().exists()


@lru_cache
def load_config() -> dict:
    return json.loads(config_path().read_text())


def _medvision_net(spec: dict) -> torch.nn.Module:
    import torchvision

    net = torchvision.models.densenet121(num_classes=len(spec["pathologies"]))
    net.features.conv0 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    path = get_settings().model_dir / "medvision" / spec["file"]
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net


class Ensemble(torch.nn.Module):
    """Configured members: TorchXRayVision DenseNets (224 px) and/or MedVision-trained DenseNets (own size)."""

    def __init__(self, members: dict[str, str | dict]):
        super().__init__()
        cache = str(get_settings().model_dir / "torchxrayvision")
        self.names = list(members)
        self.specs = [m if isinstance(m, dict) else {"kind": "xrv", "weights": m} for m in members.values()]
        self.members = torch.nn.ModuleList(
            _medvision_net(sp)
            if sp["kind"] == "medvision"
            else xrv.models.DenseNet(weights=sp["weights"], cache_dir=cache)
            for sp in self.specs
        )

    def forward(self, xrv_image: np.ndarray, device: str) -> list[dict[str, float]]:
        out = []
        for sp, m in zip(self.specs, self.members, strict=True):
            x = cxr._resize_t(xrv_image, sp.get("size", 224)).to(device)
            if sp["kind"] == "medvision":
                labels, v = sp["pathologies"], torch.sigmoid(m(x)[0].float())
            else:
                labels, v = m.pathologies, m(x)[0].float()
            out.append({p: float(s) for p, s in zip(labels, v.cpu().numpy(), strict=True) if p})
        return out


def _load(device: str) -> Ensemble:
    return Ensemble(load_config()["models"]).to(device).eval()


def category_scores(member_outputs: list[dict[str, float]] | dict[str, dict[str, float]]) -> dict[str, float]:
    """Mean over the category's members of each member's max output among its labels (same rule as the evaluation).
    ``member_outputs`` maps member name -> outputs; a category's ``members`` (if configured) restricts which count."""
    cfg = load_config()
    named = member_outputs if isinstance(member_outputs, dict) else dict(enumerate(member_outputs))
    out = {}
    for cat, c in cfg["categories"].items():
        use = [o for name, o in named.items() if "members" not in c or name in c["members"]]
        per = [
            max(o[lab] for lab in c["classifier_labels"] if lab in o)
            for o in use
            if any(lab in o for lab in c["classifier_labels"])
        ]
        out[cat] = float(np.mean(per)) if per else 0.0
    return out


def assess(inp: cxr.CxrInput) -> tuple[dict[str, float], dict]:
    """Category scores for one prepared radiograph."""
    model, device, warns = get_manager().get(MODEL_ID + ":" + load_config()["version"], _load, 480)
    with torch.no_grad(), torch.autocast("cuda", enabled=device == "cuda"), track_inference(device) as stats:
        outputs = model(inp.xrv, device)
    stats.update(device=device, warnings=warns)
    return category_scores(dict(zip(model.names, outputs, strict=True))), stats


def reported(scores: dict[str, float], triage_category: str | None) -> list[str]:
    """Categories reported for this film under the validated operating points and gating policy."""
    cfg = load_config()
    if cfg["policy"] == "gated" and triage_category == "normal":
        return []
    return [c for c, v in cfg["categories"].items() if scores.get(c, 0.0) >= v["threshold"]]


def validation_text(cat: str) -> str:
    v = load_config()["validation"].get(cat)
    if not v:
        return "Not independently evaluated."
    precision = f", precision {v['precision']:.0%}" if "precision" in v else ""
    return (
        f"NIH ChestX-ray14 official test split (n={v['n_pos'] + v['n_neg']}, {v['n_pos']} with this finding): "
        f"sensitivity {v['sensitivity']:.0%}, specificity {v['specificity']:.0%}{precision}, AUROC {v['auroc']:.2f}."
    )
