"""Modality recognition / validation with BiomedCLIP zero-shot classification.

BiomedCLIP (Zhang et al., 2023) scores an image against text prompts describing
each imaging modality plus a "non-medical photograph" class. MedVision uses it to
*validate* the declared/DICOM modality and to flag out-of-distribution uploads; it
never routes an image to a diagnostic model on its own. Accuracy on public data is
measured by scripts/evaluate_modality.py (data/evaluations/modality_biomedclip.json).
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import open_clip
import torch
from PIL import Image

from app.ai.manager import get_manager, track_inference
from app.core.config import get_settings

MODEL_ID = "biomedclip-modality"

MODALITY_PROMPTS: dict[str, list[str]] = {
    "CXR": ["chest X-ray", "chest radiograph", "frontal chest X-ray radiograph"],
    "XR": ["X-ray radiograph of bones", "musculoskeletal radiograph of a limb", "X-ray of the hand or knee"],
    "CT": ["CT scan", "computed tomography slice", "axial CT image"],
    "MR": ["MRI scan", "magnetic resonance image", "brain MRI slice"],
    "US": ["ultrasound image", "sonography scan", "ultrasound of the breast"],
    "MG": ["mammogram", "mammography X-ray of the breast", "screening mammogram"],
    "PT": ["PET scan", "positron emission tomography image", "FDG PET image"],
    "FUNDUS": ["retinal fundus photograph", "fundus image of the eye", "color fundus photography"],
    "OCT": ["optical coherence tomography of the retina", "retinal OCT scan", "OCT B-scan"],
    "PATH": ["histopathology image", "H&E stained tissue section", "microscopy of a pathology slide"],
    "MICRO": ["microscopy image of blood cells", "blood smear", "peripheral blood cell microscopy"],
    "DERM": ["dermatoscopy image of a skin lesion", "dermatology photograph", "close-up photo of a mole"],
    "ENDO": ["endoscopy image", "colonoscopy image", "gastroscopy image"],
    "NONMED": ["photograph of everyday objects", "photo of a person or an animal", "landscape photograph"],
}
TEMPLATE = "this is a photo of {}"

# Codes that the analysis pipeline treats as interchangeable for agreement checks
COMPATIBLE = {
    "CXR": {"CXR", "XR"},
    "XR": {"XR", "CXR"},
    "PATH": {"PATH", "MICRO"},
    "MICRO": {"MICRO", "PATH"},
}


@lru_cache
def _configure() -> str:
    d = get_settings().model_dir
    cfg = json.loads((d / "biomedclip" / "open_clip_config.json").read_text())
    cfg["model_cfg"]["text_cfg"]["hf_model_name"] = str(d / "biomedbert")
    cfg["model_cfg"]["text_cfg"]["hf_tokenizer_name"] = str(d / "biomedbert")
    open_clip.factory._MODEL_CONFIGS["biomedclip-local"] = cfg["model_cfg"]
    return str(d / "biomedclip" / "open_clip_pytorch_model.bin")


class _Clip:
    def __init__(self, device: str):
        weights = _configure()
        self.model = open_clip.create_model("biomedclip-local", pretrained=weights).to(device).eval()
        self.tokenizer = open_clip.get_tokenizer("biomedclip-local")
        self.preprocess = open_clip.image_transform(
            224,
            is_train=False,
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        )
        self.device = device
        labels, prompts = [], []
        for code, ps in MODALITY_PROMPTS.items():
            for p in ps:
                labels.append(code)
                prompts.append(TEMPLATE.format(p))
        with torch.no_grad():
            t = self.model.encode_text(self.tokenizer(prompts).to(device))
            t = t / t.norm(dim=-1, keepdim=True)
        codes = list(MODALITY_PROMPTS)
        # prompt ensembling: average normalised embeddings per class
        self.text = torch.stack([t[[i for i, c in enumerate(labels) if c == code]].mean(0) for code in codes])
        self.text = self.text / self.text.norm(dim=-1, keepdim=True)
        self.codes = codes
        self.scale = float(self.model.logit_scale.exp())


def _load(device: str) -> _Clip:
    return _Clip(device)


def to_rgb8(img2d: np.ndarray) -> Image.Image:
    if img2d.ndim == 3:
        return Image.fromarray(img2d.astype(np.uint8))
    lo, hi = np.percentile(img2d, [0.5, 99.5])
    g = (np.clip((img2d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(g).convert("RGB")


def classify(images: list[Image.Image]) -> tuple[list[list[tuple[str, float]]], dict]:
    clip, device, warns = get_manager().get(MODEL_ID, _load, 900)
    batch = torch.stack([clip.preprocess(im) for im in images]).to(device)
    with torch.no_grad(), track_inference(device) as stats:
        f = clip.model.encode_image(batch)
        f = f / f.norm(dim=-1, keepdim=True)
        probs = (clip.scale * f @ clip.text.T).softmax(dim=-1).cpu().numpy()
    stats.update(device=device, warnings=warns)
    out = []
    for row in probs:
        order = np.argsort(-row)
        out.append([(clip.codes[i], round(float(row[i]), 4)) for i in order])
    return out, stats


# A declared modality is accepted when it is BiomedCLIP's top prediction, or second with at least this
# probability. Plain top-2 acceptance let 94% of mammograms and 33% of CXRs pass as "CT"; the value is
# chosen from the threshold sweep in data/evaluations/modality_biomedclip.json.
SECOND_RANK_MIN_PROB = 0.05


def agrees(declared: str, ranking: list[tuple[str, float]]) -> bool:
    ok = COMPATIBLE.get(declared, {declared})
    return ranking[0][0] in ok or any(code in ok and p >= SECOND_RANK_MIN_PROB for code, p in ranking[:2])
