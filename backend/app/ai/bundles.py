"""Helpers for MONAI Model Zoo bundles (network definitions are taken from each
bundle's own ``configs/inference.json`` so architecture never drifts from the weights)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch
from monai.bundle import ConfigParser

from app.core.config import get_settings


def bundle_dir(name: str) -> Path:
    return get_settings().model_dir / "monai" / name


@lru_cache
def metadata(name: str) -> dict:
    return json.loads((bundle_dir(name) / "configs" / "metadata.json").read_text())


def parser(name: str, device: str) -> ConfigParser:
    p = ConfigParser()
    p.read_config(str(bundle_dir(name) / "configs" / "inference.json"))
    p["bundle_root"] = str(bundle_dir(name))
    p["device"] = f"$torch.device('{device}')"
    if "pretrained" in p["network_def"]:
        p["network_def"]["pretrained"] = False  # never fetch ImageNet weights at load time
    return p


def load_network(name: str, device: str, key: str = "network_def") -> torch.nn.Module:
    p = parser(name, device)
    net = p.get_parsed_content(key)
    state = torch.load(bundle_dir(name) / "models" / "model.pt", map_location=device, weights_only=True)
    net.load_state_dict(state)
    if p["network_def"].get("model_name") == "inception_v3":
        # torchvision enables ImageNet input re-normalisation for inception_v3 only when built with
        # pretrained=True (as the bundle does). We build with pretrained=False to avoid a download,
        # so restore it - without it the classifier output is input-independent (verified on the
        # bundle's sample images: 2/16 vs 12/16 correct).
        net.features.transform_input = True
    return net.to(device).eval()
