"""Download every model weight MedVision uses and record SHA-256 hashes.

Usage (from repo root):
    backend/.venv/bin/python scripts/download_models.py            # all models
    backend/.venv/bin/python scripts/download_models.py --only cxr  # one group

Weights land in data/models/ (override with MEDVISION_MODEL_DIR). A lock file
data/models/weights.lock.json records the hash of every file so that the
backend can refuse to run with silently changed weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("MEDVISION_MODEL_DIR", ROOT / "data" / "models"))

MONAI_BUNDLES = {
    "ct_nodule": "lung_nodule_ct_detection",
    "mri_brats": "brats_mri_segmentation",
    "mammo_density": "breast_density_classification",
    "pathology_tumor": "pathology_tumor_detection",
}


def retry(fn, attempts: int = 30, delay: float = 5.0):
    for i in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # network errors from several libraries
            print(f"  attempt {i}/{attempts} failed: {exc}", file=sys.stderr)
            if i == attempts:
                raise
            time.sleep(delay)


def download_cxr() -> None:
    import torchxrayvision as xrv

    cache = MODEL_DIR / "torchxrayvision"
    cache.mkdir(parents=True, exist_ok=True)
    print("TorchXRayVision DenseNet121 (all)")
    retry(lambda: xrv.models.DenseNet(weights="densenet121-res224-all", cache_dir=str(cache)))
    # chest disease ensemble (trained without NIH ChestX-ray14, so NIH can serve as an independent test set)
    for w in ("chex", "mimic_ch", "mimic_nb", "pc"):
        print(f"TorchXRayVision DenseNet121 ({w})")
        retry(lambda w=w: xrv.models.DenseNet(weights=f"densenet121-res224-{w}", cache_dir=str(cache)))
    print("TorchXRayVision ChestX-Det PSPNet (anatomy)")
    retry(lambda: xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cache)))


def download_monai(groups: list[str]) -> None:
    from monai.bundle import download

    bundle_dir = MODEL_DIR / "monai"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for key, name in MONAI_BUNDLES.items():
        if key not in groups:
            continue
        if (bundle_dir / name / "configs" / "metadata.json").exists():
            print(f"MONAI bundle {name}: present")
            continue
        print(f"MONAI bundle {name}")
        retry(lambda n=name: download(name=n, bundle_dir=str(bundle_dir)))


def download_biomedclip() -> None:
    from huggingface_hub import snapshot_download

    print("BiomedCLIP (modality recognition)")
    retry(
        lambda: snapshot_download(
            "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
            local_dir=str(MODEL_DIR / "biomedclip"),
        )
    )
    # text-tower config + tokenizer only (the CLIP checkpoint already holds the text weights)
    retry(
        lambda: snapshot_download(
            "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
            local_dir=str(MODEL_DIR / "biomedbert"),
            allow_patterns=["config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"],
        )
    )


def download_embedder() -> None:
    from huggingface_hub import snapshot_download

    print("Embedding model for RAG (BAAI/bge-small-en-v1.5)")
    retry(lambda: snapshot_download("BAAI/bge-small-en-v1.5", local_dir=str(MODEL_DIR / "bge-small-en-v1.5")))


def write_lock() -> None:
    lock: dict[str, str] = {}
    for path in sorted(MODEL_DIR.rglob("*")):
        if path.is_file() and path.suffix in {".pt", ".pth", ".ts", ".bin", ".safetensors", ".tar", ".onnx"}:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            lock[str(path.relative_to(MODEL_DIR))] = h.hexdigest()
    (MODEL_DIR / "weights.lock.json").write_text(json.dumps(lock, indent=2))
    print(f"wrote {len(lock)} hashes to {MODEL_DIR / 'weights.lock.json'}")


def main() -> None:
    groups_all = ["cxr", "biomedclip", "embedder", *MONAI_BUNDLES]
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=groups_all, default=groups_all)
    args = ap.parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if "cxr" in args.only:
        download_cxr()
    if "biomedclip" in args.only:
        download_biomedclip()
    if "embedder" in args.only:
        download_embedder()
    download_monai(args.only)
    write_lock()


if __name__ == "__main__":
    main()
