"""Sentence embeddings (BAAI/bge-small-en-v1.5, 384-d, cosine)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from app.core.config import get_settings

DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer

    s = get_settings()
    # CPU by default: keeps VRAM for the imaging models and the LLM; bge-small is fast enough.
    return SentenceTransformer(str(s.model_dir / s.embed_model), device="cpu")


def embed(texts: list[str], query: bool = False) -> np.ndarray:
    if not texts:
        return np.zeros((0, DIM), np.float32)
    if query:
        texts = [QUERY_PREFIX + t for t in texts]
    return (
        _model()
        .encode(
            texts, normalize_embeddings=True, batch_size=32, convert_to_numpy=True, show_progress_bar=False
        )
        .astype(np.float32)
    )
