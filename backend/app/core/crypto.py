"""Encrypted object storage for image data (AES-256-GCM, chunked).

File format: b"MVE1" | chunk_size(u32) | repeated [nonce(12) | len(u32) | ciphertext+tag].
Each chunk is authenticated with its index as associated data, so chunks cannot be
reordered or truncated silently.
"""

from __future__ import annotations

import base64
import io
import os
import secrets
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from app.core.config import get_settings

MAGIC = b"MVE1"
CHUNK = 4 * 1024 * 1024


@lru_cache
def _key() -> bytes:
    settings = get_settings()
    if settings.storage_key:
        key = base64.b64decode(settings.storage_key)
    else:
        if settings.env == "production":
            raise RuntimeError("MEDVISION_STORAGE_KEY must be set in production")
        path = settings.data_dir / "storage.key"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(base64.b64encode(secrets.token_bytes(32)))
            path.chmod(0o600)
        key = base64.b64decode(path.read_bytes())
    if len(key) != 32:
        raise RuntimeError("storage key must decode to 32 bytes")
    return key


def encrypt_bytes(data: bytes) -> bytes:
    aes = AESGCM(_key())
    out = io.BytesIO()
    out.write(MAGIC + struct.pack("<I", CHUNK))
    for idx, start in enumerate(range(0, max(len(data), 1), CHUNK)):
        nonce = os.urandom(12)
        ct = aes.encrypt(nonce, data[start : start + CHUNK], struct.pack("<Q", idx))
        out.write(nonce + struct.pack("<I", len(ct)) + ct)
    return out.getvalue()


def decrypt_bytes(blob: bytes) -> bytes:
    if blob[:4] != MAGIC:
        raise ValueError("not a MedVision encrypted object")
    aes = AESGCM(_key())
    pos, idx, parts = 8, 0, []
    while pos < len(blob):
        nonce = blob[pos : pos + 12]
        (n,) = struct.unpack("<I", blob[pos + 12 : pos + 16])
        parts.append(aes.decrypt(nonce, blob[pos + 16 : pos + 16 + n], struct.pack("<Q", idx)))
        pos += 16 + n
        idx += 1
    return b"".join(parts)


class EncryptedStore:
    """Key/value object store on the local filesystem; values are encrypted at rest."""

    def __init__(self, root: Path | None = None):
        self.root = root or get_settings().storage_dir
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        if ".." in key or key.startswith("/"):
            raise ValueError("invalid storage key")
        return self.root / f"{key}.mve"

    def put(self, key: str, data: bytes) -> int:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        blob = encrypt_bytes(data)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(blob)
        tmp.replace(path)
        return len(blob)

    def get(self, key: str) -> bytes:
        return decrypt_bytes(self._path(key).read_bytes())

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def put_arrays(self, key: str, **arrays: np.ndarray) -> int:
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        return self.put(key, buf.getvalue())

    def get_arrays(self, key: str) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(self.get(key)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def delete_prefix(self, prefix: str) -> int:
        """Secure delete: overwrite with random bytes before unlinking."""
        base = self.root / prefix
        targets = [p for p in base.rglob("*") if p.is_file()] if base.is_dir() else []
        single = self._path(prefix)
        if single.exists():
            targets.append(single)
        for p in targets:
            size = p.stat().st_size
            with p.open("r+b") as f:
                f.write(os.urandom(size))
                f.flush()
                os.fsync(f.fileno())
            p.unlink()
        if base.is_dir():
            for d in sorted((d for d in base.rglob("*") if d.is_dir()), reverse=True):
                d.rmdir()
            base.rmdir()
        return len(targets)
