"""Image/array persistence on top of the encrypted object store, with a small
in-process LRU cache of decrypted arrays (bounded by bytes)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from functools import lru_cache

import numpy as np

from app.core.crypto import EncryptedStore

CACHE_BYTES = 1_500_000_000


@lru_cache
def store() -> EncryptedStore:
    return EncryptedStore()


def study_prefix(owner_id: str, study_id: str) -> str:
    return f"{owner_id}/{study_id}"


def series_key(owner_id: str, study_id: str, series_id: str) -> str:
    return f"{study_prefix(owner_id, study_id)}/series/{series_id}"


def artifact_key(owner_id: str, study_id: str, analysis_id: str, name: str) -> str:
    return f"{study_prefix(owner_id, study_id)}/analyses/{analysis_id}/{name}"


class _ArrayCache:
    def __init__(self, limit: int):
        self.limit = limit
        self.items: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self.lock = threading.Lock()

    def _size(self) -> int:
        return sum(a.nbytes for v in self.items.values() for a in v.values())

    def get(self, key: str) -> dict[str, np.ndarray]:
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        arrays = store().get_arrays(key)
        with self.lock:
            self.items[key] = arrays
            while self._size() > self.limit and len(self.items) > 1:
                self.items.popitem(last=False)
        return arrays

    def drop_prefix(self, prefix: str) -> None:
        with self.lock:
            for k in [k for k in self.items if k.startswith(prefix)]:
                del self.items[k]


_cache = _ArrayCache(CACHE_BYTES)


def load_arrays(key: str) -> dict[str, np.ndarray]:
    return _cache.get(key)


def save_arrays(key: str, **arrays: np.ndarray) -> int:
    return store().put_arrays(key, **arrays)


def delete_study_data(owner_id: str, study_id: str) -> int:
    prefix = study_prefix(owner_id, study_id)
    _cache.drop_prefix(prefix)
    return store().delete_prefix(prefix)
