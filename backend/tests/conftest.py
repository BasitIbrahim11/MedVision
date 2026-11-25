"""Test configuration.

Every test runs against an isolated SQLite database, an in-memory Qdrant collection, a
temporary encrypted object store and a fresh storage key. Model weights are read from the
real data/models directory (tests that need them are marked ``models``/``gpu`` and skip
when weights are missing). Background jobs run inline (MEDVISION_ENV=test).
"""

from __future__ import annotations

import base64
import os
import secrets
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
DATASETS = REPO / "data" / "datasets"
MODEL_DIR = Path(os.environ.get("MEDVISION_MODEL_DIR", REPO / "data" / "models"))


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDVISION_ENV", "test")
    monkeypatch.setenv("MEDVISION_DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("MEDVISION_QDRANT_URL", ":memory:")
    monkeypatch.setenv("MEDVISION_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEDVISION_MODEL_DIR", str(MODEL_DIR))
    monkeypatch.setenv("MEDVISION_STORAGE_KEY", base64.b64encode(secrets.token_bytes(32)).decode())
    monkeypatch.setenv("MEDVISION_JWT_SECRET", secrets.token_urlsafe(48))
    monkeypatch.setenv("MEDVISION_ALLOWED_ORIGINS", '["http://testserver"]')
    # most tests sign up several users directly; the approval workflow has its own tests (test_rbac.py)
    monkeypatch.setenv("MEDVISION_REGISTRATION_REQUIRES_APPROVAL", "false")
    _clear_caches()
    yield
    _clear_caches()


def _clear_caches():
    from app.core import config, crypto, db
    from app.rag import store as rag_store
    from app.services import jobs, storage

    for fn in (
        config.get_settings,
        crypto._key,
        db.get_engine,
        db._session_factory,
        storage.store,
        rag_store.client,
        jobs.redis_conn,
    ):
        fn.cache_clear()
    storage._cache.items.clear()
    from app.core import ratelimit

    ratelimit.clear_memory()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


def register(client, email="admin@example.org", name="Ada Admin", password="correct-horse-1"):
    """Register an account and, unless it awaits approval, sign in as it (registration never signs in)."""
    r = client.post("/api/auth/register", json={"email": email, "full_name": name, "password": password})
    assert r.status_code == 201, r.text
    user = r.json()
    if not user["pending_approval"]:
        login = client.post("/api/auth/login", json={"email": email, "password": password})
        assert login.status_code == 200, login.text
    return user


@pytest.fixture
def admin(client):
    return register(client)


def needs_weights(*parts: str):
    path = MODEL_DIR.joinpath(*parts)
    return pytest.mark.skipif(not path.exists(), reason=f"model weights missing: {path}")


def needs_dataset(*parts: str):
    path = DATASETS.joinpath(*parts)
    return pytest.mark.skipif(not path.exists(), reason=f"dataset missing: {path}")
