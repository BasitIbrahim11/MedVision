"""Authentication, authorisation, encryption at rest, secure deletion, audit, retention."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from conftest import register
from helpers import png_bytes, synthetic_cxr_like

from app.core.crypto import EncryptedStore, decrypt_bytes, encrypt_bytes


def upload(client, title="t", modality="CXR"):
    r = client.post(
        "/api/studies",
        files={"files": ("x.png", png_bytes(synthetic_cxr_like(256)), "image/png")},
        data={"title": title, "modality": modality},
    )
    assert r.status_code == 201, r.text
    return r.json()


def test_encryption_roundtrip_and_tamper_detection(tmp_path):
    data = np.random.default_rng(0).bytes(9 * 1024 * 1024 + 17)  # spans 3 chunks
    blob = encrypt_bytes(data)
    assert data[:64] not in blob
    assert decrypt_bytes(blob) == data
    tampered = bytearray(blob)
    tampered[100] ^= 1
    with pytest.raises(Exception):  # noqa: B017 - AES-GCM InvalidTag
        decrypt_bytes(bytes(tampered))


def test_secure_delete_overwrites_and_removes(tmp_path):
    store = EncryptedStore(tmp_path / "s")
    store.put("u/study/series/a", b"secret")
    store.put("u/study/analyses/x/b", b"secret2")
    assert store.delete_prefix("u/study") == 2
    assert not (tmp_path / "s" / "u" / "study").exists()


def test_first_user_admin_then_standard_user_and_login(client):
    a = register(client)
    assert a["role"] == "admin" and a["role_label"] == "Administrator"
    assert "users.manage" in a["permissions"]
    client.cookies.clear()
    b = register(client, email="clin@example.org", name="Cli Nician")
    assert b["role"] == "standard" and b["role_label"] == "Standard User"
    assert "findings.review" not in b["permissions"] and "users.manage" not in b["permissions"]
    client.cookies.clear()
    assert (
        client.post(
            "/api/auth/login", json={"email": "clin@example.org", "password": "wrong-password"}
        ).status_code
        == 401
    )
    assert client.get("/api/auth/me").status_code == 401
    assert (
        client.post(
            "/api/auth/login", json={"email": "clin@example.org", "password": "correct-horse-1"}
        ).status_code
        == 200
    )
    assert client.get("/api/auth/me").json()["email"] == "clin@example.org"


def test_password_policy_and_duplicate(client, admin):
    r = client.post(
        "/api/auth/register", json={"email": "x@example.org", "full_name": "X", "password": "short"}
    )
    assert r.status_code == 422
    r = client.post(
        "/api/auth/register",
        json={"email": "admin@example.org", "full_name": "Yo", "password": "long-enough-1"},
    )
    assert r.status_code == 409


def test_users_cannot_see_each_others_studies(client):
    register(client)
    study = upload(client)
    client.cookies.clear()
    register(client, email="other@example.org", name="Other")
    assert client.get(f"/api/studies/{study['id']}").status_code == 404
    assert client.get(f"/api/series/{study['series'][0]['id']}/slice").status_code == 404
    assert client.delete(f"/api/studies/{study['id']}").status_code == 404
    assert client.get("/api/studies").json() == []
    assert client.get("/api/admin/users").status_code == 403
    # admin sees everything
    client.cookies.clear()
    client.post("/api/auth/login", json={"email": "admin@example.org", "password": "correct-horse-1"})
    assert client.get(f"/api/studies/{study['id']}").status_code == 200


def test_readonly_user_cannot_review_or_sign_off(client):
    register(client)
    client.cookies.clear()
    r = register(client, email="res@example.org", name="Res")
    client.cookies.clear()
    client.post("/api/auth/login", json={"email": "admin@example.org", "password": "correct-horse-1"})
    assert client.patch(f"/api/admin/users/{r['id']}", json={"role": "readonly"}).status_code == 200
    client.cookies.clear()
    client.post("/api/auth/login", json={"email": "res@example.org", "password": "correct-horse-1"})
    assert (
        client.post(
            "/api/analyses/nope/reviews", json={"finding_id": "F1", "decision": "confirmed"}
        ).status_code
        == 403
    )
    assert client.post("/api/treatment/nope/review", json={"note": ""}).status_code == 403


def test_admin_cannot_demote_self(client, admin):
    assert client.patch(f"/api/admin/users/{admin['id']}", json={"role": "standard"}).status_code == 400


def test_cross_origin_state_change_blocked(client, admin):
    r = client.post("/api/auth/logout", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_upload_is_encrypted_audited_and_securely_deleted(client, admin, tmp_path):
    from app.core.config import get_settings

    study = upload(client)
    files = list(get_settings().storage_dir.rglob("*.mve"))
    assert files and all(f.read_bytes()[:4] == b"MVE1" for f in files)
    assert client.get(f"/api/series/{study['series'][0]['id']}/slice").headers["content-type"] == "image/png"
    assert client.delete(f"/api/studies/{study['id']}").status_code == 204
    assert not list(get_settings().storage_dir.rglob("*.mve"))
    audit_ = {r["action"] for r in client.get("/api/admin/audit?kind=audit").json()}
    activity = {r["action"] for r in client.get("/api/admin/audit?kind=activity").json()}
    assert {"study.delete", "user.register"} <= audit_ and "study.upload" in activity


def test_modality_rules(client, admin):
    r = client.post(
        "/api/studies", files={"files": ("x.png", png_bytes(synthetic_cxr_like(64)), "image/png")}
    )
    assert r.status_code == 422 and "declared modality" in r.json()["detail"]
    r = client.post(
        "/api/studies",
        files={"files": ("x.png", png_bytes(synthetic_cxr_like(64)), "image/png")},
        data={"modality": "BANANA"},
    )
    assert r.status_code == 422


def test_retention_purges_old_studies(client, admin, monkeypatch):
    from app.core.config import get_settings
    from app.core.db import session_scope
    from app.db_models import Study
    from app.services.retention import purge_expired

    study = upload(client)
    with session_scope() as db:
        db.get(Study, study["id"]).created_at = datetime.now(UTC) - timedelta(days=40)
    monkeypatch.setenv("MEDVISION_RETENTION_DAYS", "30")
    get_settings.cache_clear()
    assert purge_expired() == 1
    assert client.get(f"/api/studies/{study['id']}").status_code == 404
