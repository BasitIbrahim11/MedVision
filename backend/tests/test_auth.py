"""Registration never signs in; sign-in failures are generic, rate limited and logged without secrets."""

from __future__ import annotations

from conftest import register

ADMIN = {"email": "admin@example.org", "password": "correct-horse-1"}


def _login(client, email, password):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def test_registration_does_not_sign_in(client):
    r = client.post("/api/auth/register", json={**ADMIN, "full_name": "Ada Admin"})
    assert r.status_code == 201 and r.json()["role"] == "admin" and not r.json()["pending_approval"]
    assert "mv_session" not in client.cookies and "set-cookie" not in r.headers
    assert client.get("/api/auth/me").status_code == 401
    assert _login(client, **ADMIN).status_code == 200
    assert client.get("/api/auth/me").json()["email"] == ADMIN["email"]


def _detail(r):
    return r.json()["detail"]


def test_specific_sign_in_errors(client, monkeypatch):
    """Each failure is named, after a real database lookup, and none of them signs in."""
    from app.api.routes import auth

    register(client)
    client.cookies.clear()
    checked = []
    real = auth.verify_password
    monkeypatch.setattr(auth, "verify_password", lambda p, h: checked.append(h) or real(p, h))
    bad = _login(client, "not-an-email", "x")
    assert bad.status_code == 422  # rejected before any lookup ("Invalid Email" in the form)
    unknown = _login(client, "nobody@example.org", "correct-horse-1")
    assert unknown.status_code == 401
    assert _detail(unknown) == {"code": "user_not_registered", "message": "User Not Registered"}
    wrong = _login(client, ADMIN["email"], "wrong-password-1")
    assert wrong.status_code == 401
    assert _detail(wrong) == {"code": "invalid_password", "message": "Invalid Password"}
    upper = _login(client, ADMIN["email"].upper(), "wrong-password-1")  # addresses are case-insensitive
    assert _detail(upper)["code"] == "invalid_password"
    assert len(checked) == 3  # the unknown address was verified against a dummy hash too (same timing)
    assert "mv_session" not in client.cookies and client.get("/api/auth/me").status_code == 401
    ok = _login(client, **ADMIN)
    assert ok.status_code == 200 and ok.json()["role"] == "admin" and "mv_session" in client.cookies


def test_deactivated_account(client):
    from conftest import register as reg

    reg(client)
    other = reg(client, email="other@example.org", name="Other User")
    client.cookies.clear()
    _login(client, **ADMIN)
    assert (
        client.post(f"/api/admin/users/{other['id']}/activation", json={"is_active": False}).status_code
        == 200
    )
    client.cookies.clear()
    off = _login(client, "other@example.org", "correct-horse-1")
    assert off.status_code == 403 and _detail(off)["code"] == "account_disabled"
    assert "deactivated" in _detail(off)["message"] and "mv_session" not in client.cookies
    # the disabled state is only revealed with the correct password
    assert _detail(_login(client, "other@example.org", "wrong-password-1"))["code"] == "invalid_password"


def test_generic_errors_when_specific_errors_are_off(client, monkeypatch):
    from app.core import config

    register(client)
    client.cookies.clear()
    monkeypatch.setenv("MEDVISION_SPECIFIC_SIGN_IN_ERRORS", "false")
    config.get_settings.cache_clear()
    unknown = _login(client, "nobody@example.org", "correct-horse-1")
    wrong = _login(client, ADMIN["email"], "wrong-password-1")
    assert unknown.status_code == wrong.status_code == 401
    assert (
        unknown.json()
        == wrong.json()
        == {"detail": {"code": "sign_in_failed", "message": "Incorrect email or password"}}
    )


def test_enumeration_limit_never_blocks_existing_accounts(client, monkeypatch):
    from app.core import config

    register(client)
    client.cookies.clear()
    monkeypatch.setenv("MEDVISION_LOGIN_UNKNOWN_CLIENT_MAX", "3")
    config.get_settings.cache_clear()
    for i in range(3):
        assert (
            _detail(_login(client, f"probe{i}@example.org", "pw-guess-123"))["code"] == "user_not_registered"
        )
    probe = _login(client, "probe9@example.org", "pw-guess-123")
    assert probe.status_code == 429 and _detail(probe)["code"] == "rate_limited"
    assert _login(client, **ADMIN).status_code == 200  # a registered account still signs in


def test_global_enumeration_limit(client, monkeypatch):
    from app.core import config

    monkeypatch.setenv("MEDVISION_LOGIN_UNKNOWN_GLOBAL_MAX", "2")
    config.get_settings.cache_clear()
    for i in range(2):
        _login(client, f"probe{i}@example.org", "pw-guess-123")
    assert _login(client, "probe7@example.org", "pw-guess-123").status_code == 429


def test_sign_in_rate_limit_and_audit(client):
    register(client)
    other = register(client, email="other@example.org", name="Other User")
    client.cookies.clear()
    for _ in range(5):
        assert _login(client, ADMIN["email"], "wrong-password-1").status_code == 401
    blocked = _login(client, ADMIN["email"], ADMIN["password"])  # even the right password waits now
    assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0
    assert "Too many sign-in attempts" in blocked.json()["detail"]["message"]
    assert _login(client, other["email"], "correct-horse-1").status_code == 200  # other accounts unaffected
    client.cookies.clear()
    # a successful sign-in clears the account's counter
    for _ in range(4):
        _login(client, other["email"], "wrong-password-1")
    assert _login(client, other["email"], "correct-horse-1").status_code == 200
    client.cookies.clear()
    assert _login(client, other["email"], "wrong-password-1").status_code == 401  # counting restarted
    client.cookies.clear()

    from app.core import ratelimit

    ratelimit.clear_memory()
    assert _login(client, **ADMIN).status_code == 200
    rows = client.get("/api/admin/audit?kind=audit").json()
    failed = [r for r in rows if r["action"] == "user.login_failed"]
    assert {r["details"]["reason"] for r in failed} == {"wrong_password"}
    assert any(r["action"] == "user.login_rate_limited" for r in rows)
    flat = repr(rows)
    assert "wrong-password-1" not in flat and "correct-horse-1" not in flat and "argon2" not in flat


def test_per_client_limit_across_accounts(client, monkeypatch):
    from app.core import config

    register(client)
    client.cookies.clear()
    monkeypatch.setenv("MEDVISION_LOGIN_CLIENT_MAX_FAILURES", "3")
    config.get_settings.cache_clear()
    for i in range(3):
        assert _login(client, f"guess{i}@example.org", "pw-guess-123").status_code == 401
    assert _login(client, **ADMIN).status_code == 429


def test_change_password_invalid_password(client):
    register(client)
    r = client.post(
        "/api/auth/password", json={"current_password": "not-it-123", "new_password": "a-new-pass-99"}
    )
    assert r.status_code == 400 and r.json()["detail"] == "Invalid Password"
    assert client.get("/api/auth/me").status_code == 200  # the session continues
    assert any(
        a["action"] == "user.password_change_failed"
        for a in client.get("/api/auth/activity?kind=audit").json()
    )


def test_registration_rate_limit(client, monkeypatch):
    from app.core import config

    monkeypatch.setenv("MEDVISION_REGISTER_CLIENT_MAX", "2")
    config.get_settings.cache_clear()
    for i in range(2):
        body = {"email": f"u{i}@example.org", "full_name": "User Name", "password": "correct-horse-1"}
        assert client.post("/api/auth/register", json=body).status_code == 201
    body = {"email": "u9@example.org", "full_name": "User Name", "password": "correct-horse-1"}
    r = client.post("/api/auth/register", json=body)
    assert r.status_code == 429 and "Too many registration attempts" in r.json()["detail"]["message"]


def test_per_account_limit_regardless_of_client(client, monkeypatch):
    """Client addresses can be forged (X-Forwarded-For), so one account also has a limit across all clients."""
    from app.core import config

    register(client)
    client.cookies.clear()
    monkeypatch.setenv("MEDVISION_LOGIN_MAX_FAILURES", "100")
    monkeypatch.setenv("MEDVISION_LOGIN_ACCOUNT_MAX_FAILURES", "3")
    config.get_settings.cache_clear()
    for _ in range(3):
        assert _login(client, ADMIN["email"], "wrong-password-1").status_code == 401
    assert _login(client, **ADMIN).status_code == 429


def test_remember_me_only_changes_how_long_the_browser_keeps_the_cookie(client):
    """Off: a browser-session cookie (no Max-Age); on (default): persistent for the token lifetime."""
    client.post("/api/auth/register", json={**ADMIN, "full_name": "Ada Admin"})
    kept = client.post("/api/auth/login", json={**ADMIN, "remember": True}).headers["set-cookie"]
    client.cookies.clear()
    default = _login(client, **ADMIN).headers["set-cookie"]
    client.cookies.clear()
    session = client.post("/api/auth/login", json={**ADMIN, "remember": False})
    assert "Max-Age=" in kept and "Max-Age=" in default
    assert session.status_code == 200 and "Max-Age=" not in session.headers["set-cookie"]
    assert all(f in session.headers["set-cookie"] for f in ("HttpOnly", "SameSite=strict"))
    assert client.get("/api/auth/me").json()["email"] == ADMIN["email"]  # signed in either way
