"""Role-based access control, user management and registration (enforced by the API, not the interface)."""

from __future__ import annotations

from conftest import register
from test_diagnosis import _insert, _result, _study

ADMIN = ("admin@example.org", "correct-horse-1")
NEW = "new-password-123"


def login(client, email, password):
    client.cookies.clear()
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def create(client, email, role="standard"):
    r = client.post("/api/admin/users", json={"email": email, "full_name": email.split("@")[0], "role": role})
    assert r.status_code == 201, r.text
    return r.json()


def activate(client, email, temp):
    """First sign-in with the temporary password: everything but the password change is refused."""
    me = login(client, email, temp)
    assert me["must_change_password"] is True
    assert client.get("/api/studies").status_code == 403
    assert (
        client.post("/api/auth/password", json={"current_password": temp, "new_password": NEW}).status_code
        == 204
    )
    assert client.get("/api/auth/me").json()["must_change_password"] is False
    return NEW


def test_catalogue_is_grouped_by_section_with_plain_actions(client):
    register(client)
    model = client.get("/api/admin/roles").json()
    sections = {p["section"] for p in model["permissions"]}
    assert {
        "Dashboard", "Image Library", "Image Analysis", "Disease Diagnosis", "Imaging Reports", "Findings Review",
        "Comparative Analysis", "Ask Medical AI", "Treatment", "Medical Knowledge", "Analysis History",
        "User Management", "System & AI Infrastructure", "Record Access",
    } <= sections  # fmt: skip
    infra = ("System & AI Infrastructure", "Record Access")
    assert {p["action"] for p in model["permissions"] if p["section"] not in infra} <= {
        "Run Analysis",
        "Review Findings",
        "Generate Reports",
        "View",
        "Create",
        "Edit",
        "Delete",
        "Review",
        "Manage Users",
        "System Settings",
    }
    assert [r["id"] for r in model["roles"]] == ["admin", "manager", "standard", "readonly"]


def test_admin_creates_users_and_manages_permissions(client):
    register(client)
    mgr = create(client, "manager@example.org", role="manager")
    assert mgr["user"]["role_label"] == "Manager" and len(mgr["temporary_password"]) >= 12
    assert (
        "findings.review" in mgr["user"]["permissions"] and "users.manage" not in mgr["user"]["permissions"]
    )
    std = create(client, "user@example.org")["user"]
    assert (
        client.post("/api/admin/users", json={"email": "user@example.org", "full_name": "x"}).status_code
        == 409
    )
    # the edit endpoint accepts name, e-mail and role only
    assert client.patch(f"/api/admin/users/{std['id']}", json={"is_active": False}).status_code == 422
    assert (
        client.patch(f"/api/admin/users/{std['id']}", json={"permissions": ["users.manage"]}).status_code
        == 422
    )
    r = client.patch(
        f"/api/admin/users/{std['id']}", json={"full_name": "Uma User", "email": "uma@example.org"}
    ).json()
    assert (r["full_name"], r["email"]) == ("Uma User", "uma@example.org")
    # permission page: grant review, revoke delete; overrides survive a role change
    r = client.put(
        f"/api/admin/users/{std['id']}/permissions",
        json={"grant": ["findings.review"], "revoke": ["studies.delete"]},
    ).json()
    assert (
        r["overrides"] == {"grant": ["findings.review"], "revoke": ["studies.delete"]}
        and r["custom_permissions"]
    )
    assert "findings.review" in r["permissions"] and "studies.delete" not in r["permissions"]
    r = client.patch(f"/api/admin/users/{std['id']}", json={"role": "readonly"}).json()
    assert "findings.review" in r["permissions"] and "reports.create" not in r["permissions"]
    r = client.put(f"/api/admin/users/{std['id']}/permissions", json={"grant": [], "revoke": []}).json()
    assert not r["custom_permissions"]
    assert (
        client.put(f"/api/admin/users/{std['id']}/permissions", json={"grant": ["nope"]}).status_code == 422
    )
    acts = [a["action"] for a in client.get("/api/admin/audit?kind=audit").json()]
    assert acts.count("admin.user_created") == 2 and "admin.permissions_changed" in acts


def test_permissions_are_enforced_by_the_api(client):
    admin = register(client)
    study = _study(client)
    aid = _insert(study, admin["id"], _result(study, []))
    ro = create(client, "viewer@example.org", role="readonly")
    std = create(client, "user@example.org")
    mgr = create(client, "manager@example.org", role="manager")

    # feature View permission alone never reveals another user's records ...
    activate(client, "viewer@example.org", ro["temporary_password"])
    assert client.get("/api/studies").json() == [] and client.get(f"/api/analyses/{aid}").status_code == 404
    # ... until an administrator explicitly shares them
    login(client, *ADMIN)
    assert (
        client.put(f"/api/admin/users/{ro['user']['id']}/shares", json={"studies": [study["id"]]}).status_code
        == 200
    )
    login(client, "viewer@example.org", NEW)
    assert [s["id"] for s in client.get("/api/studies").json()] == [study["id"]]
    assert client.get(f"/api/analyses/{aid}").status_code == 200
    assert client.post("/api/studies", files={"files": ("x.png", b"x", "image/png")}).status_code == 403
    assert client.post("/api/reports", json={"analysis_id": aid}).status_code == 403
    assert client.post("/api/comparisons", json={"analysis_ids": [aid, aid]}).status_code == 403
    assert client.post("/api/ask", json={"question": "what is shown?"}).status_code == 403
    assert client.patch(f"/api/studies/{study['id']}", json={"title": "x"}).status_code == 403
    assert client.delete(f"/api/studies/{study['id']}").status_code == 403
    assert client.get("/api/admin/users").status_code == 403
    assert client.get("/api/system/infrastructure").status_code == 403
    d = client.get("/api/dashboard").json()
    assert d["studies"] == 1 and d["reports"] == 0  # may view reports: counted

    activate(client, "user@example.org", std["temporary_password"])
    assert client.get("/api/studies").json() == []  # standard users see their own data only
    assert client.get(f"/api/analyses/{aid}").status_code == 404
    assert (
        client.post(
            f"/api/analyses/{aid}/reviews", json={"finding_id": "F", "decision": "confirmed"}
        ).status_code
        == 403
    )
    assert client.get("/api/admin/audit").status_code == 403

    activate(client, "manager@example.org", mgr["temporary_password"])
    assert client.get(f"/api/analyses/{aid}").status_code == 200
    assert (
        client.post(
            f"/api/analyses/{aid}/reviews", json={"finding_id": "F", "decision": "confirmed"}
        ).status_code
        == 404
    )
    assert client.delete(f"/api/studies/{study['id']}").status_code == 403  # another user's data: admins only
    assert client.get("/api/admin/users").status_code == 403
    assert client.get("/api/admin/audit").status_code == 200


def test_section_permissions_combine(client):
    """Revoking one section's permission blocks exactly that section; dashboard figures follow."""
    register(client)
    std = create(client, "user@example.org")
    client.put(
        f"/api/admin/users/{std['user']['id']}/permissions",
        json={"revoke": ["reports.view", "reports.create", "studies.delete"]},
    )
    activate(client, "user@example.org", std["temporary_password"])
    study = _study(client)
    me = client.get("/api/auth/me").json()
    aid = _insert(study, me["id"], _result(study, []))
    assert client.get("/api/reports").status_code == 403
    assert client.post("/api/reports", json={"analysis_id": aid}).status_code == 403
    assert client.delete(f"/api/studies/{study['id']}").status_code == 403
    assert client.patch(f"/api/studies/{study['id']}", json={"title": "edited"}).status_code == 200
    assert client.get("/api/comparisons").status_code == 200
    assert client.get("/api/dashboard").json()["reports"] is None


def test_privilege_escalation_is_refused(client):
    admin = register(client)
    delegate = create(client, "ops@example.org")
    client.put(f"/api/admin/users/{delegate['user']['id']}/permissions", json={"grant": ["users.manage"]})
    victim = create(client, "victim@example.org")["user"]
    activate(client, "ops@example.org", delegate["temporary_password"])
    for role in ("admin", "manager"):
        assert (
            client.post(
                "/api/admin/users", json={"email": f"{role}@x.org", "full_name": "x", "role": role}
            ).status_code
            == 403
        )
        assert client.patch(f"/api/admin/users/{victim['id']}", json={"role": role}).status_code == 403
    assert (
        client.put(
            f"/api/admin/users/{victim['id']}/permissions", json={"grant": ["findings.review"]}
        ).status_code
        == 403
    )
    assert (
        client.put(
            f"/api/admin/users/{victim['id']}/permissions", json={"grant": ["system.configure"]}
        ).status_code
        == 403
    )
    assert (
        client.put(
            f"/api/admin/users/{victim['id']}/permissions", json={"revoke": ["studies.delete"]}
        ).status_code
        == 200
    )
    assert (
        client.post(f"/api/admin/users/{admin['id']}/activation", json={"is_active": False}).status_code
        == 403
    )
    assert client.post(f"/api/admin/users/{admin['id']}/reset-access").status_code == 403
    me = client.get("/api/auth/me").json()
    assert (
        client.put(f"/api/admin/users/{me['id']}/permissions", json={"grant": ["admin.view"]}).status_code
        == 400
    )
    assert (
        client.patch(f"/api/admin/users/{me['id']}", json={"role": "manager"}).status_code == 400
    )  # never self


def test_deactivation_reset_and_last_admin(client):
    admin = register(client)
    u = create(client, "user@example.org")
    pw = activate(client, "user@example.org", u["temporary_password"])
    user_cookie = client.cookies.get("mv_session")
    login(client, *ADMIN)
    reset = client.post(f"/api/admin/users/{u['user']['id']}/reset-access").json()
    assert (
        client.post("/api/auth/login", json={"email": "user@example.org", "password": pw}).status_code == 401
    )
    client.cookies.clear()
    client.cookies.set("mv_session", user_cookie)
    assert client.get("/api/auth/me").status_code == 401
    pw = activate(client, "user@example.org", reset["temporary_password"])
    login(client, *ADMIN)
    assert (
        client.post(f"/api/admin/users/{u['user']['id']}/activation", json={"is_active": False}).status_code
        == 200
    )
    off = client.post("/api/auth/login", json={"email": "user@example.org", "password": pw})
    assert off.status_code == 403 and off.json()["detail"]["code"] == "account_disabled"
    second = create(client, "admin2@example.org", role="admin")
    activate(client, "admin2@example.org", second["temporary_password"])
    assert client.patch(f"/api/admin/users/{admin['id']}", json={"role": "standard"}).status_code == 200
    me = client.get("/api/auth/me").json()
    assert client.patch(f"/api/admin/users/{me['id']}", json={"role": "standard"}).status_code == 400


def test_registration_requires_approval_and_never_elevates(client, monkeypatch):
    from app.core import config

    register(client)  # first account: administrator
    client.cookies.clear()
    monkeypatch.setenv("MEDVISION_REGISTRATION_REQUIRES_APPROVAL", "true")
    config.get_settings.cache_clear()
    weak = client.post(
        "/api/auth/register",
        json={"email": "x@example.org", "full_name": "X Y", "password": "onlyletters-pw"},
    )
    assert weak.status_code == 422  # needs a letter and a number
    r = client.post(
        "/api/auth/register",
        json={
            "email": "new@example.org",
            "full_name": "New User",
            "password": "applicant-pass-1",
            "role": "admin",
        },
    )
    assert r.status_code == 201 and r.json()["pending_approval"] and r.json()["role"] == "standard"
    assert "mv_session" not in client.cookies
    assert (
        client.post(
            "/api/auth/register",
            json={"email": "NEW@example.org", "full_name": "Dup", "password": "applicant-pass-1"},
        ).status_code
        == 409
    )
    r = client.post("/api/auth/login", json={"email": "new@example.org", "password": "applicant-pass-1"})
    assert r.status_code == 403 and "awaiting administrator approval" in r.json()["detail"]["message"]
    login(client, *ADMIN)
    pending = next(u for u in client.get("/api/admin/users").json() if u["email"] == "new@example.org")
    assert pending["pending_approval"] and not pending["is_active"]
    ok = client.post(
        f"/api/admin/users/{pending['id']}/activation", json={"is_active": True, "role": "readonly"}
    ).json()
    assert ok["is_active"] and not ok["pending_approval"] and ok["role"] == "readonly"
    me = login(client, "new@example.org", "applicant-pass-1")
    assert "findings.review" not in me["permissions"] and "users.manage" not in me["permissions"]
    acts = [a["action"] for a in client.get("/api/auth/activity").json()]
    sec = [a["action"] for a in client.get("/api/auth/activity?kind=audit").json()]
    assert "user.login" in acts and "user.login_pending" in sec and "user.login_pending" not in acts


def test_legacy_roles_and_permission_sets_are_migrated(client):
    from sqlalchemy import update

    from app.core.db import init_db, session_scope
    from app.core.security import permissions_of
    from app.db_models import User

    register(client)
    client.cookies.clear()
    clin = register(client, email="clin@example.org", name="Clin")
    res = register(client, email="res@example.org", name="Res")
    narrow = register(client, email="narrow@example.org", name="Narrow")
    with session_scope() as db:
        db.execute(update(User).where(User.id == clin["id"]).values(role="clinician"))
        db.execute(update(User).where(User.id == res["id"]).values(role="researcher"))
        db.execute(
            update(User).where(User.id == narrow["id"]).values(permissions=["analysis.run"])
        )  # earlier explicit set
    init_db()
    with session_scope() as db:
        c, r, n = db.get(User, clin["id"]), db.get(User, res["id"]), db.get(User, narrow["id"])
        assert c.role == r.role == "standard"
        assert "findings.review" in permissions_of(c) and "findings.review" not in permissions_of(r)
        # the earlier set kept exactly its meaning (run analyses, compare, ask) under the new catalogue
        # the earlier set kept its meaning; the current catalogue splits "ask" into Ask Medical AI + Medical Knowledge
        assert permissions_of(n) == {
            "analysis.run",
            "comparisons.create",
            "comparisons.delete",
            "assistant.use",
            "knowledge.view",
        }
        assert isinstance(n.permissions, dict)


def test_record_sharing_covers_derived_records_and_is_audited(client):
    """A shared study gives read access to its analyses, reports and treatment summaries - nothing else, no writes."""
    from app.core.db import session_scope
    from app.db_models import Report, TreatmentBrief

    admin = register(client)
    shared, private = _study(client), _study(client)
    a1 = _insert(shared, admin["id"], _result(shared, []))
    a2 = _insert(private, admin["id"], _result(private, []))
    with session_scope() as db:
        r1 = Report(
            analysis_id=a1, owner_id=admin["id"], detail="short", status="completed", content={"title": "r1"}
        )
        r2 = Report(
            analysis_id=a2, owner_id=admin["id"], detail="short", status="completed", content={"title": "r2"}
        )
        t1 = TreatmentBrief(
            owner_id=admin["id"], analysis_id=a1, condition="c", status="completed", content={}
        )
        db.add_all([r1, r2, t1])
        db.flush()
        ids = (r1.id, r2.id, t1.id)
    std = create(client, "user@example.org")
    client.put(f"/api/admin/users/{std['user']['id']}/shares", json={"studies": [shared["id"]]})
    activate(client, "user@example.org", std["temporary_password"])
    assert [r["id"] for r in client.get("/api/reports").json()] == [ids[0]]
    assert client.get(f"/api/reports/{ids[1]}").status_code == 404
    assert [t["id"] for t in client.get("/api/treatment").json()] == [ids[2]]
    assert client.get(f"/api/analyses/{a2}").status_code == 404
    assert client.patch(f"/api/studies/{shared['id']}", json={"title": "x"}).status_code == 403  # read only
    assert client.delete(f"/api/reports/{ids[0]}").status_code == 403
    assert client.get("/api/dashboard").json()["reports"] == 1
    client.get(f"/api/studies/{shared['id']}")
    login(client, *ADMIN)
    audit = client.get("/api/admin/audit?kind=audit").json()
    assert any(a["action"] == "share.changed" for a in audit)
    assert any(a["action"] == "record.shared_access" for a in audit)
    activity = {a["action"] for a in client.get("/api/admin/audit?kind=activity").json()}
    assert "share.changed" not in activity and "user.login" in activity
    # revoking the share removes access again
    client.put(f"/api/admin/users/{std['user']['id']}/shares", json={"studies": []})
    login(client, "user@example.org", NEW)
    assert client.get("/api/reports").json() == []


def test_infrastructure_sections_follow_their_permissions(client):
    register(client)
    u = create(client, "ops@example.org")
    client.put(f"/api/admin/users/{u['user']['id']}/permissions", json={"grant": ["system.health"]})
    activate(client, "ops@example.org", u["temporary_password"])
    body = client.get("/api/system/infrastructure").json()
    assert (
        body["services"] and body["hardware"] is None and body["inference"] is None and body["system"] is None
    )
    assert client.get("/api/system/gpu").status_code == 403
    assert client.post("/api/system/controls/llm", json={"action": "warm"}).status_code == 403


def test_soft_delete_user(client):
    admin = register(client)
    u = create(client, "gone@example.org")
    pw = activate(client, "gone@example.org", u["temporary_password"])
    login(client, *ADMIN)
    assert client.delete(f"/api/admin/users/{admin['id']}").status_code == 400  # never yourself
    assert client.delete(f"/api/admin/users/{u['user']['id']}").status_code == 204
    assert "gone@example.org" not in {x["email"] for x in client.get("/api/admin/users").json()}
    assert (
        client.post("/api/auth/login", json={"email": "gone@example.org", "password": pw}).status_code == 401
    )
    assert any(a["action"] == "admin.user_deleted" for a in client.get("/api/admin/audit?kind=audit").json())
    create(client, "gone@example.org")  # the address is free again
