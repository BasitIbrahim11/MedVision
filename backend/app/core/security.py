"""Password hashing, JWT session tokens, role-based access control and FastAPI auth dependencies.

Access control is permission based. Every role grants a default permission set; an administrator can give a user
an explicit permission set instead (``User.permissions``). Routes declare the permission they need with
``require_perm`` so the backend enforces access whatever the interface shows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.db import get_db
from app.db_models import User

COOKIE_NAME = "mv_session"
_hasher = PasswordHasher()

# --------------------------------------------------------------------------- roles and permissions

# Permission catalogue: feature permissions per application section, the actions within them, the System & AI
# Infrastructure views, and the record scope. The id is what the API checks; section and action labels are what the
# interface shows (View, Create, Edit, Delete, Run Analysis, Review Findings, Generate Reports, Manage Users, ...).
CATALOGUE: list[tuple[str, str, str, str]] = [
    # id, section, action, description
    ("dashboard.view", "Dashboard", "View", "Open the dashboard and its statistics"),
    ("studies.view", "Image Library", "View", "Browse studies and view images"),
    ("studies.create", "Image Library", "Create", "Upload new studies"),
    ("studies.edit", "Image Library", "Edit", "Edit study details"),
    ("studies.delete", "Image Library", "Delete", "Securely delete studies and their analyses"),
    ("analysis.view", "Image Analysis", "View", "View image analyses and analysis history"),
    ("analysis.run", "Image Analysis", "Run Analysis", "Run image analyses"),
    ("diagnosis.view", "Disease Diagnosis", "View", "View disease findings and urgent studies"),
    ("reports.view", "Imaging Reports", "View", "View and download reports"),
    ("reports.create", "Imaging Reports", "Generate Reports", "Generate reports"),
    ("reports.delete", "Imaging Reports", "Delete", "Delete reports"),
    ("findings.view", "Findings Review", "View", "Open the technical findings review (read only)"),
    ("findings.review", "Findings Review", "Review Findings", "Confirm or reject AI findings and sign off reports and summaries"),
    ("comparisons.view", "Comparative Analysis", "View", "View and download comparisons"),
    ("comparisons.create", "Comparative Analysis", "Create", "Compare studies"),
    ("comparisons.delete", "Comparative Analysis", "Delete", "Delete comparisons"),
    ("assistant.use", "Ask Medical AI", "Create", "Ask the medical assistant about studies"),
    ("treatment.view", "Treatment", "View", "View and download treatment and management summaries"),
    ("treatment.create", "Treatment", "Create", "Prepare treatment and management summaries"),
    ("treatment.delete", "Treatment", "Delete", "Delete treatment and management summaries"),
    ("knowledge.view", "Medical Knowledge", "View", "Search and ask the medical knowledge base"),
    ("history.view", "Analysis History", "View", "Open the analysis history"),
    ("users.manage", "User Management", "Manage Users", "Create users, assign roles, permissions and shared records"),
    ("audit.view", "Audit Logs", "View", "View the audit log and every user's activity"),
    ("system.info", "System & AI Infrastructure", "View System Information", "Application version, environment, deployment, storage"),
    ("system.utilization", "System & AI Infrastructure", "View GPU/CPU/RAM Utilization", "Measured GPU, CPU and memory use"),
    ("system.inference", "System & AI Infrastructure", "View AI Inference Status", "Models, loading state, activity and latency"),
    ("system.health", "System & AI Infrastructure", "View Service Health", "Health checks of every service"),
    ("system.configure", "System & AI Infrastructure", "Manage System", "Change system settings, infrastructure controls and the knowledge index"),
    ("records.shared", "Record Access", "Shared Records", "Access records an administrator has explicitly shared with the user"),
    ("records.all", "Record Access", "All Authorized Records", "Access every user's records"),
]  # fmt: skip
PERMISSIONS: dict[str, str] = {p: d for p, _, _, d in CATALOGUE}
SYSTEM_VIEWS = ("system.info", "system.utilization", "system.inference", "system.health")
_READ = ["dashboard.view", "studies.view", "analysis.view", "diagnosis.view", "reports.view", "comparisons.view",
         "treatment.view", "knowledge.view", "history.view", "records.shared"]  # fmt: skip
_STANDARD = _READ + [
    "studies.create",
    "studies.edit",
    "studies.delete",
    "analysis.run",
    "reports.create",
    "reports.delete",
    "comparisons.create",
    "comparisons.delete",
    "treatment.create",
    "treatment.delete",
    "assistant.use",
]
ROLES: dict[str, dict] = {
    "admin": {"label": "Administrator", "rank": 3, "permissions": list(PERMISSIONS)},
    "manager": {
        "label": "Manager",
        "rank": 2,
        "permissions": [p for p in PERMISSIONS if p not in ("users.manage", "system.configure")],
    },
    "standard": {"label": "Standard User", "rank": 1, "permissions": _STANDARD},
    "readonly": {"label": "Read-Only User", "rank": 0, "permissions": _READ},
}
# Any one of these lets a user open the studies and images that a section works with (record scope still applies).
ANY_VIEW = ("studies.view", "analysis.view", "diagnosis.view", "reports.view", "comparisons.view", "treatment.view",
            "history.view", "findings.view", "findings.review")  # fmt: skip

OVERRIDES_VERSION = 3
# round-5 ids (explicit sets) -> round-6 ids
LEGACY_PERMISSIONS = {
    "studies.view": ["studies.view", "analysis.view", "reports.view", "comparisons.view", "treatment.view"],
    "studies.upload": ["studies.create", "studies.edit", "studies.delete"],
    "analysis.run": ["analysis.run", "comparisons.create", "comparisons.delete", "assistant.use"],
    "reports.generate": ["reports.create", "reports.delete", "treatment.create", "treatment.delete"],
}
# round-6 ids whose meaning was split -> current ids (other ids are unchanged)
V2_TO_V3 = {
    "analysis.view": ["analysis.view", "diagnosis.view"],
    "assistant.use": ["assistant.use", "knowledge.view"],
    "admin.view": ["audit.view", "findings.view", *SYSTEM_VIEWS],
    "data.view_all": ["records.all"],
}
# Roles of earlier versions, migrated once at start-up (core.db): clinicians kept their review rights.
LEGACY_ROLES = {
    "clinician": ("standard", {"v": OVERRIDES_VERSION, "grant": ["findings.review"], "revoke": []}),
    "researcher": ("standard", None),
}
# Permissions only an administrator may grant (prevents a delegated user manager from escalating privileges).
ADMIN_ONLY_PERMISSIONS = {"users.manage", "system.configure", "records.all", "audit.view"}


def role_defaults(role: str) -> set[str]:
    return set(ROLES.get(role, {}).get("permissions", []))


def _v2_to_v3(perms) -> set[str]:
    out: set[str] = set()
    for p in perms or []:
        out.update(V2_TO_V3.get(p, [p]))
    return out & set(PERMISSIONS)


def expand_legacy(perms) -> set[str]:
    """Round-5 permission ids -> current ids."""
    out: set[str] = set()
    for p in perms or []:
        out.update(LEGACY_PERMISSIONS.get(p, [p]))
    return _v2_to_v3(out)


def overrides_for(role: str, effective: set[str]) -> dict | None:
    """Express a wanted permission set as overrides of the role's defaults (None when there are none)."""
    base = role_defaults(role)
    grant, revoke = sorted(effective - base), sorted(base - effective)
    return {"v": OVERRIDES_VERSION, "grant": grant, "revoke": revoke} if grant or revoke else None


def migrate_overrides(role: str, stored) -> dict | None:
    """Any earlier stored form -> current overrides with the same effective meaning (idempotent)."""
    if not stored:
        return None
    if isinstance(stored, list):  # round 5: explicit permission set
        return overrides_for(role, expand_legacy(stored))
    if stored.get("v") == OVERRIDES_VERSION:
        return stored
    grant, revoke = _v2_to_v3(stored.get("grant")), _v2_to_v3(stored.get("revoke"))
    return (
        {"v": OVERRIDES_VERSION, "grant": sorted(grant), "revoke": sorted(revoke)}
        if grant or revoke
        else None
    )


def normalise_overrides(stored, role: str = "standard") -> dict:
    o = migrate_overrides(role, stored) or {}
    known = set(PERMISSIONS)
    return {
        "grant": sorted(set(o.get("grant", [])) & known),
        "revoke": sorted(set(o.get("revoke", [])) & known),
    }


def permissions_of(user: User) -> set[str]:
    """Effective permissions = the role's defaults + individual grants - individual revocations. Administrators
    always hold every permission so they can never be locked out."""
    if user.role == "admin":
        return set(PERMISSIONS)
    o = normalise_overrides(user.permissions, user.role)
    return (role_defaults(user.role) | set(o["grant"])) - set(o["revoke"])


def has(user: User, perm: str) -> bool:
    return perm in permissions_of(user)


def role_rank(role: str) -> int:
    return ROLES.get(role, {}).get("rank", -1)


# --------------------------------------------------------------------------- passwords and tokens


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    try:
        return _hasher.verify(hashed, password)
    except VerifyMismatchError:
        return False


def create_token(user: User) -> str:
    s = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": user.id,
        "tv": user.token_version or 0,  # bumped on password reset/change and deactivation: old sessions end
        "iat": now,
        "exp": now + timedelta(minutes=s.access_token_minutes),
    }
    return jwt.encode(payload, s.jwt_secret, algorithm="HS256")


def _token_from_request(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:]
    return request.cookies.get(COOKIE_NAME)


# while an administrator-issued temporary password is in use, only these endpoints are reachable
_PASSWORD_CHANGE_PATHS = {"/api/auth/me", "/api/auth/password", "/api/auth/logout"}


def current_user(request: Request, db: Session = Depends(get_db)) -> User:
    token = _token_from_request(request)
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    try:
        payload = jwt.decode(token, get_settings().jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired session") from None
    user = db.get(User, payload.get("sub"))
    if user is None or not user.is_active or user.deleted_at is not None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Account disabled or missing")
    if payload.get("tv", 0) != (user.token_version or 0):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session ended: please sign in again")
    if user.must_change_password and request.url.path not in _PASSWORD_CHANGE_PATHS:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Password change required")
    return user


def require_perm(*perms: str):
    """Dependency: the user must hold every listed permission."""
    unknown = set(perms) - set(PERMISSIONS)
    if unknown:  # programming error, fail at import time
        raise ValueError(f"unknown permissions {unknown}")

    def dep(user: User = Depends(current_user)) -> User:
        missing = [p for p in perms if not has(user, p)]
        if missing:
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Permission required: {', '.join(missing)}")
        return user

    return dep


def require_any_perm(*perms: str):
    """Dependency: the user must hold at least one of the listed permissions."""

    def dep(user: User = Depends(current_user)) -> User:
        if not any(has(user, p) for p in perms):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"Permission required: one of {', '.join(perms)}")
        return user

    return dep


# --------------------------------------------------------------------------- record scope
# Own records always; records an administrator explicitly shared with the user (records.shared); or every user's
# records (records.all). A feature's View permission never widens the scope by itself.


def shared_ids(db: Session, user: User, kind: str) -> set[str]:
    from app.db_models import RecordShare

    if not has(user, "records.shared"):
        return set()
    return set(
        db.scalars(
            select(RecordShare.resource_id).where(
                RecordShare.grantee_id == user.id, RecordShare.resource_type == kind
            )
        )
    )


def can_access(user: User, owner_id: str, *, db: Session | None = None, study_id: str | None = None,
               comparison_id: str | None = None) -> bool:  # fmt: skip
    if user.id == owner_id or has(user, "records.all"):
        return True
    if db is None:
        return False
    if study_id and study_id in shared_ids(db, user, "study"):
        return True
    return bool(comparison_id and comparison_id in shared_ids(db, user, "comparison"))


def can_modify(user: User, owner_id: str) -> bool:
    """Changing or deleting another user's data is reserved to administrators (shared records are read only)."""
    return user.id == owner_id or user.role == "admin"


def ensure_access(user: User, owner_id: str, *, write: bool = False, db: Session | None = None,
                  study_id: str | None = None, comparison_id: str | None = None) -> None:  # fmt: skip
    if not can_access(user, owner_id, db=db, study_id=study_id, comparison_id=comparison_id):
        # 404 rather than 403 so resource existence is not disclosed
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    if write and not can_modify(user, owner_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the owner or an administrator can change this")


def require_view(*extra: str):
    """Opening studies / analyses / images used by a section: any section's View permission (or the extras)."""
    return require_any_perm(*ANY_VIEW, *extra)


def owned_by_scope(stmt, model, user: User, study_col=None, comparison_col=None):
    """Restrict a list query to the records in the user's scope: own + shared (by study or comparison) or all."""
    if has(user, "records.all"):
        return stmt
    from app.db_models import RecordShare

    cond = model.owner_id == user.id
    if has(user, "records.shared"):
        for col, kind in ((study_col, "study"), (comparison_col, "comparison")):
            if col is not None:
                cond = cond | col.in_(
                    select(RecordShare.resource_id).where(
                        RecordShare.grantee_id == user.id, RecordShare.resource_type == kind
                    )
                )
    return stmt.where(cond)
