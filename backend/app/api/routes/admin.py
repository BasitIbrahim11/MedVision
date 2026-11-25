"""User management and role-based access control (administrators, or users granted users.manage)."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.audit import audit, kind_condition
from app.core.db import get_db
from app.core.security import (
    ADMIN_ONLY_PERMISSIONS,
    CATALOGUE,
    OVERRIDES_VERSION,
    PERMISSIONS,
    ROLES,
    can_access,
    has,
    hash_password,
    owned_by_scope,
    permissions_of,
    require_perm,
    role_defaults,
    role_rank,
)
from app.db_models import AuditLog, Comparison, RecordShare, Study, User
from app.schemas.api import (
    ActivationIn,
    AdminUserCreate,
    AdminUserPatch,
    PermissionOverridesIn,
    SharesIn,
    TemporaryAccess,
    UserOut,
)

router = APIRouter(prefix="/api/admin", tags=["admin"])
manage_users = require_perm("users.manage")


def _temporary_password() -> str:
    return secrets.token_urlsafe(12)  # ~96 bits; shown once, stored only as an Argon2 hash


def _check_role(actor: User, role: str) -> None:
    """Only administrators assign the Administrator or Manager role."""
    if actor.role != "admin" and role_rank(role) >= role_rank("manager"):
        raise HTTPException(403, "Only administrators can assign the Administrator or Manager role")


def _check_target(actor: User, user: User) -> None:
    if user.id == actor.id:
        raise HTTPException(400, "You cannot change your own role, permissions or activation")
    if actor.role != "admin" and role_rank(user.role) >= role_rank("manager"):
        raise HTTPException(403, "Only administrators can change administrator or manager accounts")


def _active_admins(db: Session) -> int:
    return db.scalar(
        select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True))
    )


def _keep_an_admin(db: Session, user: User, new_role: str, active: bool) -> None:
    if (
        user.role == "admin"
        and user.is_active
        and (new_role != "admin" or not active)
        and _active_admins(db) <= 1
    ):
        raise HTTPException(400, "At least one active administrator must remain")


def _get_user(db: Session, user_id: str) -> User:
    user = db.get(User, user_id)
    if user is None or user.deleted_at is not None:
        raise HTTPException(404, "Not found")
    return user


@router.get("/roles")
def roles(_: User = Depends(manage_users)):
    """The role model and the permission catalogue grouped by application section."""
    return {
        "roles": [
            {"id": k, "label": v["label"], "rank": v["rank"], "permissions": v["permissions"]}
            for k, v in ROLES.items()
        ],
        "permissions": [
            {"id": p, "section": sec, "action": act, "description": d} for p, sec, act, d in CATALOGUE
        ],
        "admin_only": sorted(ADMIN_ONLY_PERMISSIONS),
    }


@router.get("/users", response_model=list[UserOut])
def list_users(_: User = Depends(manage_users), db: Session = Depends(get_db)):
    return db.scalars(select(User).where(User.deleted_at.is_(None)).order_by(User.created_at)).all()


@router.get("/users/{user_id}", response_model=UserOut)
def read_user(user_id: str, _: User = Depends(manage_users), db: Session = Depends(get_db)):
    return _get_user(db, user_id)


@router.post("/users", response_model=TemporaryAccess, status_code=201)
def create_user(
    body: AdminUserCreate,
    request: Request,
    actor: User = Depends(manage_users),
    db: Session = Depends(get_db),
):
    _check_role(actor, body.role)
    email = body.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    password = _temporary_password()
    user = User(
        email=email,
        full_name=body.full_name.strip(),
        password_hash=hash_password(password),
        role=body.role,
        must_change_password=True,
        created_by=actor.id,
    )
    db.add(user)
    db.commit()
    audit(
        db,
        "admin.user_created",
        user_id=actor.id,
        resource_type="user",
        resource_id=user.id,
        request=request,
        email=email,
        role=user.role,
    )
    return TemporaryAccess(user=UserOut.model_validate(user), temporary_password=password)


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(
    user_id: str,
    body: AdminUserPatch,
    request: Request,
    actor: User = Depends(manage_users),
    db: Session = Depends(get_db),
):
    """Edit name, e-mail and role."""
    user = _get_user(db, user_id)
    changes: dict = {}
    if body.role is not None and body.role != user.role:
        _check_target(actor, user)
        _check_role(actor, body.role)
        _keep_an_admin(db, user, body.role, user.is_active)
        changes["role"] = [user.role, body.role]
        user.role = body.role
    elif user.id != actor.id and actor.role != "admin" and role_rank(user.role) >= role_rank("manager"):
        raise HTTPException(403, "Only administrators can change administrator or manager accounts")
    if body.email is not None and body.email.lower() != user.email:
        email = body.email.lower()
        if db.scalar(select(User).where(User.email == email, User.id != user.id)):
            raise HTTPException(409, "An account with this email already exists")
        changes["email"] = [user.email, email]
        user.email = email
    if body.full_name is not None and body.full_name.strip() != user.full_name:
        if not body.full_name.strip():
            raise HTTPException(422, "Name cannot be empty")
        changes["full_name"] = [user.full_name, body.full_name.strip()]
        user.full_name = body.full_name.strip()
    db.commit()
    if changes:
        audit(
            db,
            "admin.user_updated",
            user_id=actor.id,
            resource_type="user",
            resource_id=user.id,
            request=request,
            **changes,
        )
    return user


@router.post("/users/{user_id}/activation", response_model=UserOut)
def set_activation(
    user_id: str,
    body: ActivationIn,
    request: Request,
    actor: User = Depends(manage_users),
    db: Session = Depends(get_db),
):
    """Activate, deactivate, or approve a self-registered account (optionally choosing its role)."""
    user = _get_user(db, user_id)
    _check_target(actor, user)
    role = body.role or user.role
    if body.role is not None:
        _check_role(actor, body.role)
    _keep_an_admin(db, user, role, body.is_active)
    approved = user.pending_approval and body.is_active
    user.role, user.is_active = role, body.is_active
    if body.is_active:
        user.pending_approval = False
    else:
        user.token_version = (user.token_version or 0) + 1  # end the account's open sessions
    db.commit()
    action = (
        "admin.user_approved"
        if approved
        else "admin.user_activated"
        if body.is_active
        else "admin.user_deactivated"
    )
    audit(db, action, user_id=actor.id, resource_type="user", resource_id=user.id, request=request, role=role)
    return user


@router.put("/users/{user_id}/permissions", response_model=UserOut)
def set_permissions(
    user_id: str,
    body: PermissionOverridesIn,
    request: Request,
    actor: User = Depends(manage_users),
    db: Session = Depends(get_db),
):
    """Individual permission overrides (grants / revocations of the role defaults)."""
    user = _get_user(db, user_id)
    _check_target(actor, user)
    if user.role == "admin":
        raise HTTPException(400, "Administrators always hold every permission")
    grant, revoke = set(body.grant), set(body.revoke)
    unknown = (grant | revoke) - set(PERMISSIONS)
    if unknown:
        raise HTTPException(422, f"Unknown permissions: {', '.join(sorted(unknown))}")
    if grant & revoke:
        raise HTTPException(422, "A permission cannot be both granted and revoked")
    base = role_defaults(user.role)
    grant, revoke = grant - base, revoke & base  # keep only real differences from the role
    if actor.role != "admin" and (grant & ADMIN_ONLY_PERMISSIONS or not grant <= permissions_of(actor)):
        raise HTTPException(403, "You cannot grant permissions you do not hold")
    before = sorted(permissions_of(user))
    user.permissions = (
        {"v": OVERRIDES_VERSION, "grant": sorted(grant), "revoke": sorted(revoke)}
        if grant or revoke
        else None
    )
    db.commit()
    after = sorted(permissions_of(user))
    audit(
        db,
        "admin.permissions_changed",
        user_id=actor.id,
        resource_type="user",
        resource_id=user.id,
        request=request,
        added=sorted(set(after) - set(before)),
        removed=sorted(set(before) - set(after)),
    )
    return user


@router.delete("/users/{user_id}", status_code=204)
def delete_user(
    user_id: str, request: Request, actor: User = Depends(manage_users), db: Session = Depends(get_db)
):
    """Soft delete: the account can never sign in again and disappears from user management, while its row stays for
    audit history and for the records it owns (administrators can still open them)."""
    user = _get_user(db, user_id)
    _check_target(actor, user)
    _keep_an_admin(db, user, "deleted", False)
    email = user.email
    user.deleted_at = datetime.now(UTC)
    user.is_active = False
    user.pending_approval = False
    user.token_version = (user.token_version or 0) + 1
    user.email = f"deleted-{user.id}@deleted.invalid"  # frees the address for a future account
    user.password_hash = hash_password(secrets.token_urlsafe(32))
    db.execute(delete(RecordShare).where(RecordShare.grantee_id == user.id))
    db.commit()
    audit(
        db,
        "admin.user_deleted",
        user_id=actor.id,
        resource_type="user",
        resource_id=user.id,
        request=request,
        email=email,
    )


# --------------------------------------------------------------------------- shared records


def _share_rows(db: Session, kind: str, ids) -> list[dict]:
    names = dict(db.execute(select(User.id, User.full_name)).all())
    if kind == "study":
        rows = (
            db.scalars(select(Study).where(Study.id.in_(ids)).order_by(Study.created_at.desc()))
            if ids
            else []
        )
        return [
            {
                "id": x.id,
                "title": x.title,
                "modality": x.modality,
                "owner": names.get(x.owner_id, ""),
                "created_at": x.created_at,
            }
            for x in rows
        ]
    rows = (
        db.scalars(select(Comparison).where(Comparison.id.in_(ids)).order_by(Comparison.created_at.desc()))
        if ids
        else []
    )
    return [
        {
            "id": c.id,
            "title": " vs ".join(a["title"] for a in (c.result or {}).get("analyses", []))
            or f"{len(c.analysis_ids)} studies",
            "modality": "/".join(sorted({a["modality"] for a in (c.result or {}).get("analyses", [])})),
            "owner": names.get(c.owner_id, ""),
            "created_at": c.created_at,
        }
        for c in rows
    ]


@router.get("/shareable")
def shareable(actor: User = Depends(manage_users), db: Session = Depends(get_db)):
    """Records the acting administrator may share: everything in their own record scope."""
    studies = db.scalars(owned_by_scope(select(Study.id), Study, actor, study_col=Study.id)).all()
    comps = db.scalars(
        owned_by_scope(select(Comparison.id), Comparison, actor, comparison_col=Comparison.id)
    ).all()
    return {"studies": _share_rows(db, "study", studies), "comparisons": _share_rows(db, "comparison", comps)}


@router.get("/users/{user_id}/shares")
def user_shares(user_id: str, _: User = Depends(manage_users), db: Session = Depends(get_db)):
    user = _get_user(db, user_id)
    rows = db.scalars(select(RecordShare).where(RecordShare.grantee_id == user.id)).all()
    return {
        "studies": _share_rows(db, "study", [r.resource_id for r in rows if r.resource_type == "study"]),
        "comparisons": _share_rows(
            db, "comparison", [r.resource_id for r in rows if r.resource_type == "comparison"]
        ),
        "scope": "all" if has(user, "records.all") else "shared" if has(user, "records.shared") else "own",
    }


@router.put("/users/{user_id}/shares")
def set_shares(
    user_id: str,
    body: SharesIn,
    request: Request,
    actor: User = Depends(manage_users),
    db: Session = Depends(get_db),
):
    """Replace the records explicitly shared with a user (read access). A shared study includes its images,
    analyses, reports and treatment summaries."""
    user = _get_user(db, user_id)
    _check_target(actor, user)
    wanted = {("study", i) for i in body.studies} | {("comparison", i) for i in body.comparisons}
    for kind, rid in wanted:  # the actor can only share what it can itself open
        row = db.get(Study if kind == "study" else Comparison, rid)
        if row is None or not can_access(
            actor, row.owner_id, db=db, **({"study_id": rid} if kind == "study" else {"comparison_id": rid})
        ):
            raise HTTPException(404, f"{kind.capitalize()} {rid} not found")
    current = {
        (r.resource_type, r.resource_id): r
        for r in db.scalars(select(RecordShare).where(RecordShare.grantee_id == user.id))
    }
    added, removed = sorted(wanted - set(current)), sorted(set(current) - wanted)
    for key in removed:
        db.delete(current[key])
    for kind, rid in added:
        db.add(RecordShare(grantee_id=user.id, resource_type=kind, resource_id=rid, granted_by=actor.id))
    db.commit()
    if added or removed:
        audit(
            db,
            "share.changed",
            user_id=actor.id,
            resource_type="user",
            resource_id=user.id,
            request=request,
            added=[f"{k}:{i}" for k, i in added],
            removed=[f"{k}:{i}" for k, i in removed],
        )
    return user_shares(user_id, actor, db)


@router.post("/users/{user_id}/reset-access", response_model=TemporaryAccess)
def reset_access(
    user_id: str, request: Request, actor: User = Depends(manage_users), db: Session = Depends(get_db)
):
    """Issue a one-time temporary password, end every session of the account and require a new password at the
    next sign-in. The temporary password is returned once and never stored in clear."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "Not found")
    if user.id == actor.id:
        raise HTTPException(400, "Change your own password from your profile")
    if actor.role != "admin" and role_rank(user.role) >= role_rank("manager"):
        raise HTTPException(403, "Only administrators can reset administrator or manager accounts")
    password = _temporary_password()
    user.password_hash = hash_password(password)
    user.must_change_password = True
    user.token_version = (user.token_version or 0) + 1
    db.commit()
    audit(
        db, "admin.access_reset", user_id=actor.id, resource_type="user", resource_id=user.id, request=request
    )
    return TemporaryAccess(user=UserOut.model_validate(user), temporary_password=password)


def _rows(q) -> list[dict]:
    return [
        {
            "id": r.id,
            "ts": r.ts,
            "user_id": r.user_id,
            "action": r.action,
            "resource_type": r.resource_type,
            "resource_id": r.resource_id,
            "ip": r.ip,
            "details": r.details,
        }
        for r in q
    ]


@router.get("/audit")
def audit_log(
    kind: str = "audit",
    limit: int = 1000,
    user_id: str | None = None,
    _: User = Depends(require_perm("audit.view")),
    db: Session = Depends(get_db),
):
    """All users' audit records (kind=audit) or activity (kind=activity), most recent first."""
    if kind not in ("audit", "activity"):
        raise HTTPException(422, "kind must be audit or activity")
    q = select(AuditLog).where(kind_condition(kind)).order_by(AuditLog.id.desc()).limit(min(limit, 5000))
    if user_id:
        q = q.where(AuditLog.user_id == user_id)
    return _rows(db.scalars(q))
