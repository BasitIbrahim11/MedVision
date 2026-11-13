from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.db import get_db
from app.core.security import require_role
from app.db_models import AuditLog, User
from app.schemas.api import RoleIn, UserOut

router = APIRouter(prefix="/api/admin", tags=["admin"])
admin_only = require_role("admin")


@router.get("/users", response_model=list[UserOut])
def list_users(_: User = Depends(admin_only), db: Session = Depends(get_db)):
    return db.scalars(select(User).order_by(User.created_at)).all()


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(
    user_id: str,
    body: RoleIn,
    request: Request,
    admin: User = Depends(admin_only),
    db: Session = Depends(get_db),
):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "Not found")
    if user.id == admin.id and (body.role not in (None, "admin") or body.is_active is False):
        raise HTTPException(400, "Administrators cannot demote or deactivate themselves")
    if body.role is not None:
        user.role = body.role
    if body.is_active is not None:
        user.is_active = body.is_active
    db.commit()
    audit(
        db,
        "admin.user_updated",
        user_id=admin.id,
        resource_type="user",
        resource_id=user.id,
        request=request,
        role=user.role,
        is_active=user.is_active,
    )
    return user


@router.get("/audit")
def audit_log(
    limit: int = 200, action: str | None = None, _: User = Depends(admin_only), db: Session = Depends(get_db)
):
    q = select(AuditLog).order_by(AuditLog.id.desc()).limit(min(limit, 1000))
    if action:
        q = q.where(AuditLog.action.startswith(action))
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
        for r in db.scalars(q)
    ]
