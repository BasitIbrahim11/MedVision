"""Audit logging for every access to or change of medical data."""

from __future__ import annotations

import logging

from fastapi import Request
from sqlalchemy.orm import Session

from app.db_models import AuditLog

log = logging.getLogger("medvision.audit")


def audit(
    db: Session,
    action: str,
    *,
    user_id: str | None = None,
    resource_type: str = "",
    resource_id: str = "",
    request: Request | None = None,
    **details,
) -> None:
    ip = request.client.host if request is not None and request.client else ""
    db.add(
        AuditLog(
            user_id=user_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            ip=ip,
            details=details,
        )
    )
    db.commit()
    log.info("audit action=%s user=%s %s=%s", action, user_id, resource_type, resource_id)
