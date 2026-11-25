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


# ----------------------------------------------------------------------------- activity vs audit
# User Activity: what people did with the application (sign-in/out, opening studies, running analyses, generating
# reports, comparisons, summaries, questions). Audit Logs: security and governance events (accounts, roles,
# permissions, sharing, sign-off, record modifications and deletions, failed sign-ins, system changes).
AUDIT_PREFIXES = ("admin.", "system.", "share.")
AUDIT_ACTIONS = {
    "user.register",
    "user.login_failed",
    "user.login_rate_limited",
    "user.register_rate_limited",
    "user.password_change_failed",
    "user.password_change_rate_limited",
    "user.login_pending",
    "user.password_changed",
    "study.update",
    "study.delete",
    "analysis.delete",
    "analysis.review",
    "report.finalise",
    "report.delete",
    "comparison.delete",
    "treatment.review",
    "treatment.delete",
    "conversation.delete",
    "knowledge.ingest",
    "record.shared_access",
}


def is_audit(action: str) -> bool:
    return action in AUDIT_ACTIONS or action.startswith(AUDIT_PREFIXES)


def kind_condition(kind: str):
    """SQL condition selecting audit-log rows of one kind ("audit" or "activity")."""
    from sqlalchemy import false, or_

    cond = or_(
        AuditLog.action.in_(AUDIT_ACTIONS), *[AuditLog.action.startswith(p) for p in AUDIT_PREFIXES], false()
    )
    return cond if kind == "audit" else ~cond
