"""Configurable data retention: studies older than MEDVISION_RETENTION_DAYS are
securely deleted (encrypted files overwritten, rows cascade-deleted, audit-logged)."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from app.core.audit import audit
from app.core.config import get_settings
from app.core.db import session_scope
from app.db_models import Study
from app.services import storage

log = logging.getLogger("medvision.retention")


def purge_expired(now: datetime | None = None) -> int:
    days = get_settings().retention_days
    if days <= 0:
        return 0
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days)
    removed = 0
    with session_scope() as db:
        for study in db.scalars(select(Study).where(Study.created_at < cutoff)).all():
            files = storage.delete_study_data(study.owner_id, study.id)
            sid, owner = study.id, study.owner_id
            db.delete(study)
            db.commit()
            audit(
                db,
                "retention.purge",
                user_id=None,
                resource_type="study",
                resource_id=sid,
                owner_id=owner,
                files_securely_deleted=files,
                retention_days=days,
            )
            removed += 1
    if removed:
        log.info("retention purged %d studies older than %d days", removed, days)
    return removed


def loop(interval_s: int = 24 * 3600) -> None:
    while True:
        try:
            purge_expired()
        except Exception:
            log.exception("retention run failed")
        time.sleep(interval_s)
