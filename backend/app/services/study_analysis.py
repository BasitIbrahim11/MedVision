"""One analysis per study and pipeline version, shared by every section and by the assistant.

Sections never start imaging inference themselves: they ask for the study's *current* analysis (completed with
the running pipeline version), which is reused if it exists, joined if one is already queued or running, and
started only when neither exists.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db_models import Analysis, Study
from app.services import jobs


def pipeline_version() -> str:
    from app.pipeline.analyze import PIPELINE_VERSION

    return PIPELINE_VERSION


def _rows(db: Session, study_id: str) -> list[Analysis]:
    return list(
        db.scalars(
            select(Analysis).where(Analysis.study_id == study_id).order_by(Analysis.created_at.desc())
        ).all()
    )


def is_current(a: Analysis, study: Study | None = None) -> bool:
    """Completed with the running pipeline version (and, given the study, for its current modality - a modality
    corrected in the Image Library makes earlier analyses outdated)."""
    r = a.result or {}
    if a.status != "completed" or r.get("pipeline_version") != pipeline_version():
        return False
    return study is None or (r.get("modality") or {}).get("resolved", study.modality) == study.modality


def ensure(db: Session, study: Study) -> tuple[Analysis, bool]:
    """(analysis, started): the current analysis, else the one in progress, else a newly queued one."""
    rows = _rows(db, study.id)
    done = next((a for a in rows if is_current(a, study)), None)
    if done:
        return done, False
    pending = next((a for a in rows if a.status in ("queued", "running")), None)
    if pending:
        return pending, False
    a = Analysis(study_id=study.id, owner_id=study.owner_id)
    db.add(a)
    db.commit()
    jobs.enqueue("vision", "app.pipeline.analyze.run_analysis", a.id)
    db.refresh(a)
    return a, True
