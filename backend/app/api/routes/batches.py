"""Batch processing for Image Analysis, Imaging Reports, Disease Diagnosis and Treatment (services/batch.py)."""

from __future__ import annotations

from collections import Counter
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_study
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import current_user, ensure_access, has
from app.db_models import BatchJob, Study, User
from app.services import batch

router = APIRouter(prefix="/api/batches", tags=["batches"])

# permission needed to start each kind (a report batch also needs analysis.run to analyse unanalysed studies; without
# it those studies are skipped with a reason)
NEEDS = {
    "analysis": ("analysis.run",),
    "diagnosis": ("analysis.run", "diagnosis.view"),
    "report": ("reports.create",),
    "treatment": ("treatment.create",),
}


class BatchIn(BaseModel):
    kind: Literal["analysis", "report", "diagnosis", "treatment"]
    study_ids: list[str] = Field(min_length=1, max_length=500)
    detail: Literal["short", "balanced", "detailed"] = "balanced"  # report and treatment batches
    reuse: bool = True  # report / treatment batches: reuse a completed document of the current analysis


def _out(db: Session, b: BatchJob) -> dict:
    studies = {
        s.id: s for s in db.scalars(select(Study).where(Study.id.in_([it.study_id for it in b.items])))
    }
    counts = Counter(it.status for it in b.items)
    done = sum(counts[k] for k in batch.TERMINAL)
    return {
        "id": b.id,
        "kind": b.kind,
        "status": b.status,
        "options": b.options,
        "cancel_requested": b.cancel_requested,
        "created_at": b.created_at,
        "finished_at": b.finished_at,
        "total": len(b.items),
        "done": done,
        "counts": {
            k: counts.get(k, 0)
            for k in ("queued", "processing", "completed", "failed", "skipped", "cancelled")
        },
        "items": [
            {
                "study_id": it.study_id,
                "title": studies[it.study_id].title if it.study_id in studies else "(deleted study)",
                "modality": studies[it.study_id].modality if it.study_id in studies else "",
                "status": it.status,
                "detail": it.detail,
                "reused": it.reused,
                "attempts": it.attempts,
                "analysis_id": it.analysis_id,
                "report_id": it.report_id,
                "treatment_id": it.treatment_id,
                "updated_at": it.updated_at,
            }
            for it in b.items
        ],
    }


def _get(db: Session, user: User, batch_id: str) -> BatchJob:
    b = db.get(BatchJob, batch_id)
    if b is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, b.owner_id)
    return b


@router.post("", status_code=202)
def create_batch(
    body: BatchIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
):
    missing = [p for p in NEEDS[body.kind] if not has(user, p)]
    if missing:
        raise HTTPException(403, "Your role cannot run this batch operation")
    ids = list(dict.fromkeys(body.study_ids))  # one item per study, in the order selected
    studies = [get_study(db, user, sid) for sid in ids]  # 404 for any study outside the user's scope
    dup = batch.active_duplicate(db, user, body.kind, ids)
    if dup:  # repeated click: the same batch is still running
        return _out(db, dup)
    b = batch.create(db, user, body.kind, studies, {"detail": body.detail, "reuse": body.reuse})
    audit(db, "batch.create", user_id=user.id, resource_type="batch", resource_id=b.id, request=request,
          kind=body.kind, studies=len(ids))  # fmt: skip
    db.refresh(b)
    return _out(db, b)


@router.get("")
def list_batches(
    kind: str | None = None,
    limit: int = 20,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    q = select(BatchJob).where(BatchJob.owner_id == user.id).order_by(BatchJob.created_at.desc())
    if kind:
        q = q.where(BatchJob.kind == kind)
    out = []
    for b in db.scalars(q.limit(min(limit, 100))):
        batch.sync(db, b)
        out.append(_out(db, b))
    db.commit()
    return out


@router.get("/{batch_id}")
def read_batch(batch_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    b = _get(db, user, batch_id)
    batch.sync(db, b)
    db.commit()
    return _out(db, b)


@router.post("/{batch_id}/cancel")
def cancel_batch(
    batch_id: str, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
):
    b = _get(db, user, batch_id)
    if b.owner_id != user.id:
        raise HTTPException(403, "Only the user who started the batch can cancel it")
    batch.cancel(db, b)
    audit(db, "batch.cancel", user_id=user.id, resource_type="batch", resource_id=b.id, request=request)
    return _out(db, b)


@router.post("/{batch_id}/retry", status_code=202)
def retry_batch(
    batch_id: str, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
):
    b = _get(db, user, batch_id)
    if b.owner_id != user.id:
        raise HTTPException(403, "Only the user who started the batch can retry it")
    if any(not has(user, p) for p in NEEDS[b.kind]):
        raise HTTPException(403, "Your role cannot run this batch operation")
    n = batch.retry(db, b)
    audit(
        db, "batch.retry", user_id=user.id, resource_type="batch", resource_id=b.id, request=request, items=n
    )
    db.refresh(b)
    return _out(db, b)
