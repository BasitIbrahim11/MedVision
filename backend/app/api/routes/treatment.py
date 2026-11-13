from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import completed_analysis
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import current_user, ensure_access, require_role
from app.db_models import Analysis, TreatmentBrief, User
from app.schemas.api import TreatmentIn, TreatmentOut, TreatmentReviewIn
from app.services import jobs, treatment

router = APIRouter(prefix="/api/treatment", tags=["treatment"])


def _get(db: Session, user: User, brief_id: str) -> TreatmentBrief:
    b = db.get(TreatmentBrief, brief_id)
    if b is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, b.owner_id)
    return b


@router.post("", response_model=TreatmentOut, status_code=202)
def create_brief(
    body: TreatmentIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
):
    a = completed_analysis(db, user, body.analysis_id)
    try:
        b = treatment.create_brief(db, user.id, a, body.finding_ids, body.detail, body.patient_context)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if b.status == "completed":  # nothing to address: answered immediately, no generation
        return b
    audit(
        db,
        "treatment.create",
        user_id=user.id,
        resource_type="treatment",
        resource_id=b.id,
        request=request,
        condition=b.condition,
    )
    jobs.enqueue("llm", "app.services.treatment.generate_treatment", b.id)
    db.refresh(b)
    return b


@router.get("", response_model=list[TreatmentOut])
def list_briefs(
    analysis_id: str | None = None,
    study_id: str | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    q = select(TreatmentBrief).order_by(TreatmentBrief.created_at.desc())
    if user.role != "admin":
        q = q.where(TreatmentBrief.owner_id == user.id)
    if analysis_id:
        q = q.where(TreatmentBrief.analysis_id == analysis_id)
    if study_id:  # every analysis of that study (results always belong to the selected study)
        q = q.where(TreatmentBrief.analysis_id.in_(select(Analysis.id).where(Analysis.study_id == study_id)))
    return db.scalars(q.limit(200)).all()


@router.get("/{brief_id}", response_model=TreatmentOut)
def read_brief(brief_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return _get(db, user, brief_id)


@router.post("/{brief_id}/review", response_model=TreatmentOut)
def review_brief(
    brief_id: str,
    body: TreatmentReviewIn,
    request: Request,
    user: User = Depends(require_role("clinician", "admin")),
    db: Session = Depends(get_db),
):
    b = _get(db, user, brief_id)
    if b.status != "completed":
        raise HTTPException(409, "Only completed briefs can be reviewed")
    b.reviewed_by, b.reviewed_at, b.review_note = user.full_name, datetime.now(UTC), body.note
    b.content = {**b.content, "review_status": f"reviewed by {user.full_name}"}
    db.commit()
    audit(
        db, "treatment.review", user_id=user.id, resource_type="treatment", resource_id=b.id, request=request
    )
    return b


@router.delete("/{brief_id}", status_code=204)
def delete_brief(brief_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    b = _get(db, user, brief_id)
    db.delete(b)
    db.commit()
