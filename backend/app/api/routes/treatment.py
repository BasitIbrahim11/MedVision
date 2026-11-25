from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import completed_analysis, study_id_of
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import ensure_access, owned_by_scope, require_any_perm, require_perm
from app.db_models import Analysis, Study, TreatmentBrief, User
from app.schemas.api import TreatmentIn, TreatmentOut, TreatmentReviewIn
from app.services import export, jobs, treatment

router = APIRouter(prefix="/api/treatment", tags=["treatment"])
can_view = require_any_perm("treatment.view", "findings.view", "findings.review")
can_create = require_perm("treatment.create")
can_delete = require_perm("treatment.delete")


def _get(db: Session, user: User, brief_id: str, *, write: bool = False) -> TreatmentBrief:
    b = db.get(TreatmentBrief, brief_id)
    if b is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, b.owner_id, write=write, db=db, study_id=study_id_of(db, b.analysis_id))
    return b


def _study(db: Session, b: TreatmentBrief) -> Study | None:
    a = db.get(Analysis, b.analysis_id) if b.analysis_id else None
    return db.get(Study, a.study_id) if a else None


@router.post("", response_model=TreatmentOut, status_code=202)
def create_brief(
    body: TreatmentIn, request: Request, user: User = Depends(can_create), db: Session = Depends(get_db)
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
    limit: int = 500,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    q = owned_by_scope(
        select(TreatmentBrief, Study)
        .outerjoin(Analysis, Analysis.id == TreatmentBrief.analysis_id)
        .outerjoin(Study, Study.id == Analysis.study_id)
        .order_by(TreatmentBrief.created_at.desc()),
        TreatmentBrief,
        user,
        study_col=Study.id,
    )
    if analysis_id:
        q = q.where(TreatmentBrief.analysis_id == analysis_id)
    if study_id:  # every analysis of that study (results always belong to the selected study)
        q = q.where(Study.id == study_id)
    out = []
    for b, study in db.execute(q.limit(min(limit, 1000))).all():
        o = TreatmentOut.model_validate(b)
        if study is not None:
            o.study_id, o.study_title, o.modality = study.id, study.title, study.modality
        out.append(o)
    return out


@router.get("/{brief_id}", response_model=TreatmentOut)
def read_brief(brief_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    b = _get(db, user, brief_id)
    o = TreatmentOut.model_validate(b)
    study = _study(db, b)
    if study is not None:
        o.study_id, o.study_title, o.modality = study.id, study.title, study.modality
    return o


@router.get("/{brief_id}/export")
def export_brief(
    brief_id: str,
    request: Request,
    format: str = "pdf",
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """Download a completed treatment & clinical management summary (PDF or DOCX) without regenerating it."""
    b = _get(db, user, brief_id)
    if b.status != "completed":
        raise HTTPException(409, f"Summary is {b.status}")
    study = _study(db, b)
    data, mime = export.render(
        export.treatment_document(b, study.title if study else "study deleted"), format
    )
    audit(
        db,
        "treatment.export",
        user_id=user.id,
        resource_type="treatment",
        resource_id=b.id,
        request=request,
        format=format,
    )
    return export.attachment(data, mime, f"medvision-treatment-{b.id[:8]}.{format}")


@router.post("/{brief_id}/review", response_model=TreatmentOut)
def review_brief(
    brief_id: str,
    body: TreatmentReviewIn,
    request: Request,
    user: User = Depends(require_perm("findings.review")),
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
def delete_brief(
    brief_id: str, request: Request, user: User = Depends(can_delete), db: Session = Depends(get_db)
):
    b = _get(db, user, brief_id, write=True)
    db.delete(b)
    db.commit()
    audit(
        db,
        "treatment.delete",
        user_id=user.id,
        resource_type="treatment",
        resource_id=brief_id,
        request=request,
    )
