from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import completed_analysis, study_id_of
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import ensure_access, owned_by_scope, require_any_perm, require_perm
from app.db_models import Analysis, Report, Study, User
from app.schemas.api import ReportIn, ReportOut
from app.services import export, jobs, reports

router = APIRouter(prefix="/api/reports", tags=["reports"])
can_view = require_any_perm(
    "reports.view", "findings.view", "findings.review"
)  # reviewers see the reports they sign off
can_create = require_perm("reports.create")
can_delete = require_perm("reports.delete")


def _get(db: Session, user: User, report_id: str, *, write: bool = False) -> Report:
    rep = db.get(Report, report_id)
    if rep is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, rep.owner_id, write=write, db=db, study_id=study_id_of(db, rep.analysis_id))
    return rep


@router.post("", response_model=ReportOut, status_code=202)
def create_report(
    body: ReportIn, request: Request, user: User = Depends(can_create), db: Session = Depends(get_db)
):
    a = completed_analysis(db, user, body.analysis_id)
    rep = Report(analysis_id=a.id, owner_id=a.owner_id, detail=body.detail)
    db.add(rep)
    db.commit()
    audit(
        db,
        "report.create",
        user_id=user.id,
        resource_type="report",
        resource_id=rep.id,
        request=request,
        analysis_id=a.id,
        detail=body.detail,
    )
    jobs.enqueue("llm", "app.services.reports.generate_report", rep.id)
    db.refresh(rep)
    return rep


@router.get("", response_model=list[ReportOut])
def list_reports(
    analysis_id: str | None = None,
    study_id: str | None = None,
    limit: int = 500,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    q = owned_by_scope(
        select(Report, Study)
        .join(Analysis, Analysis.id == Report.analysis_id)
        .join(Study, Study.id == Analysis.study_id)
        .order_by(Report.created_at.desc()),
        Report,
        user,
        study_col=Study.id,
    )
    if analysis_id:
        q = q.where(Report.analysis_id == analysis_id)
    if study_id:  # every analysis of that study (results always belong to the selected study)
        q = q.where(Study.id == study_id)
    out = []
    for rep, study in db.execute(q.limit(min(limit, 1000))).all():
        o = ReportOut.model_validate(rep)
        o.study_id, o.study_title, o.modality = study.id, study.title, study.modality
        out.append(o)
    return out


@router.get("/{report_id}", response_model=ReportOut)
def read_report(report_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    return _get(db, user, report_id)


@router.post("/{report_id}/finalise", response_model=ReportOut, status_code=202)
def finalise(
    report_id: str,
    request: Request,
    user: User = Depends(require_perm("findings.review")),
    db: Session = Depends(get_db),
):
    """Sign off a report (findings.review permission). Allowed only when every primary AI-detected finding has been
    reviewed; the final report is rebuilt from the confirmed findings."""
    rep = _get(db, user, report_id)
    if rep.status != "completed":
        raise HTTPException(409, f"Report is {rep.status}")
    a = db.get(Analysis, rep.analysis_id)
    pending = reports.ready_to_finalise(a)
    if pending:
        raise HTTPException(409, "Review these findings before finalising: " + ", ".join(pending))
    rep.status = "queued"
    db.commit()
    audit(db, "report.finalise", user_id=user.id, resource_type="report", resource_id=rep.id, request=request)
    jobs.enqueue("llm", "app.services.reports.finalise_report", rep.id, user.full_name)
    db.refresh(rep)
    return rep


@router.get("/{report_id}/export")
def export_report(
    report_id: str,
    request: Request,
    format: str = "pdf",
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    rep = _get(db, user, report_id)
    if rep.status != "completed":
        raise HTTPException(409, f"Report is {rep.status}")
    data, mime = export.render(rep.content, format)
    audit(
        db,
        "report.export",
        user_id=user.id,
        resource_type="report",
        resource_id=rep.id,
        request=request,
        format=format,
    )
    return export.attachment(data, mime, f"medvision-report-{rep.id[:8]}.{format}")


@router.delete("/{report_id}", status_code=204)
def delete_report(
    report_id: str, request: Request, user: User = Depends(can_delete), db: Session = Depends(get_db)
):
    rep = _get(db, user, report_id, write=True)
    db.delete(rep)
    db.commit()
    audit(
        db, "report.delete", user_id=user.id, resource_type="report", resource_id=report_id, request=request
    )
