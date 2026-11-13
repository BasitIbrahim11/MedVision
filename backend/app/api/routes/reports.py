from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import completed_analysis
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import current_user, ensure_access, require_role
from app.db_models import Analysis, Report, User
from app.schemas.api import ReportIn, ReportOut
from app.services import export, jobs, reports

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _get(db: Session, user: User, report_id: str) -> Report:
    rep = db.get(Report, report_id)
    if rep is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, rep.owner_id)
    return rep


@router.post("", response_model=ReportOut, status_code=202)
def create_report(
    body: ReportIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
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
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    q = select(Report).order_by(Report.created_at.desc())
    if user.role != "admin":
        q = q.where(Report.owner_id == user.id)
    if analysis_id:
        q = q.where(Report.analysis_id == analysis_id)
    if study_id:  # every analysis of that study (results always belong to the selected study)
        q = q.where(Report.analysis_id.in_(select(Analysis.id).where(Analysis.study_id == study_id)))
    return db.scalars(q.limit(200)).all()


@router.get("/{report_id}", response_model=ReportOut)
def read_report(report_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    return _get(db, user, report_id)


@router.post("/{report_id}/finalise", response_model=ReportOut, status_code=202)
def finalise(
    report_id: str,
    request: Request,
    user: User = Depends(require_role("clinician", "admin")),
    db: Session = Depends(get_db),
):
    """Sign off a report. Allowed only when a clinician has reviewed every primary AI-detected finding; the final
    report is rebuilt from the confirmed findings."""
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
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    rep = _get(db, user, report_id)
    if rep.status != "completed":
        raise HTTPException(409, f"Report is {rep.status}")
    if format == "pdf":
        data, mime = export.to_pdf(rep.content), "application/pdf"
    elif format == "docx":
        data = export.to_docx(rep.content)
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    else:
        raise HTTPException(400, "format must be pdf or docx")
    audit(
        db,
        "report.export",
        user_id=user.id,
        resource_type="report",
        resource_id=rep.id,
        request=request,
        format=format,
    )
    return Response(
        data,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="medvision-report-{rep.id[:8]}.{format}"'},
    )


@router.delete("/{report_id}", status_code=204)
def delete_report(report_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    rep = _get(db, user, report_id)
    db.delete(rep)
    db.commit()
