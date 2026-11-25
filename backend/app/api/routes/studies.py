from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai.registry import MODALITY_SUPPORT
from app.api.deps import get_series, get_study
from app.core.audit import audit
from app.core.config import get_settings
from app.core.db import get_db
from app.core.security import has, owned_by_scope, require_perm, require_view
from app.db_models import Analysis, Study, User
from app.imaging import render
from app.imaging.io import IngestError
from app.schemas.api import AnalysisIn, AnalysisOut, StudyOut, StudyPatch
from app.services import ingest, jobs, storage, study_analysis

router = APIRouter(prefix="/api", tags=["studies"])
PNG = {"Cache-Control": "private, max-age=300"}
can_view = require_view()  # every section opens the studies and images it works with
can_create = require_perm("studies.create")
can_edit = require_perm("studies.edit")
can_delete = require_perm("studies.delete")
can_run = require_perm("analysis.run")


@router.post("/studies", response_model=StudyOut, status_code=201)
async def upload_study(
    request: Request,
    files: list[UploadFile] = File(...),
    title: str = Form(""),
    modality: str = Form(""),
    body_part: str = Form(""),
    specimen: str = Form("", max_length=64),
    patient_ref: str = Form(""),
    acquired_on: str = Form(""),
    notes: str = Form(""),
    channel_labels: str = Form(""),
    user: User = Depends(can_create),
    db: Session = Depends(get_db),
):
    limit = get_settings().max_upload_mb * 1024 * 1024
    payload, total = [], 0
    for f in files:
        data = await f.read()
        total += len(data)
        if total > limit:
            raise HTTPException(413, f"Upload exceeds {get_settings().max_upload_mb} MB")
        payload.append((f.filename or "upload", data))
    labels = [x.strip() for x in channel_labels.split(",") if x.strip()] or None
    try:
        study, warnings = ingest.create_study(
            db,
            user,
            payload,
            title=title.strip(),
            declared=modality or None,
            body_part=body_part,
            specimen=specimen.strip(),
            patient_ref=patient_ref,
            acquired_on=acquired_on,
            notes=notes,
            channel_labels=labels,
        )
    except IngestError as exc:
        db.rollback()
        raise HTTPException(422, str(exc)) from exc
    audit(
        db,
        "study.upload",
        user_id=user.id,
        resource_type="study",
        resource_id=study.id,
        request=request,
        modality=study.modality,
        series=len(study.series),
        bytes=total,
    )
    out = StudyOut.model_validate(study)
    out.warnings = warnings
    return out


# a filter value covering every radiograph (chest and other body regions): one X-ray category, two analysis paths
RADIOGRAPH_CODES = ("CXR", "XR")


@router.get("/studies", response_model=list[StudyOut])
def list_studies(
    modality: str | None = None,
    q: str | None = None,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    stmt = owned_by_scope(select(Study).order_by(Study.created_at.desc()), Study, user, study_col=Study.id)
    if modality:
        code = modality.upper()
        stmt = stmt.where(Study.modality.in_(RADIOGRAPH_CODES) if code == "XR*" else Study.modality == code)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(
            Study.title.ilike(like)
            | Study.patient_ref.ilike(like)
            | Study.notes.ilike(like)
            | Study.body_part.ilike(like)
            | Study.specimen.ilike(like)
        )
    studies = db.scalars(stmt).all()
    # status of each study's latest analysis (Image Library "processing status")
    latest = (
        select(Analysis.study_id, func.max(Analysis.created_at).label("ts"))
        .where(Analysis.study_id.in_([s.id for s in studies]))
        .group_by(Analysis.study_id)
        .subquery()
    )
    status = dict(
        db.execute(
            select(Analysis.study_id, Analysis.status).join(
                latest, (Analysis.study_id == latest.c.study_id) & (Analysis.created_at == latest.c.ts)
            )
        ).all()
    )
    out = []
    for s in studies:
        o = StudyOut.model_validate(s)
        o.analysis_status = status.get(s.id, "none")
        out.append(o)
    return out


@router.get("/studies/{study_id}", response_model=StudyOut)
def read_study(
    study_id: str, request: Request, user: User = Depends(can_view), db: Session = Depends(get_db)
):
    study = get_study(db, user, study_id)
    audit(db, "study.view", user_id=user.id, resource_type="study", resource_id=study.id, request=request)
    if study.owner_id != user.id:  # another user's record, opened through sharing or the all-records scope
        audit(
            db,
            "record.shared_access",
            user_id=user.id,
            resource_type="study",
            resource_id=study.id,
            request=request,
            owner_id=study.owner_id,
            via="all records" if has(user, "records.all") else "share",
        )
    return study


@router.patch("/studies/{study_id}", response_model=StudyOut)
def update_study(
    study_id: str,
    body: StudyPatch,
    request: Request,
    user: User = Depends(can_edit),
    db: Session = Depends(get_db),
):
    study = get_study(db, user, study_id, write=True)
    if body.title is not None and not body.title.strip():
        raise HTTPException(422, "Title cannot be empty")
    if body.modality is not None and body.modality != study.modality:
        if body.modality not in MODALITY_SUPPORT:
            raise HTTPException(422, f"Unknown modality '{body.modality}'")
        # analyses are kept; they stop being 'current' and the study is re-analysed for the corrected modality
        study.modality, study.modality_source = body.modality, "user"
    for field in ("title", "patient_ref", "acquired_on", "notes", "body_part", "specimen"):
        value = getattr(body, field)
        if value is not None:
            setattr(study, field, value.strip() if field == "title" else value)
    if body.series_labels:
        for s in study.series:
            if s.id in body.series_labels:
                s.label = body.series_labels[s.id][:64]
    db.commit()
    db.refresh(study)
    changed = sorted(k for k, v in body.model_dump(exclude_none=True).items() if v != "")
    audit(
        db,
        "study.update",
        user_id=user.id,
        resource_type="study",
        resource_id=study.id,
        request=request,
        fields=changed,
    )
    return study


@router.delete("/studies/{study_id}", status_code=204)
def delete_study(
    study_id: str, request: Request, user: User = Depends(can_delete), db: Session = Depends(get_db)
):
    study = get_study(db, user, study_id, write=True)
    files = storage.delete_study_data(study.owner_id, study.id)
    db.delete(study)
    db.commit()
    audit(
        db,
        "study.delete",
        user_id=user.id,
        resource_type="study",
        resource_id=study_id,
        request=request,
        files_securely_deleted=files,
    )


# --------------------------------------------------------------------------- rendering


def _arrays(series, study):
    return storage.load_arrays(storage.series_key(study.owner_id, study.id, series.id))


@router.get("/series/{series_id}/info")
def series_info(series_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    series, study = get_series(db, user, series_id)
    img = _arrays(series, study)["image"]
    wc, ww = render.default_window(img, study.modality, series.meta)
    info = {
        "id": series.id,
        "ndim": series.ndim,
        "shape": series.shape,
        "spacing": series.spacing,
        "channels": series.channels,
        "window": {"center": wc, "width": ww},
        "intensity_range": [float(img.min()), float(img.max())],
        "modality": study.modality,
        "presets": render.WINDOW_PRESETS.get(study.modality, {}) if series.ndim == 3 else {},
    }
    if series.ndim == 3:
        info["planes"] = {
            p: {
                "slices": render.n_slices(img.shape, p),
                "display_shape": render.plane_slice(img, series.spacing, p, 0).display_shape,
            }
            for p in render.PLANES
        }
    else:
        info["planes"] = {"image": {"slices": 1, "display_shape": list(render.display_shape_2d(img.shape))}}
    return info


@router.get("/series/{series_id}/slice")
def series_slice(
    series_id: str,
    plane: str = "axial",
    index: int = 0,
    wc: float | None = None,
    ww: float | None = None,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    series, study = get_series(db, user, series_id)
    img = _arrays(series, study)["image"]
    if wc is None or ww is None:
        wc, ww = render.default_window(img, study.modality, series.meta)
    if series.ndim == 2:
        view = render.view_2d(img)
    else:
        if plane not in render.PLANES:
            raise HTTPException(400, "plane must be axial, coronal or sagittal")
        view = render.plane_slice(img, series.spacing, plane, index)
    return Response(render.render_view(view, wc, ww), media_type="image/png", headers=PNG)


@router.get("/series/{series_id}/thumbnail")
def series_thumbnail(series_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    series, study = get_series(db, user, series_id)
    img = _arrays(series, study)["image"]
    wc, ww = render.default_window(img, study.modality, series.meta)
    if series.ndim == 3:
        view = render.plane_slice(img, series.spacing, "axial", img.shape[2] // 2)
        data = view.data
    else:
        data = img
    return Response(render.thumbnail(data, wc, ww), media_type="image/png", headers=PNG)


# --------------------------------------------------------------------------- analyses


@router.post("/studies/{study_id}/analyses", response_model=AnalysisOut, status_code=202)
def start_analysis(
    study_id: str,
    body: AnalysisIn,
    request: Request,
    user: User = Depends(can_run),
    db: Session = Depends(get_db),
):
    study = get_study(db, user, study_id)
    a = Analysis(study_id=study.id, owner_id=study.owner_id)
    db.add(a)
    db.commit()
    audit(
        db,
        "analysis.start",
        user_id=user.id,
        resource_type="analysis",
        resource_id=a.id,
        request=request,
        study_id=study.id,
        force=body.force,
    )
    jobs.enqueue("vision", "app.pipeline.analyze.run_analysis", a.id, body.force)
    db.refresh(a)
    return a


@router.post("/studies/{study_id}/analysis", response_model=AnalysisOut)
def ensure_study_analysis(
    study_id: str,
    request: Request,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """The study's current analysis, shared by every section: reused when it exists, joined when one is in
    progress, started otherwise (so opening a study in several sections never repeats inference). Starting one
    needs the analysis.run permission."""
    study = get_study(db, user, study_id)
    a, started = study_analysis.ensure(db, study, may_start=has(user, "analysis.run"))
    if a is None:
        raise HTTPException(
            403, "This study has not been analysed yet and your role cannot start an analysis"
        )
    if started:
        audit(
            db,
            "analysis.start",
            user_id=user.id,
            resource_type="analysis",
            resource_id=a.id,
            request=request,
            study_id=study.id,
            force=False,
        )
    return a
