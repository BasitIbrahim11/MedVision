from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from scipy import ndimage
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent import clinical
from app.agent.clinical import REGION_DISPLAY
from app.api.deps import get_analysis
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import has, owned_by_scope, require_any_perm, require_perm, require_view
from app.db_models import Analysis, AuditLog, Series, Study, User
from app.imaging import render
from app.schemas.api import AnalysisOut, AnalysisSummary, ReviewIn
from app.services import storage
from app.services.diagnosis import diagnosis_view
from app.services.image_description import describe

router = APIRouter(prefix="/api/analyses", tags=["analyses"])
can_view = require_view()  # analyses back the images shown in every section
description_reader = require_any_perm("analysis.view", "findings.view", "findings.review")
diagnosis_reader = require_any_perm("diagnosis.view", "findings.view", "findings.review")
reviewer = require_perm("findings.review")
technical_reader = require_any_perm("findings.view", "findings.review", "audit.view")


def summarize(a: Analysis, study: Study | None) -> AnalysisSummary:
    findings = [f for f in (a.result or {}).get("findings", []) if not clinical.is_secondary(f)]
    return AnalysisSummary(
        id=a.id,
        study_id=a.study_id,
        status=a.status,
        created_at=a.created_at,
        completed_at=a.completed_at,
        runtime_ms=a.runtime_ms,
        study_title=study.title if study else "",
        modality=study.modality if study else "",
        n_suspected=sum(f["status"] in ("suspected", "present") for f in findings),
        n_urgent=sum(f.get("urgency") == "urgent" and f["status"] != "not_detected" for f in findings),
        supported=(a.result or {}).get("supported"),
        assessment=((a.result or {}).get("assessment") or {}).get("category"),
        positive_findings=[
            clinical.name(f)
            for f in findings
            if f["status"] in ("suspected", "present") and not f.get("exploratory")
        ][:4],
    )


@router.get("", response_model=list[AnalysisSummary])
def list_analyses(
    study_id: str | None = None,
    status: str | None = None,
    limit: int = 200,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    stmt = (
        select(Analysis, Study)
        .join(Study, Study.id == Analysis.study_id)
        .order_by(Analysis.created_at.desc())
    )
    stmt = owned_by_scope(stmt, Analysis, user, study_col=Analysis.study_id)
    if study_id:
        stmt = stmt.where(Analysis.study_id == study_id)
    if status:
        stmt = stmt.where(Analysis.status == status)
    return [summarize(a, s) for a, s in db.execute(stmt.limit(min(limit, 1000))).all()]


@router.get("/{analysis_id}", response_model=AnalysisOut)
def read_analysis(
    analysis_id: str, request: Request, user: User = Depends(can_view), db: Session = Depends(get_db)
):
    a = get_analysis(db, user, analysis_id)
    audit(db, "analysis.view", user_id=user.id, resource_type="analysis", resource_id=a.id, request=request)
    return a


@router.delete("/{analysis_id}", status_code=204)
def delete_analysis(
    analysis_id: str,
    request: Request,
    user: User = Depends(require_perm("studies.delete")),
    db: Session = Depends(get_db),
):
    a = get_analysis(db, user, analysis_id, write=True)
    storage.store().delete_prefix(storage.artifact_key(a.owner_id, a.study_id, a.id, "").rstrip("/"))
    db.delete(a)
    db.commit()
    audit(
        db,
        "analysis.delete",
        user_id=user.id,
        resource_type="analysis",
        resource_id=analysis_id,
        request=request,
    )


def _localization(a: Analysis, loc_id: str) -> dict:
    for loc in (a.result or {}).get("localizations", []):
        if loc["id"] == loc_id:
            return loc
    raise HTTPException(404, "Localization not found")


def _raster_slice(db: Session, loc: dict, plane: str, index: int) -> tuple[np.ndarray, tuple[int, int]]:
    """One slice of a mask / heatmap localisation in plane orientation, and the display shape it is drawn at."""
    if loc["kind"] not in ("mask", "heatmap"):
        raise HTTPException(400, "Localization is not a raster overlay")
    series = db.get(Series, loc["series_id"])
    arrays = storage.load_arrays(loc["storage_key"])
    data = arrays.get("mask") if loc["kind"] == "mask" else arrays.get("heat")
    if series.ndim == 3:
        view = render.plane_slice(data, series.spacing, plane, index)
        return view.data, view.display_shape
    return data, render.display_shape_2d(data.shape)


@router.get("/{analysis_id}/overlay/{loc_id}")
def overlay(
    analysis_id: str,
    loc_id: str,
    plane: str = "axial",
    index: int = 0,
    style: str = "fill",
    value: int | None = None,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """RGBA PNG of a mask or heatmap localisation, in the display space of the series slice.
    ``value`` restricts a label mask to one label (e.g. one lesion region or one tumour sub-region)."""
    a = get_analysis(db, user, analysis_id)
    loc = _localization(a, loc_id)
    plane_data, shape = _raster_slice(db, loc, plane, index)
    if loc["kind"] == "mask":
        colors = loc.get("colors") or {"1": "#22d3ee"}
        if value is not None:
            if str(value) not in colors:
                raise HTTPException(404, "Label value not in this localisation")
            colors = {str(value): colors[str(value)]}
        png = render.mask_overlay(plane_data, colors, shape, style=style)
    else:
        png = render.heatmap_overlay(plane_data.astype("float32") / 255.0, shape)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


@router.get("/{analysis_id}/label-boxes/{loc_id}")
def label_boxes(
    analysis_id: str,
    loc_id: str,
    plane: str = "axial",
    index: int = 0,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """Where each label of a mask localisation lies on one slice: its bounding rectangle in the same display pixels
    as the overlay (for name badges beside the outline). Labels absent from the slice are not listed."""
    a = get_analysis(db, user, analysis_id)
    loc = _localization(a, loc_id)
    if loc["kind"] != "mask":
        raise HTTPException(400, "Localization is not a label mask")
    plane_data, (h, w) = _raster_slice(db, loc, plane, index)
    lab = np.asarray(plane_data).astype(np.int32)
    fy, fx = h / lab.shape[0], w / lab.shape[1]
    known = set(loc.get("colors") or {"1": ""})
    return [
        {"value": v, "rect": [sl[1].start * fx, sl[0].start * fy, sl[1].stop * fx, sl[0].stop * fy]}
        for v, sl in enumerate(ndimage.find_objects(lab), 1)
        if sl is not None and str(v) in known
    ]


@router.get("/{analysis_id}/boxes")
def boxes(
    analysis_id: str,
    series_id: str,
    plane: str = "image",
    index: int = 0,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """Detection boxes projected into display pixel coordinates of one slice."""
    a = get_analysis(db, user, analysis_id)
    series = db.get(Series, series_id)
    if series is None or series.study_id != a.study_id:
        raise HTTPException(404, "Series not found")
    findings_by_loc = {lid: f for f in a.result.get("findings", []) for lid in f.get("localization_ids", [])}
    out = []
    for loc in a.result.get("localizations", []):
        if loc["series_id"] != series_id or loc["kind"] not in ("bbox", "bbox3d"):
            continue
        if loc["kind"] == "bbox":  # 2D pixel box -> (possibly downsampled) display space
            f2d = render.display_shape_2d(series.shape)[0] / series.shape[0]
            rect = [v * f2d for v in loc["box"]]
        else:
            rect = render.box3d_to_display(loc["box"], series.shape, series.spacing, plane, index)
        if rect is None:
            continue
        f = findings_by_loc.get(loc["id"])
        out.append(
            {
                "id": loc["id"],
                "rect": rect,
                "label": REGION_DISPLAY.get(loc["label"], loc["label"]),
                "score": loc.get("score"),  # transparency only; not drawn in clinical views
                "source": loc["source"],
                "finding_id": f["id"] if f else None,
                "status": f["status"] if f else None,
            }
        )
    return out


@router.get("/{analysis_id}/diagnosis")
def diagnosis(
    analysis_id: str,
    request_technical: bool = Query(False, alias="technical"),
    user: User = Depends(diagnosis_reader),
    db: Session = Depends(get_db),
):
    """Diagnosis view: positive findings (validated primary outputs first), each with the localised
    abnormalities that support it and a modality-specific reference description of every abnormality type.
    Regions come only from detection/segmentation/tile-classification outputs; attribution maps are excluded."""
    a = get_analysis(db, user, analysis_id)
    if a.status != "completed":
        raise HTTPException(409, f"Analysis is {a.status}")
    technical = request_technical and (has(user, "findings.view") or has(user, "findings.review"))
    return diagnosis_view(a, db.get(Study, a.study_id), technical=technical)


@router.post("/{analysis_id}/reviews", response_model=AnalysisOut)
def review_finding(
    analysis_id: str,
    body: ReviewIn,
    request: Request,
    user: User = Depends(reviewer),
    db: Session = Depends(get_db),
):
    """Clinician confirmation/rejection (findings.review permission). Only reviewed findings are ever shown as
    'confirmed'; AI output is never labelled clinician-confirmed without such a review."""
    a = get_analysis(db, user, analysis_id)
    if body.finding_id not in {f["id"] for f in a.result.get("findings", [])}:
        raise HTTPException(404, "Finding not found")
    reviews = dict(a.reviews or {})
    reviews[body.finding_id] = {
        "decision": body.decision,
        "note": body.note,
        "reviewer": user.full_name,
        "reviewer_id": user.id,
        "at": datetime.now(UTC).isoformat(),
    }
    a.reviews = reviews
    db.commit()
    audit(
        db,
        "analysis.review",
        user_id=user.id,
        resource_type="analysis",
        resource_id=a.id,
        request=request,
        finding_id=body.finding_id,
        decision=body.decision,
    )
    return a


@router.get("/{analysis_id}/reviews/history")
def review_history(analysis_id: str, user: User = Depends(technical_reader), db: Session = Depends(get_db)):
    """Every review decision recorded for this analysis (from the audit log), most recent first."""
    a = get_analysis(db, user, analysis_id)
    names = {f["id"]: clinical.name(f) for f in (a.result or {}).get("findings", [])}
    rows = db.execute(
        select(AuditLog, User.full_name)
        .outerjoin(User, User.id == AuditLog.user_id)
        .where(AuditLog.action == "analysis.review", AuditLog.resource_id == a.id)
        .order_by(AuditLog.id.desc())
    ).all()
    return [
        {
            "at": r.ts,
            "reviewer": name or "unknown user",
            "finding_id": r.details.get("finding_id"),
            "finding": names.get(r.details.get("finding_id"), r.details.get("finding_id")),
            "decision": r.details.get("decision"),
        }
        for r, name in rows
    ]


@router.get("/{analysis_id}/description")
def description(analysis_id: str, user: User = Depends(description_reader), db: Session = Depends(get_db)):
    """Image Analysis: a non-diagnostic description of the image (technique, characteristics, quality, anatomy,
    anatomical measurements). Disease names and diagnostic statements belong to Disease Diagnosis only."""
    a = get_analysis(db, user, analysis_id)
    if a.status != "completed":
        raise HTTPException(409, f"Analysis is {a.status}")
    return describe(a, db.get(Study, a.study_id))


def _badge(name: str) -> str:
    """Short disease name for the on-image badge."""
    lead = "features most consistent with "
    if lead in name:
        base, kind = name.split(" (", 1)
        return f"{base}: likely {kind.replace(lead, '').rstrip(')')}"
    return name


@router.get("/{analysis_id}/regions")
def regions(analysis_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    """Every localised abnormality of the supported (non-rejected) findings, named clinically, for labelled
    overlays. Only genuine segmentation / detection / tile regions; never attention maps."""
    a = get_analysis(db, user, analysis_id)
    if a.status != "completed":
        raise HTTPException(409, f"Analysis is {a.status}")
    r = a.result or {}
    locs = {loc["id"]: loc for loc in r.get("localizations", [])}
    abns = {x["id"]: x for x in r.get("abnormalities", [])}
    out = []
    for f in r.get("findings", []):
        if not clinical.positive(f) or clinical.is_secondary(f):
            continue
        if clinical.review_state(f, a.reviews or {}) == "rejected":
            continue
        ids = [i for i in f.get("abnormality_ids", []) if i in abns]
        ids = [i for i in ids if locs.get(abns[i]["localization_id"], {}).get("source") != "attribution"]
        # an indeterminate result names the area itself ("Area of possible abnormality"), not the whole-image verdict
        undecided = f["status"] == "indeterminate"
        name = _badge(clinical.name(f))
        for k, aid in enumerate(ids, start=1):
            x = abns[aid]
            base = clinical.region_label(x) if undecided else name
            out.append(
                {
                    "key": aid,
                    "finding_id": f["id"],
                    "label": base if len(ids) == 1 else f"{base} ({k})",
                    "region": clinical.region_label(x),
                    "series_id": x["series_id"],
                    "localization_id": x["localization_id"],
                    "mask_value": x.get("mask_value"),
                    "box": x.get("box"),
                    "slices": x.get("slices"),
                    "location": x.get("location", ""),
                    "status": f["status"],
                }
            )
    return out
