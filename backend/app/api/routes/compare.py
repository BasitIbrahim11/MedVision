from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import completed_analysis
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import ensure_access, owned_by_scope, require_perm
from app.db_models import Comparison, User
from app.imaging import render
from app.schemas.api import CompareIn, ComparisonOut
from app.services import export, jobs, storage

router = APIRouter(prefix="/api/comparisons", tags=["compare"])
can_view = require_perm("comparisons.view")
can_create = require_perm("comparisons.create")
can_delete = require_perm("comparisons.delete")


def _get(db: Session, user: User, cid: str, *, write: bool = False) -> Comparison:
    c = db.get(Comparison, cid)
    if c is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, c.owner_id, write=write, db=db, comparison_id=c.id)
    return c


@router.post("", response_model=ComparisonOut, status_code=202)
def create(
    body: CompareIn, request: Request, user: User = Depends(can_create), db: Session = Depends(get_db)
):
    if len(set(body.analysis_ids)) != len(body.analysis_ids):
        raise HTTPException(422, "Duplicate analyses")
    for aid in body.analysis_ids:
        completed_analysis(db, user, aid)
    # the same comparison already queued or running (double click, second tab): join it instead of queueing a
    # duplicate job that would repeat the registration and the narrative
    in_flight = db.scalars(
        select(Comparison).where(
            Comparison.owner_id == user.id,
            Comparison.status.in_(("queued", "running")),
            Comparison.detail == body.detail,
        )
    ).all()
    for c in in_flight:
        if list(c.analysis_ids) == body.analysis_ids:
            return c
    c = Comparison(owner_id=user.id, analysis_ids=body.analysis_ids, detail=body.detail)
    db.add(c)
    db.commit()
    audit(
        db,
        "comparison.create",
        user_id=user.id,
        resource_type="comparison",
        resource_id=c.id,
        request=request,
        analyses=body.analysis_ids,
        detail=body.detail,
    )
    jobs.enqueue("llm", "app.pipeline.compare.run_comparison", c.id)
    db.refresh(c)
    return c


@router.get("", response_model=list[ComparisonOut])
def list_comparisons(limit: int = 500, user: User = Depends(can_view), db: Session = Depends(get_db)):
    q = owned_by_scope(
        select(Comparison).order_by(Comparison.created_at.desc()),
        Comparison,
        user,
        comparison_col=Comparison.id,
    )
    return db.scalars(q.limit(min(limit, 1000))).all()


@router.get("/{cid}", response_model=ComparisonOut)
def read(cid: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    return _get(db, user, cid)


@router.get("/{cid}/export")
def export_comparison(
    cid: str,
    request: Request,
    format: str = "pdf",
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """Download a completed comparison (PDF or DOCX) from the stored result, without re-running it."""
    c = _get(db, user, cid)
    if c.status != "completed":
        raise HTTPException(409, f"Comparison is {c.status}")
    data, mime = export.render(export.comparison_document(c), format)
    audit(
        db,
        "comparison.export",
        user_id=user.id,
        resource_type="comparison",
        resource_id=c.id,
        request=request,
        format=format,
    )
    return export.attachment(data, mime, f"medvision-comparison-{c.id[:8]}.{format}")


def _pair(c: Comparison, idx: int) -> dict:
    pairs = (c.result or {}).get("pairs", [])
    if idx >= len(pairs):
        raise HTTPException(404, "Pair not found")
    return pairs[idx]


@router.get("/{cid}/difference/{idx}")
def difference(cid: str, idx: int, user: User = Depends(can_view), db: Session = Depends(get_db)):
    """Registered intensity-difference map (2D) - a technical alignment aid, not a diagnostic map."""
    pair = _pair(_get(db, user, cid), idx)
    if not pair.get("difference_key"):
        raise HTTPException(404, "No difference map for this pair")
    heat = storage.load_arrays(pair["difference_key"])["heat"]
    return Response(
        render.heatmap_overlay(heat.astype("float32") / 255, render.display_shape_2d(heat.shape), floor=0.3),
        media_type="image/png",
    )


@router.get("/{cid}/aligned/{idx}")
def aligned(
    cid: str,
    idx: int,
    wc: float | None = None,
    ww: float | None = None,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    """The prior image resampled into the current image's frame after registration."""
    pair = _pair(_get(db, user, cid), idx)
    if not pair.get("aligned_prior_key"):
        raise HTTPException(404, "No aligned image for this pair")
    img = storage.load_arrays(pair["aligned_prior_key"])["image"]
    if wc is None or ww is None:
        wc, ww = render.default_window(img, "CXR")
    return Response(render.render_view(render.view_2d(img), wc, ww), media_type="image/png")


@router.delete("/{cid}", status_code=204)
def delete(cid: str, request: Request, user: User = Depends(can_delete), db: Session = Depends(get_db)):
    c = _get(db, user, cid, write=True)
    storage.store().delete_prefix(f"{c.owner_id}/comparisons/{c.id}")
    db.delete(c)
    db.commit()
    audit(
        db, "comparison.delete", user_id=user.id, resource_type="comparison", resource_id=cid, request=request
    )
