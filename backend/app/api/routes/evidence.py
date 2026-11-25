"""Unified evidence endpoint: the same normalised structure for every AI output type,
consumed by the frontend Evidence Viewer."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import study_id_of
from app.core.db import get_db
from app.core.security import ensure_access, require_view
from app.db_models import Analysis, Comparison, Conversation, Message, Report, TreatmentBrief, User

router = APIRouter(prefix="/api/evidence", tags=["evidence"])
CATEGORIES = ("image", "literature", "guideline", "unverified")


def _bundle(
    items: list[dict], verification: dict | None, sufficiency: str | None, extra: dict | None = None
) -> dict:
    grouped = {k: [e for e in items if e.get("kind") == k] for k in CATEGORIES}
    unsupported = [c for c in (verification or {}).get("claims", []) if c.get("support") == "unsupported"]
    return {
        "items": items,
        "by_category": grouped,
        "counts": {k: len(v) for k, v in grouped.items()},
        "verification": verification,
        "sufficiency": sufficiency,
        "unsupported_claims": unsupported,
        **(extra or {}),
    }


@router.get("/{kind}/{obj_id}")
def evidence(kind: str, obj_id: str, user: User = Depends(require_view()), db: Session = Depends(get_db)):
    if kind == "analysis":
        a = db.get(Analysis, obj_id)
        if a is None:
            raise HTTPException(404, "Not found")
        ensure_access(user, a.owner_id, db=db, study_id=a.study_id)
        return _bundle(a.result.get("evidence", []), None, None, {"analysis_id": a.id})
    if kind == "report":
        r = db.get(Report, obj_id)
        if r is None:
            raise HTTPException(404, "Not found")
        ensure_access(user, r.owner_id, db=db, study_id=study_id_of(db, r.analysis_id))
        return _bundle(
            r.content.get("evidence", []),
            r.content.get("verification"),
            r.content.get("sufficiency"),
            {"analysis_id": r.analysis_id},
        )
    if kind == "message":
        m = db.get(Message, obj_id)
        if m is None:
            raise HTTPException(404, "Not found")
        conv = db.get(Conversation, m.conversation_id)
        ensure_access(user, conv.owner_id)
        p = m.payload or {}
        return _bundle(
            p.get("evidence", []),
            p.get("verification"),
            p.get("evidence_sufficiency"),
            {"analysis_id": conv.analysis_id},
        )
    if kind == "comparison":
        c = db.get(Comparison, obj_id)
        if c is None:
            raise HTTPException(404, "Not found")
        ensure_access(user, c.owner_id, db=db, comparison_id=c.id)
        n = (c.result or {}).get("narrative") or {}
        return _bundle(n.get("evidence", []), n.get("verification"), n.get("evidence_sufficiency"))
    if kind == "treatment":
        t = db.get(TreatmentBrief, obj_id)
        if t is None:
            raise HTTPException(404, "Not found")
        ensure_access(user, t.owner_id, db=db, study_id=study_id_of(db, t.analysis_id))
        return _bundle(
            t.content.get("evidence", []),
            t.content.get("verification"),
            t.content.get("sufficiency"),
            {"analysis_id": t.analysis_id},
        )
    raise HTTPException(400, "kind must be analysis, report, message, comparison or treatment")
