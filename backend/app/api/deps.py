"""Shared lookups that enforce ownership."""

from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.core.security import ensure_access
from app.db_models import Analysis, Series, Study, User


def get_study(db: Session, user: User, study_id: str) -> Study:
    study = db.get(Study, study_id)
    if study is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, study.owner_id)
    return study


def get_series(db: Session, user: User, series_id: str) -> tuple[Series, Study]:
    series = db.get(Series, series_id)
    if series is None:
        raise HTTPException(404, "Not found")
    study = db.get(Study, series.study_id)
    ensure_access(user, study.owner_id)
    return series, study


def get_analysis(db: Session, user: User, analysis_id: str) -> Analysis:
    a = db.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, a.owner_id)
    return a


def completed_analysis(db: Session, user: User, analysis_id: str) -> Analysis:
    a = get_analysis(db, user, analysis_id)
    if a.status != "completed":
        raise HTTPException(409, f"Analysis is {a.status}")
    return a
