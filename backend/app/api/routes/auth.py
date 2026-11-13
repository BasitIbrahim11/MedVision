from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.config import get_settings
from app.core.db import get_db
from app.core.security import COOKIE_NAME, create_token, current_user, hash_password, verify_password
from app.db_models import User
from app.schemas.api import LoginIn, PasswordIn, ProfileIn, RegisterIn, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _set_cookie(response: Response, token: str) -> None:
    s = get_settings()
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="strict",
        secure=s.cookie_secure,
        max_age=s.access_token_minutes * 60,
        path="/",
    )


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: RegisterIn, request: Request, response: Response, db: Session = Depends(get_db)):
    first = db.scalar(select(func.count()).select_from(User)) == 0
    if not first and not get_settings().allow_registration:
        raise HTTPException(403, "Self-registration is disabled; ask an administrator.")
    email = body.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    user = User(
        email=email,
        full_name=body.full_name,
        password_hash=hash_password(body.password),
        role="admin" if first else "clinician",
    )
    db.add(user)
    db.commit()
    audit(
        db,
        "user.register",
        user_id=user.id,
        resource_type="user",
        resource_id=user.id,
        request=request,
        role=user.role,
    )
    _set_cookie(response, create_token(user))
    return user


@router.post("/login", response_model=UserOut)
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None or not verify_password(body.password, user.password_hash) or not user.is_active:
        audit(db, "user.login_failed", request=request, email=body.email.lower())
        raise HTTPException(401, "Invalid email or password")
    user.last_login_at = datetime.now(UTC)
    db.commit()
    audit(db, "user.login", user_id=user.id, request=request)
    _set_cookie(response, create_token(user))
    return user


@router.post("/logout", status_code=204)
def logout(response: Response):
    response.delete_cookie(COOKIE_NAME, path="/")


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user


@router.patch("/me", response_model=UserOut)
def update_me(body: ProfileIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    if body.full_name is not None:
        user.full_name = body.full_name
    if body.preferences is not None:
        user.preferences = {**(user.preferences or {}), **body.preferences}
    db.commit()
    return user


@router.post("/password", status_code=204)
def change_password(
    body: PasswordIn, request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
):
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(400, "Current password is incorrect")
    user.password_hash = hash_password(body.new_password)
    db.commit()
    audit(db, "user.password_changed", user_id=user.id, request=request)
