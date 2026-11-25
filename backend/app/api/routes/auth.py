from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core import ratelimit
from app.core.audit import audit
from app.core.config import get_settings
from app.core.db import get_db
from app.core.security import COOKIE_NAME, create_token, current_user, hash_password, verify_password
from app.db_models import User
from app.schemas.api import LoginIn, PasswordIn, ProfileIn, RegisterIn, UserOut

router = APIRouter(prefix="/api/auth", tags=["auth"])

# Sign-in failures carry a code for the Sign In form and a message. With `specific_sign_in_errors` (default) the
# form names the failure; otherwise every failure is the one generic message, which reveals nothing about accounts.
SIGN_IN_FAILED = "Incorrect email or password"
NOT_REGISTERED = "User Not Registered"
INVALID_PASSWORD = "Invalid Password"
DISABLED = "This account has been deactivated. Contact your administrator to restore access."
PENDING = "Your account is awaiting administrator approval."


def _fail(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


_dummy: list[str] = []


def _dummy_hash() -> str:
    """A real Argon2 hash to verify against when the address has no account, so an unknown address takes as long
    to reject as a wrong password (no timing difference to enumerate accounts with)."""
    if not _dummy:
        _dummy.append(hash_password("medvision-no-such-account"))
    return _dummy[0]


def _client(request: Request) -> str:
    return request.client.host if request.client else ""


def _set_cookie(response: Response, token: str, persistent: bool = True) -> None:
    """``persistent=False`` ("Remember me" off): a browser-session cookie; the token still expires on schedule."""
    s = get_settings()
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="strict",
        secure=s.cookie_secure,
        max_age=s.access_token_minutes * 60 if persistent else None,
        path="/",
    )


@router.post("/register", response_model=UserOut, status_code=201)
def register(body: RegisterIn, request: Request, db: Session = Depends(get_db)):
    """Public registration. The very first account becomes the administrator; every later account gets the
    restricted Standard User role and, by default, stays inactive until an administrator approves it. Registration
    never grants review or administrative permissions and never signs the new account in: every user signs in
    explicitly on the Sign In page."""
    s = get_settings()
    limit = ratelimit.limits()["register_client"]
    if wait := ratelimit.blocked(limit, _client(request)):
        audit(db, "user.register_rate_limited", request=request, retry_after=wait)
        raise ratelimit.too_many(wait, "registration attempts")
    ratelimit.hit(limit, _client(request))
    first = db.scalar(select(func.count()).select_from(User)) == 0
    if not first and not s.allow_registration:
        raise HTTPException(403, "Self-registration is disabled; ask an administrator for an account.")
    email = body.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "An account with this email already exists")
    pending = not first and s.registration_requires_approval
    user = User(
        email=email,
        full_name=body.full_name,
        password_hash=hash_password(body.password),
        role="admin" if first else "standard",
        is_active=not pending,
        pending_approval=pending,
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
        pending_approval=pending,
    )
    return user


@router.post("/login", response_model=UserOut)
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    """Sign in. Malformed addresses never reach this function (422, "Invalid Email"). Failures, in order:
    rate limited (429) - no account (401 user_not_registered) - wrong password (401 invalid_password) - awaiting
    approval (403) - deactivated (403 account_disabled). Approval and deactivation are only reported after the correct
    password, and an unknown address is checked against a dummy hash so every answer takes the same time."""
    email, client = body.email.lower(), _client(request)
    specific = get_settings().specific_sign_in_errors
    limits = ratelimit.limits()
    account, per_email, per_client = limits["login_account"], limits["login_email"], limits["login_client"]
    unknown_client, unknown_all = limits["login_unknown_client"], limits["login_unknown_all"]
    if wait := max(
        ratelimit.blocked(account, email, client),
        ratelimit.blocked(per_email, email),
        ratelimit.blocked(per_client, client),
    ):
        audit(db, "user.login_rate_limited", request=request, email=email, retry_after=wait)
        raise ratelimit.too_many(wait)
    user = db.scalar(select(User).where(User.email == email))
    password_ok = verify_password(body.password, user.password_hash if user else _dummy_hash())

    def failed(reason: str, code: str, message: str, status: int = 401) -> HTTPException:
        attempts = ratelimit.hit(account, email, client)
        ratelimit.hit(per_email, email)
        ratelimit.hit(per_client, client)
        if reason == "unknown_account":
            ratelimit.hit(unknown_client, client)
            ratelimit.hit(unknown_all)
        audit(
            db, "user.login_failed", request=request, email=email, reason=reason, attempts_in_window=attempts
        )
        return _fail(status, code, message) if specific else _fail(401, "sign_in_failed", SIGN_IN_FAILED)

    if user is None:
        # probing many addresses is limited separately; it never blocks accounts that exist
        if wait := max(ratelimit.blocked(unknown_client, client), ratelimit.blocked(unknown_all)):
            audit(db, "user.login_rate_limited", request=request, email=email, retry_after=wait, unknown=True)
            raise ratelimit.too_many(wait)
        raise failed("unknown_account", "user_not_registered", NOT_REGISTERED)
    if not password_ok:
        raise failed("wrong_password", "invalid_password", INVALID_PASSWORD)
    if user.pending_approval:
        audit(db, "user.login_pending", user_id=user.id, request=request)
        raise _fail(403, "pending_approval", PENDING)
    if not user.is_active:
        raise failed("inactive", "account_disabled", DISABLED, 403)
    ratelimit.reset(account, email, client)
    user.last_login_at = datetime.now(UTC)
    db.commit()
    audit(db, "user.login", user_id=user.id, request=request)
    _set_cookie(response, create_token(user), persistent=body.remember)
    return user


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    try:  # record who signed out when the session is still valid
        audit(db, "user.logout", user_id=current_user(request, db).id, request=request)
    except HTTPException:
        pass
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
    body: PasswordIn,
    request: Request,
    response: Response,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    # the account is already authenticated here, so a specific message reveals nothing new
    limit = ratelimit.limits()["password_user"]
    if wait := ratelimit.blocked(limit, user.id):
        audit(db, "user.password_change_rate_limited", user_id=user.id, request=request, retry_after=wait)
        raise ratelimit.too_many(wait, "incorrect current passwords")
    if not verify_password(body.current_password, user.password_hash):
        ratelimit.hit(limit, user.id)
        audit(db, "user.password_change_failed", user_id=user.id, request=request, reason="wrong_password")
        raise HTTPException(400, "Invalid Password")
    ratelimit.reset(limit, user.id)
    if body.new_password == body.current_password:
        raise HTTPException(400, "Choose a password different from the current one")
    was_temporary = user.must_change_password
    user.password_hash = hash_password(body.new_password)
    user.must_change_password = False
    user.token_version = (user.token_version or 0) + 1  # every other session ends
    db.commit()
    _set_cookie(response, create_token(user))  # this session continues with the new token version
    audit(db, "user.password_changed", user_id=user.id, request=request, temporary_replaced=was_temporary)


@router.get("/activity")
def my_activity(
    kind: str = "activity",
    limit: int = 500,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    """The signed-in user's own activity (kind=activity) or own security events (kind=audit, including failed
    sign-ins on their e-mail)."""
    from app.api.routes.admin import _rows
    from app.core.audit import is_audit, kind_condition
    from app.db_models import AuditLog

    if kind not in ("audit", "activity"):
        raise HTTPException(422, "kind must be audit or activity")
    q = select(AuditLog).where(AuditLog.user_id == user.id, kind_condition(kind))
    rows = list(db.scalars(q.order_by(AuditLog.id.desc()).limit(min(limit, 2000))))
    if kind == "audit":
        failed = select(AuditLog).where(
            AuditLog.action.in_(("user.login_failed", "user.login_rate_limited")), AuditLog.user_id.is_(None)
        )
        rows += [
            r
            for r in db.scalars(failed.order_by(AuditLog.id.desc()).limit(1000))
            if r.details.get("email") == user.email
        ]
    rows = [r for r in rows if is_audit(r.action) == (kind == "audit")]
    rows.sort(key=lambda r: r.id, reverse=True)
    return _rows(rows[: min(limit, 2000)])
