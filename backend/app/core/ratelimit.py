"""Attempt limiting for the authentication endpoints (sign-in, registration, password change).

Fixed-window counters keyed by what is being limited (e.g. failed sign-ins for one e-mail address from one client
address). Counters live in Redis so every API worker process sees the same numbers; when Redis is unreachable the
process falls back to an in-memory counter (per process, so the limit is then approximate but never disabled).
Tests always use the in-memory store.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass

from fastapi import HTTPException

from app.core.config import get_settings

log = logging.getLogger(__name__)

_lock = threading.Lock()
_memory: dict[str, tuple[int, float]] = {}  # key -> (count, window end, epoch seconds)


@dataclass(frozen=True)
class Limit:
    name: str
    max_attempts: int
    window_s: int


def _key(limit: Limit, *parts: str) -> str:
    # identifiers (e-mail addresses, client addresses) are hashed: Redis never holds them in clear text
    digest = hashlib.sha256("\x1f".join(p.lower() for p in parts).encode()).hexdigest()[:32]
    return f"mv:rl:{limit.name}:{digest}"


def _redis():
    if get_settings().is_test:
        return None
    from app.services import jobs

    return jobs.redis_conn()


def _memory_get(key: str) -> tuple[int, float]:
    now = time.time()
    count, end = _memory.get(key, (0, 0.0))
    return (0, 0.0) if end <= now else (count, end)


def count(limit: Limit, *parts: str) -> tuple[int, int]:
    """(attempts counted in the current window, seconds until the window ends)."""
    key = _key(limit, *parts)
    r = _redis()
    if r is not None:
        try:
            n, ttl = r.get(key), r.ttl(key)
            return int(n or 0), max(int(ttl), 0) if ttl and ttl > 0 else 0
        except Exception as exc:  # Redis down: fall back to this process's own counter
            log.warning("rate limiter: Redis unavailable (%s); using in-memory counters", exc)
    with _lock:
        n, end = _memory_get(key)
        return n, max(int(end - time.time()), 0)


def hit(limit: Limit, *parts: str) -> int:
    """Count one attempt; returns the number of attempts in the current window."""
    key = _key(limit, *parts)
    r = _redis()
    if r is not None:
        try:
            pipe = r.pipeline()
            pipe.incr(key)
            pipe.expire(key, limit.window_s, nx=True)
            n, _ = pipe.execute()
            return int(n)
        except Exception as exc:
            log.warning("rate limiter: Redis unavailable (%s); using in-memory counters", exc)
    with _lock:
        n, end = _memory_get(key)
        if not end:
            end = time.time() + limit.window_s
        _memory[key] = (n + 1, end)
        return n + 1


def reset(limit: Limit, *parts: str) -> None:
    key = _key(limit, *parts)
    r = _redis()
    if r is not None:
        try:
            r.delete(key)
        except Exception as exc:
            log.warning("rate limiter: Redis unavailable (%s); using in-memory counters", exc)
    with _lock:
        _memory.pop(key, None)


def blocked(limit: Limit, *parts: str) -> int:
    """Seconds the caller must wait when the limit is already reached, else 0."""
    n, left = count(limit, *parts)
    return max(left, 1) if n >= limit.max_attempts else 0


def too_many(retry_after: int, what: str = "sign-in attempts") -> HTTPException:
    minutes = max(1, -(-retry_after // 60))
    return HTTPException(
        429,
        {
            "code": "rate_limited",
            "message": f"Too many {what}. Please wait {minutes} minute{'s' if minutes != 1 else ''} and try again.",
        },
        headers={"Retry-After": str(retry_after)},
    )


def clear_memory() -> None:
    with _lock:
        _memory.clear()


def limits() -> dict[str, Limit]:
    s = get_settings()
    return {
        # failed sign-ins for one e-mail address from one client: the everyday limit, which a third party elsewhere
        # cannot use to lock the owner out
        "login_account": Limit("login_account", s.login_max_failures, s.login_window_s),
        # failed sign-ins for one e-mail address from anywhere: client addresses arrive through the web server's
        # X-Forwarded-For, which a client can set itself, so guessing with rotating addresses still stops here
        "login_email": Limit("login_email", s.login_account_max_failures, s.login_window_s),
        # failed sign-ins from one client across all e-mail addresses: stops spraying many accounts
        "login_client": Limit("login_client", s.login_client_max_failures, s.login_window_s),
        # sign-ins with addresses that have no account: with specific messages each one reveals that an address is
        # not registered, so probing many addresses (account enumeration) is limited per client and overall
        "login_unknown_client": Limit("login_unknown_client", s.login_unknown_client_max, s.login_window_s),
        "login_unknown_all": Limit("login_unknown_all", s.login_unknown_global_max, s.login_window_s),
        "register_client": Limit("register_client", s.register_client_max, 3600),
        "password_user": Limit("password_user", s.login_max_failures, s.login_window_s),
    }
