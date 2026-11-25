"""MedVision API entrypoint."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import (
    admin,
    analyses,
    assistant,
    auth,
    batches,
    compare,
    evidence,
    knowledge,
    reports,
    studies,
    system,
    treatment,
)
from app.core.config import get_settings
from app.core.db import init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("medvision.api")
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="MedVision API",
    version="1.0.0",
    lifespan=lifespan,
    description="AI-assisted medical imaging and clinical decision support. Research use only.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_logging(request: Request, call_next):
    rid = uuid.uuid4().hex[:12]
    # CSRF defence in depth (cookies are SameSite=Strict): state-changing requests must come from an
    # allowed origin when the browser sends one.
    origin = request.headers.get("origin")
    if request.method not in SAFE_METHODS and origin and origin not in get_settings().allowed_origins:
        return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error rid=%s %s %s", rid, request.method, request.url.path)
        return JSONResponse({"detail": "Internal server error", "request_id": rid}, status_code=500)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = response.headers.get("Cache-Control", "no-store")
    log.info(
        "rid=%s %s %s %s %.0fms",
        rid,
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - t0) * 1000,
    )
    return response


for r in (
    auth,
    admin,
    studies,
    analyses,
    reports,
    assistant,
    compare,
    knowledge,
    treatment,
    evidence,
    system,
    batches,
):
    app.include_router(r.router)
