from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from collections import Counter
from datetime import UTC, datetime, timedelta

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.agent import clinical
from app.ai.registry import MODALITY_SUPPORT, MODEL_CARDS, MODEL_WEIGHTS, evaluation
from app.core.audit import audit
from app.core.config import get_settings
from app.core.db import get_db
from app.core.security import SYSTEM_VIEWS, current_user, has, owned_by_scope, require_any_perm, require_perm
from app.db_models import Analysis, Comparison, KnowledgeSource, Report, Series, Study, TreatmentBrief, User
from app.services import jobs, study_analysis, telemetry

router = APIRouter(prefix="/api", tags=["system"])
can_view = current_user  # general information for every signed-in user
utilization_view = require_perm("system.utilization")
system_view = require_any_perm(*SYSTEM_VIEWS)
APP_VERSION = "1.1.0"


@router.get("/health")
def health(db: Session = Depends(get_db)):
    s = get_settings()
    checks = {}
    try:
        db.execute(text("select 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {exc}"
    try:
        jobs.redis_conn().ping()
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {exc}"
    try:
        r = httpx.get(f"{s.qdrant_url}/readyz", timeout=3)
        checks["qdrant"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
    except Exception as exc:
        checks["qdrant"] = f"error: {exc.__class__.__name__}"
    try:
        r = httpx.get(f"{s.ollama_url}/api/tags", timeout=3)
        names = [m["name"] for m in r.json().get("models", [])]
        checks["llm"] = "ok" if s.llm_model in names else f"model {s.llm_model} not pulled"
    except Exception as exc:
        checks["llm"] = f"error: {exc.__class__.__name__}"
    lock = s.model_dir / "weights.lock.json"
    checks["model_weights"] = f"{len(json.loads(lock.read_text()))} files" if lock.exists() else "missing"
    return {
        "status": "ok" if all(v == "ok" or v.endswith("files") for v in checks.values()) else "degraded",
        "checks": checks,
    }


@router.get("/system/gpu")
def gpu(_: User = Depends(utilization_view)):
    return {
        "gpu": telemetry.gpu_snapshot(),
        "queues": jobs.queue_depths(),
        "vision_gpu_budget_mb": get_settings().vision_gpu_budget_mb,
        "llm_model": get_settings().llm_model,
    }


@router.get("/capabilities")
def capabilities(_: User = Depends(can_view)):
    """Capability matrix per modality and workflow (pipeline.routing): what is analysed and how well it is backed."""
    from app.pipeline import routing

    return {"features": list(routing.FEATURES), "rows": routing.capabilities()}


@router.get("/models")
def models(_: User = Depends(can_view)):
    return {
        "models": [{**c, "independent_evaluation": evaluation(c["id"])} for c in MODEL_CARDS],
        "modalities": [{"code": k, **v, "supported": bool(v["models"])} for k, v in MODALITY_SUPPORT.items()],
    }


TREND_DAYS, TREND_BUCKETS, TREND_SERIES = 30, 4, 3
UNCLASSIFIED = "OTHER"  # shown as "Unclassified" until the study's modality is corrected


def counts_as_finding(f: dict) -> bool:
    """Most Frequent Findings: reported abnormalities only - not indeterminate results, breast-density descriptors or
    normal cell types identified on a blood film."""
    if f.get("status") == "indeterminate" or f.get("category") == "density":
        return False
    return not (f.get("category") == "cell" and f.get("status") == "present")


def modality_counts(rows) -> dict[str, int]:
    """Every distinct stored modality with its own count. Codes are normalised (case, whitespace) so one modality is
    never split in two; codes MedVision does not know are counted as Unclassified, never folded into another one."""
    out: Counter = Counter()
    for code, n in rows:
        c = (code or "").strip().upper()
        out[c if c in MODALITY_SUPPORT and c != UNCLASSIFIED else UNCLASSIFIED] += n
    return dict(out.most_common())


def finding_trends(dated: list[tuple[datetime, set[str]]], now: datetime | None = None) -> dict:
    """Disease trends: of the studies uploaded in the last 30 days, how many show each of the most frequent detected
    disease findings, per quarter of the period (~weekly). Counted from each study's current analysis, by upload
    date; ``studies_per_bucket`` counts every analysed study (with or without a finding)."""
    now = now or datetime.now(UTC)
    start = now - timedelta(days=TREND_DAYS)
    step = timedelta(days=TREND_DAYS / TREND_BUCKETS)
    buckets = [
        {"label": f"W{i + 1}", "start": start + step * i, "end": start + step * (i + 1)}
        for i in range(TREND_BUCKETS)
    ]
    recent = []
    for ts, names in dated:
        ts = ts if ts.tzinfo else ts.replace(tzinfo=UTC)
        if start <= ts <= now:
            recent.append((min(int((ts - start) / step), TREND_BUCKETS - 1), names))
    totals = Counter(n for _, names in recent for n in names)
    top = sorted(totals, key=lambda n: (-totals[n], n))[:TREND_SERIES]
    series = []
    for name in top:
        counts = [0] * TREND_BUCKETS
        for i, names in recent:
            counts[i] += name in names
        series.append({"name": name, "counts": counts, "total": totals[name]})
    per_bucket = [0] * TREND_BUCKETS
    for i, _ in recent:
        per_bucket[i] += 1
    return {
        "days": TREND_DAYS,
        "buckets": [
            {"label": b["label"], "start": b["start"].isoformat(), "end": b["end"].isoformat()}
            for b in buckets
        ],
        "series": series,
        "studies_per_bucket": per_bucket,
    }


def scope_cols(model) -> dict:
    """Record-scope columns of each counted model (a shared study shares its analyses, reports and summaries)."""
    if model is Study:
        return {"study_col": Study.id}
    if model is Analysis:
        return {"study_col": Analysis.study_id}
    if model is Comparison:
        return {"comparison_col": Comparison.id}
    # reports / treatment summaries: the study of their analysis
    return {"study_col": select(Analysis.study_id).where(Analysis.id == model.analysis_id).scalar_subquery()}


@router.get("/dashboard")
def dashboard(user: User = Depends(require_perm("dashboard.view")), db: Session = Depends(get_db)):
    """Counts from the user's own data (all data for roles with data.view_all); no synthetic statistics."""

    def count(model, *where):
        q = owned_by_scope(select(func.count()).select_from(model), model, user, **scope_cols(model))
        for w in where:
            q = q.where(w)
        return db.scalar(q)

    by_modality = db.execute(
        owned_by_scope(select(Study.modality, func.count()), Study, user, study_col=Study.id).group_by(
            Study.modality
        )
    ).all()
    # findings overview: each study's current analysis -> its clinical findings (or its overall assessment)
    rows = db.execute(
        owned_by_scope(
            select(Analysis, Study).join(Study, Study.id == Analysis.study_id),
            Analysis,
            user,
            study_col=Study.id,
        )
        .where(Analysis.status == "completed")
        .order_by(Analysis.created_at.desc())
    ).all()
    seen, findings, assessments, urgent, dated = set(), Counter(), Counter(), 0, []
    for a, s in rows:
        if s.id in seen or not study_analysis.is_current(a, s):
            continue
        seen.add(s.id)
        found = clinical.clinical_findings(a)
        cat = ((a.result or {}).get("assessment") or {}).get("category") or "not_assessed"
        assessments[cat] += 1
        findings.update({f["name"].split(" (")[0] for f in found if counts_as_finding(f)})
        # disease trends: the same findings as the overview (no inconclusive results, density grades or normal cells)
        diseases = {f["name"].split(" (")[0] for f in found if counts_as_finding(f)}
        dated.append((s.created_at, diseases))
        urgent += any(is_urgent(f) for f in a.result.get("findings", []))
    total = count(Study)
    out = {
        "studies": total,
        "studies_by_modality": modality_counts(by_modality),
        "knowledge_sources": db.scalar(select(func.count()).select_from(KnowledgeSource)),
    }
    # Total Studies: every study counted once (sums to the total)
    if has(user, "diagnosis.view"):
        parts = [(k, assessments.get(k, 0)) for k in ("abnormal", "indeterminate", "normal", "not_assessed")]
        out["total_studies_breakdown"] = {
            "basis": "assessment",
            "parts": [*parts, ("not_analysed", total - len(seen))],
        }
    else:
        out["total_studies_breakdown"] = {
            "basis": "status",
            "parts": [("analysed", len(seen)), ("not_analysed", total - len(seen))],
        }
    out["total_studies_breakdown"]["parts"] = [
        {"key": k, "count": n} for k, n in out["total_studies_breakdown"]["parts"]
    ]
    # each section's figures only for users who may view that section (null otherwise)
    sections = {
        "analysis.view": {
            "analyses": count(Analysis),
            "analyses_completed": count(Analysis, Analysis.status == "completed"),
            "analyses_failed": count(Analysis, Analysis.status == "failed"),
            "studies_analysed": len(seen),
        },
        "diagnosis.view": {
            "urgent_studies": urgent,
            # occurrences: one per (study, finding); a study with two findings contributes two
            "findings_overview": [{"name": k, "studies": v} for k, v in findings.most_common()],
            "findings_occurrences": sum(findings.values()),
            "assessment_overview": dict(assessments),
            "trends": finding_trends(dated),
        },
        "reports.view": {"reports": count(Report)},
        "comparisons.view": {"comparisons": count(Comparison)},
        "treatment.view": {"treatment_briefs": count(TreatmentBrief)},
    }
    for perm, values in sections.items():
        out |= values if has(user, perm) else dict.fromkeys(values)
    return out


def is_urgent(f: dict, levels: tuple[str, ...] = ("urgent",)) -> bool:
    """A reported (positive, primary) finding flagged at one of the urgency levels."""
    return f.get("urgency") in levels and clinical.positive(f) and not clinical.is_secondary(f)


@router.get("/dashboard/urgent")
def urgent_studies(user: User = Depends(require_perm("diagnosis.view")), db: Session = Depends(get_db)):
    """Studies whose current analysis reports a finding flagged for urgent review or follow-up (one row per
    finding), with its clinical name and review state. Only records in the user's scope."""
    rows = db.execute(
        owned_by_scope(
            select(Analysis, Study).join(Study, Study.id == Analysis.study_id),
            Analysis,
            user,
            study_col=Study.id,
        )
        .where(Analysis.status == "completed")
        .order_by(Analysis.created_at.desc())
    ).all()
    seen, out = set(), []
    for a, s in rows:
        if s.id in seen or not study_analysis.is_current(a, s):
            continue
        seen.add(s.id)
        for f in (a.result or {}).get("findings", []):
            if not is_urgent(f, ("urgent", "follow_up")):
                continue
            out.append(
                {
                    "study_id": s.id,
                    "study_title": s.title,
                    "modality": s.modality,
                    "analysis_id": a.id,
                    "finding": clinical.name(f),
                    "urgency": f["urgency"],
                    "urgency_basis": f.get("urgency_basis", ""),
                    "review_state": clinical.review_state(f, a.reviews or {}),
                    "study_date": s.created_at,
                    "analysed_at": a.completed_at,
                }
            )
    return out


@router.get("/system/privacy")
def privacy(_: User = Depends(can_view)):
    """Active privacy / retention configuration (read-only; set via environment)."""
    s = get_settings()
    return {
        "encryption_at_rest": "AES-256-GCM (chunked) for all stored image data and model artefacts",
        "dicom_deidentification": "Header whitelist (technical attributes only); burned-in pixel text is not removed",
        "keep_study_dates": s.keep_study_dates,
        "retention_days": s.retention_days,
        "allow_registration": s.allow_registration,
        "max_upload_mb": s.max_upload_mb,
        "secure_deletion": "Files overwritten with random bytes before unlinking",
        "audit_logging": "Upload, view, analysis, review, export and deletion events",
        "external_services": "Only the text of questions/keywords is sent to NCBI PubMed and openFDA; images never leave "
        "the server",
    }


# --------------------------------------------------------------------------- System & AI Infrastructure


def _timed(fn) -> tuple[str, float | None, object]:
    t0 = time.perf_counter()
    try:
        value = fn()
        return "ok", round((time.perf_counter() - t0) * 1000, 1), value
    except Exception as exc:  # noqa: BLE001 - reported as the service's state
        return f"error: {exc.__class__.__name__}", None, None


def _service(
    name: str, status: str, latency_ms: float | None = None, detail: str = "", uptime_s=None
) -> dict:
    return {"name": name, "status": status, "latency_ms": latency_ms, "detail": detail, "uptime_s": uptime_s}


def _http(url: str):
    # follow redirects: the frontend answers "/" with a redirect to the sign-in page, which is healthy
    r = httpx.get(url, timeout=3, follow_redirects=True)
    r.raise_for_status()
    return r


@router.get("/system/infrastructure")
def infrastructure(user: User = Depends(system_view), db: Session = Depends(get_db)):
    """Measured state of the hardware, AI inference and services (administrative information)."""
    s = get_settings()
    now = time.time()
    beats = telemetry.heartbeats()
    services = [
        _service(
            "Backend API",
            "ok",
            0.0,
            f"FastAPI {APP_VERSION}, pid {os.getpid()}",
            round(now - telemetry.PROCESS_STARTED),
        )
    ]

    pg = db.bind.dialect.name == "postgresql"

    def db_uptime() -> float | None:
        if pg:
            return float(
                db.execute(text("select extract(epoch from now() - pg_postmaster_start_time())")).scalar()
            )
        db.execute(text("select 1"))
        return None

    st, ms, up = _timed(db_uptime)
    services.append(
        _service("Database (PostgreSQL)" if pg else "Database", st, ms, "", round(up) if up else None)
    )
    st, ms, info = _timed(lambda: jobs.redis_conn().info("server"))
    services.append(
        _service(
            "Queue / cache (Redis)",
            st,
            ms,
            f"Redis {info.get('redis_version', '')}" if info else "",
            info.get("uptime_in_seconds") if info else None,
        )
    )
    st, ms, _r = _timed(lambda: _http(f"{s.qdrant_url}/readyz"))
    services.append(_service("Vector store (Qdrant)", st, ms))
    st, ms, tags = _timed(lambda: _http(f"{s.ollama_url}/api/tags").json())
    pulled = [m["name"] for m in (tags or {}).get("models", [])]
    if st == "ok" and s.llm_model not in pulled:
        st = f"model {s.llm_model} not pulled"
    services.append(_service("Language model (Ollama)", st, ms, s.llm_model))
    st, ms, _r = _timed(lambda: _http(s.frontend_url))
    services.append(_service("Frontend (Next.js)", st, ms, s.frontend_url))
    for q, label in (("vision", "Imaging inference worker"), ("llm", "Language/RAG worker")):
        hb = beats.get(q)
        if hb:
            age = now - hb["ts"]
            services.append(
                _service(
                    label,
                    "ok" if age < telemetry.HEARTBEAT_TTL_S else "stale",
                    None,
                    f"pid {hb['pid']} on {hb['host']}, heartbeat {age:.0f} s ago",
                    round(now - hb["started_at"]),
                )
            )
        else:
            services.append(_service(label, "down", None, "no heartbeat in the last 30 s"))

    # background processing: queue depth, running and failed jobs
    from rq import Queue
    from rq.registry import FailedJobRegistry, StartedJobRegistry

    queues = {}
    for q in ("vision", "llm"):
        try:
            conn = jobs.redis_conn()
            queues[q] = {
                "queued": Queue(q, connection=conn).count,
                "running": StartedJobRegistry(q, connection=conn).count,
                "failed_24h": FailedJobRegistry(q, connection=conn).count,
            }
        except Exception:  # noqa: BLE001
            queues[q] = None
    bg_ok = all(v is not None for v in queues.values())
    services.append(
        _service(
            "Background processing (RQ)",
            "ok" if bg_ok else "error",
            None,
            ", ".join(f"{q}: {v['queued']} queued, {v['running']} running" for q, v in queues.items() if v),
        )
    )

    # AI inference
    root = s.model_dir
    models = []
    for card in MODEL_CARDS:
        files = MODEL_WEIGHTS.get(card["id"])
        if card["id"] == "qwen3-vl-8b":
            available = s.llm_model in pulled
        else:
            available = bool(files) and all((root / f).exists() for f in files)
        models.append(
            {"id": card["id"], "name": card["name"], "modalities": card["modalities"], "available": available}
        )
    loaded_llm = []
    try:
        for m in _http(f"{s.ollama_url}/api/ps").json().get("models", []):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            loaded_llm.append(
                {
                    "name": m["name"],
                    "size_mb": round(size / 2**20),
                    "vram_mb": round(vram / 2**20),
                    "execution": "GPU"
                    if size and vram >= size * 0.99
                    else ("CPU" if not vram else f"GPU {vram / size:.0%} / CPU"),
                    "expires_at": m.get("expires_at"),
                }
            )
    except Exception:  # noqa: BLE001
        loaded_llm = None
    running = db.execute(
        select(Analysis.progress, Analysis.created_at, Study.modality)
        .join(Study, Study.id == Analysis.study_id)
        .where(Analysis.status.in_(("queued", "running")))
    ).all()
    recent = db.scalars(
        select(Analysis)
        .where(Analysis.status == "completed", Analysis.runtime_ms > 0)
        .order_by(Analysis.completed_at.desc())
        .limit(50)
    ).all()
    runtimes = sorted(a.runtime_ms for a in recent)
    devices = Counter(m.get("device", "?") for a in recent[:20] for m in (a.result or {}).get("models", []))
    vision_hb = beats.get("vision") or {}
    inference = {
        "services": [
            {
                "name": "Imaging models (vision worker)",
                "active": bool(vision_hb),
                "device": (vision_hb.get("device") or {}).get("device") if vision_hb else None,
            },
            {
                "name": "Language model (Ollama)",
                "active": loaded_llm is not None and bool(loaded_llm),
                "device": s.llm_model,
            },
        ],
        "models": models,
        "llm_loaded": loaded_llm,
        "vision_gpu_budget_mb": s.vision_gpu_budget_mb,
        "activity": {
            "analyses_in_progress": [
                {"modality": m, "progress": p or "queued", "since": c} for p, c, m in running
            ],
            "queues": queues,
        },
        "latency": {
            "image_analysis": {
                "n": len(runtimes),
                "median_ms": runtimes[len(runtimes) // 2],
                "p90_ms": runtimes[min(len(runtimes) - 1, int(len(runtimes) * 0.9))],
            }
            if runtimes
            else None,
            "language_model": telemetry.latency("llm"),
        },
        "execution_devices": dict(devices),  # device of each model run in the last 20 analyses
    }

    # system information
    disk = shutil.disk_usage(s.data_dir) if s.data_dir.exists() else None
    stored = db.scalar(select(func.coalesce(func.sum(Series.size_bytes), 0)))
    in_docker = os.path.exists("/.dockerenv")
    system = {
        "application_version": APP_VERSION,
        "pipeline_version": study_analysis.pipeline_version(),
        "environment": s.env,
        "deployment": "Docker Compose (containers)" if in_docker else "Native processes",
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "storage": {
            "path": str(s.data_dir),
            "disk_total_mb": round(disk.total / 2**20) if disk else None,
            "disk_used_mb": round(disk.used / 2**20) if disk else None,
            "study_data_mb": round(stored / 2**20, 1),
        },
        "api_uptime_s": round(now - telemetry.PROCESS_STARTED),
    }
    return {
        "measured_at": now,
        # each section only for users holding its permission; the rest is never sent
        "hardware": {"gpu": telemetry.gpu_snapshot(), "host": telemetry.host_metrics()}
        if has(user, "system.utilization")
        else None,
        "inference": inference if has(user, "system.inference") else None,
        "services": services if has(user, "system.health") else None,
        "system": system if has(user, "system.info") else None,
    }


class LLMControl(BaseModel):
    action: str  # unload | warm


@router.post("/system/controls/llm")
def llm_control(
    body: LLMControl, user: User = Depends(require_perm("system.configure")), db: Session = Depends(get_db)
):
    """Administrative control: release the language model's GPU memory, or load it ahead of use."""
    s = get_settings()
    if body.action not in ("unload", "warm"):
        raise HTTPException(422, "action must be unload or warm")
    if body.action == "unload" and jobs.llm_busy():
        raise HTTPException(
            409, "The language model is generating right now; try again when the queue is idle"
        )
    from app.llm.client import KEEP_ALIVE

    keep = 0 if body.action == "unload" else KEEP_ALIVE
    try:
        httpx.post(
            f"{s.ollama_url}/api/generate", json={"model": s.llm_model, "keep_alive": keep}, timeout=120
        ).raise_for_status()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Ollama did not accept the request: {exc.__class__.__name__}") from exc
    audit(db, f"system.llm_{body.action}", user_id=user.id)
    return {"ok": True, "action": body.action}
