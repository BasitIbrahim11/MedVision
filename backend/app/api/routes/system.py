from __future__ import annotations

import json

import httpx
from fastapi import APIRouter, Depends
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.ai.registry import MODALITY_SUPPORT, MODEL_CARDS, evaluation
from app.core.config import get_settings
from app.core.db import get_db
from app.core.security import current_user
from app.db_models import Analysis, Comparison, KnowledgeSource, Report, Study, TreatmentBrief, User
from app.services import jobs

router = APIRouter(prefix="/api", tags=["system"])


def gpu_status() -> dict:
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        procs = []
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            try:
                name = pynvml.nvmlSystemGetProcessName(p.pid)
                name = name.decode() if isinstance(name, bytes) else name
            except pynvml.NVMLError:
                name = "?"
            procs.append(
                {"pid": p.pid, "name": name.split("/")[-1], "used_mb": round((p.usedGpuMemory or 0) / 2**20)}
            )
        out = {
            "available": True,
            "name": pynvml.nvmlDeviceGetName(h)
            if isinstance(pynvml.nvmlDeviceGetName(h), str)
            else pynvml.nvmlDeviceGetName(h).decode(),
            "memory_total_mb": round(mem.total / 2**20),
            "memory_used_mb": round(mem.used / 2**20),
            "utilization_pct": util.gpu,
            "temperature_c": pynvml.nvmlDeviceGetTemperature(h, 0),
            "processes": procs,
        }
        pynvml.nvmlShutdown()
        return out
    except Exception as exc:  # no NVIDIA driver in this container/host
        return {"available": False, "reason": str(exc)}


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
def gpu(_: User = Depends(current_user)):
    return {
        "gpu": gpu_status(),
        "queues": jobs.queue_depths(),
        "vision_gpu_budget_mb": get_settings().vision_gpu_budget_mb,
        "llm_model": get_settings().llm_model,
    }


@router.get("/models")
def models(_: User = Depends(current_user)):
    return {
        "models": [{**c, "independent_evaluation": evaluation(c["id"])} for c in MODEL_CARDS],
        "modalities": [{"code": k, **v, "supported": bool(v["models"])} for k, v in MODALITY_SUPPORT.items()],
    }


@router.get("/dashboard")
def dashboard(user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Counts from the user's own data only (no synthetic statistics)."""
    own = user.role != "admin"

    def count(model, *where):
        q = select(func.count()).select_from(model)
        if own:
            q = q.where(model.owner_id == user.id)
        for w in where:
            q = q.where(w)
        return db.scalar(q)

    by_modality = db.execute(
        select(Study.modality, func.count())
        .where(Study.owner_id == user.id if own else True)
        .group_by(Study.modality)
    ).all()
    return {
        "studies": count(Study),
        "analyses": count(Analysis),
        "analyses_completed": count(Analysis, Analysis.status == "completed"),
        "analyses_failed": count(Analysis, Analysis.status == "failed"),
        "reports": count(Report),
        "comparisons": count(Comparison),
        "treatment_briefs": count(TreatmentBrief),
        "knowledge_sources": db.scalar(select(func.count()).select_from(KnowledgeSource)),
        "studies_by_modality": {m: n for m, n in by_modality},
    }


@router.get("/system/privacy")
def privacy(_: User = Depends(current_user)):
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
