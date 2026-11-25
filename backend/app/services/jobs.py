"""Background job dispatch (RQ on Redis).

Two queues keep GPU-heavy imaging work from blocking language/RAG work:
``vision`` (image analysis, comparison) and ``llm`` (reports, Q&A, knowledge,
treatment). In the test environment jobs run inline.
"""

from __future__ import annotations

import importlib
import logging
from functools import lru_cache

from redis import Redis
from rq import Queue, Retry
from rq.registry import StartedJobRegistry

from app.core.config import get_settings

log = logging.getLogger("medvision.jobs")
TIMEOUTS = {"vision": 60 * 30, "llm": 60 * 15}


@lru_cache
def redis_conn() -> Redis:
    return Redis.from_url(get_settings().redis_url)


def enqueue(queue: str, fn: str, *args, **kwargs) -> str | None:
    """``fn`` is a dotted path ("app.pipeline.analyze.run_analysis") so that the API process never
    imports the heavy ML stack."""
    if get_settings().is_test:
        module, name = fn.rsplit(".", 1)
        getattr(importlib.import_module(module), name)(*args, **kwargs)
        return None
    q = Queue(queue, connection=redis_conn(), default_timeout=TIMEOUTS[queue])
    job = q.enqueue(
        fn,
        *args,
        **kwargs,
        retry=Retry(max=1) if queue == "llm" else None,
        result_ttl=3600,
        failure_ttl=86400,
    )
    return job.id


def queue_depths() -> dict[str, int]:
    try:
        return {name: Queue(name, connection=redis_conn()).count for name in TIMEOUTS}
    except Exception:
        return {}


def vision_busy() -> bool:
    """True while a vision-queue job is executing."""
    try:
        return StartedJobRegistry("vision", connection=redis_conn()).count > 0
    except Exception:
        return True


def llm_busy() -> bool:
    """True while an LLM-queue job is executing (it may be generating on the GPU right now)."""
    try:
        return StartedJobRegistry("llm", connection=redis_conn()).count > 0
    except Exception:
        return True  # unknown -> assume busy, never interrupt
