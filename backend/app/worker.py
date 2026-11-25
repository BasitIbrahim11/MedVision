"""RQ worker entrypoint.

    python -m app.worker vision   # GPU imaging models
    python -m app.worker llm      # reports, Q&A, knowledge, treatment, comparisons

On start-up the worker re-queues records left in 'queued'/'running' state by a
previous crash (their RQ job was lost with the process), so nothing hangs forever.
"""

from __future__ import annotations

import logging
import sys
import threading

from rq import Queue, SimpleWorker
from sqlalchemy import select

from app.core.db import init_db, session_scope
from app.db_models import Analysis, Comparison, Message, Report, TreatmentBrief
from app.services import batch, jobs, knowledge_ingest, retention, telemetry

log = logging.getLogger("medvision.worker")

RECOVERY = {
    "vision": [(Analysis, "app.pipeline.analyze.run_analysis")],
    "llm": [
        (Report, "app.services.reports.generate_report"),
        (TreatmentBrief, "app.services.treatment.generate_treatment"),
        (Comparison, "app.pipeline.compare.run_comparison"),
    ],
}


def recover(queue: str) -> None:
    q = Queue(queue, connection=jobs.redis_conn())
    queued_args = {tuple(j.args[:1]) for j in q.jobs}
    with session_scope() as db:
        for model, fn in RECOVERY[queue]:
            for row in db.scalars(select(model).where(model.status.in_(("queued", "running")))):
                if (row.id,) not in queued_args:
                    row.status = "queued"
                    jobs.enqueue(queue, fn, row.id)
                    log.info("re-queued stale %s %s", model.__tablename__, row.id)
        if queue == "llm":
            for msg in db.scalars(
                select(Message).where(Message.status.in_(("queued", "running")), Message.role == "assistant")
            ):
                if (msg.id,) not in queued_args:
                    jobs.enqueue(queue, "app.agent.orchestrator.run_turn", msg.id)
                    log.info("re-queued stale message %s", msg.id)


IDLE_RELEASE_S = 60  # an idle vision worker gives the card back to the LLM after this long


def release_idle_gpu() -> None:
    import time

    from app.ai.manager import get_manager

    while True:
        time.sleep(15)
        try:
            if not jobs.vision_busy():
                get_manager().offload_idle(IDLE_RELEASE_S)
        except Exception:  # noqa: BLE001 - never let the housekeeping thread die
            log.exception("idle GPU release failed")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    queue = sys.argv[1] if len(sys.argv) > 1 else "vision"
    if queue not in RECOVERY:
        raise SystemExit(f"unknown queue {queue}; use vision or llm")
    init_db()
    recover(queue)
    if queue == "vision":
        batch.recover()
    telemetry.start_heartbeat(queue)
    if queue == "vision":
        threading.Thread(target=retention.loop, daemon=True, name="retention").start()
        threading.Thread(target=release_idle_gpu, daemon=True, name="gpu-idle").start()
        # Jobs run in this process (no fork per job), so loaded models stay cached between analyses and batch items;
        # the GPU is released when the worker is idle. Measured: see docs/EVALUATION.md (GPU and inference).
        SimpleWorker([queue], connection=jobs.redis_conn()).work(with_scheduler=False)
        return
    # LLM queue: jobs run in this process (no fork per job) so the embedder and HTTP connection pools stay
    # warm. Measured before this change: every question re-loaded the embedding model (~4 s) in a fresh fork.
    from app.llm import client
    from app.rag.embed import embed

    embed(["warm-up"])
    threading.Thread(target=client.warm, daemon=True, name="llm-warm").start()
    # fresh database/vector store (e.g. after `docker compose down -v`): rebuild the MedlinePlus index
    threading.Thread(target=knowledge_ingest.ensure_medlineplus_index, daemon=True, name="kb-init").start()
    SimpleWorker([queue], connection=jobs.redis_conn()).work(with_scheduler=False)


if __name__ == "__main__":
    main()
