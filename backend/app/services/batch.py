"""Batch processing: "Run All Analyses", "Generate Reports for Selected Studies", "Run Disease Diagnosis for
Selected Studies" and "Generate All Treatment Summaries".

* A batch is a persistent ``BatchJob`` with one ``BatchItem`` per study; every item keeps its own status (queued,
  processing, completed, failed, skipped, cancelled) in the database, so progress survives page reloads and worker
  restarts.
* The vision worker processes ONE item per queue job and then queues the next step: an interactive analysis started
  meanwhile runs between two batch items instead of waiting for the whole batch, and the worker's model cache stays
  warm across studies (models are not reloaded per study).
* Each item uses the study's shared current analysis (``study_analysis``): reused when it is current, run when it is
  missing or outdated - so a batch never repeats inference that already exists, and each study is routed to its own
  modality-specific workflow (``pipeline.routing``).
* Report items then get their own report, treatment items their own treatment & clinical management summary (llm
  queue); the item's status follows that report or summary. A study without a positive finding gets the stored
  "no abnormality detected" / "inconclusive" summary at once (no generation, no invented condition).
* Cancelling is safe: queued items are cancelled at once; the item being processed finishes normally.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.db import session_scope
from app.core.security import has
from app.db_models import Analysis, BatchItem, BatchJob, Report, Study, TreatmentBrief, User
from app.services import jobs, study_analysis

log = logging.getLogger("medvision.batch")
KINDS = ("analysis", "report", "diagnosis", "treatment")
TERMINAL = {"completed", "failed", "skipped", "cancelled"}
ACTIVE = ("queued", "running")


def create(db: Session, user: User, kind: str, studies: list[Study], options: dict) -> BatchJob:
    """New batch; studies already being processed by another active batch of the same kind are skipped."""
    busy = set(
        db.scalars(
            select(BatchItem.study_id)
            .join(BatchJob, BatchJob.id == BatchItem.batch_id)
            .where(
                BatchJob.owner_id == user.id,
                BatchJob.kind == kind,
                BatchJob.status.in_(ACTIVE),
                BatchItem.status.in_(("queued", "processing")),
            )
        )
    )
    b = BatchJob(owner_id=user.id, kind=kind, options=options)
    db.add(b)
    db.flush()
    for i, st in enumerate(studies):
        item = BatchItem(batch_id=b.id, study_id=st.id, position=i)
        if st.id in busy:
            item.status, item.detail = "skipped", "Already being processed by another batch."
        db.add(item)
    db.commit()
    db.refresh(b)
    if any(it.status == "queued" for it in b.items):
        jobs.enqueue("vision", "app.services.batch.step", b.id)
    else:
        finish(b)
        db.commit()
    return b


def active_duplicate(db: Session, user: User, kind: str, study_ids: list[str]) -> BatchJob | None:
    """An identical batch that is still running (a repeated click returns it instead of starting another)."""
    for b in db.scalars(
        select(BatchJob).where(
            BatchJob.owner_id == user.id, BatchJob.kind == kind, BatchJob.status.in_(ACTIVE)
        )
    ):
        if sorted(it.study_id for it in b.items) == sorted(study_ids):
            return b
    return None


def sync(db: Session, b: BatchJob) -> None:
    """Follow report / treatment items to their document's status and close the batch when nothing is left to do."""
    for it in b.items:
        if it.status != "processing" or not (it.report_id or it.treatment_id):
            continue
        doc, what = (
            (db.get(Report, it.report_id), "report")
            if it.report_id
            else (db.get(TreatmentBrief, it.treatment_id), "summary")
        )
        if doc is None:
            it.status, it.detail = "failed", f"The {what} was deleted."
        elif doc.status == "completed":
            it.status = "completed"
        elif doc.status == "failed":
            it.status, it.detail = "failed", doc.error or f"Generating the {what} failed."
    finish(b)


def finish(b: BatchJob) -> None:
    if b.status in ("completed", "cancelled"):
        return
    if all(it.status in TERMINAL for it in b.items):
        b.status = "cancelled" if b.cancel_requested else "completed"
        b.finished_at = datetime.now(UTC)


def cancel(db: Session, b: BatchJob) -> None:
    b.cancel_requested = True
    for it in b.items:
        if it.status == "queued":
            it.status, it.detail = "cancelled", "Cancelled before processing."
    finish(b)
    db.commit()


def retry(db: Session, b: BatchJob) -> int:
    n = 0
    for it in b.items:
        if it.status in ("failed", "cancelled"):
            it.status, it.detail, it.report_id, it.treatment_id = "queued", "", None, None
            n += 1
    if n:
        b.status, b.cancel_requested, b.finished_at = "queued", False, None
        db.commit()
        jobs.enqueue("vision", "app.services.batch.step", b.id)
    return n


# ------------------------------------------------------------------------------------------------ worker


def step(batch_id: str) -> None:
    """RQ job (vision queue): process the next queued item, then queue the following step."""
    with session_scope() as db:
        b = db.get(BatchJob, batch_id)
        if b is None or b.status in ("completed", "cancelled"):
            return
        sync(db, b)
        item = next((it for it in b.items if it.status == "queued"), None)
        if item is None or b.cancel_requested:
            if b.cancel_requested:
                cancel(db, b)
            db.commit()
            return
        b.status = "running"
        item.status, item.detail = "processing", ""
        item.attempts += 1
        db.commit()
        try:
            _process(db, b, item)
        except Exception as exc:  # recorded on the item; the batch continues with the next study
            log.exception("batch %s item %s failed", b.id, item.study_id)
            db.rollback()
            item = db.get(BatchItem, item.id)
            item.status, item.detail = "failed", f"{exc.__class__.__name__}: {exc}"[:500]
        sync(db, b)
        db.commit()
        more = any(it.status == "queued" for it in b.items) and not b.cancel_requested
    if more:
        jobs.enqueue("vision", "app.services.batch.step", batch_id)


def _analysis(db: Session, study: Study, owner: User) -> tuple[Analysis | None, bool, str, str]:
    """(current analysis, reused, item status when there is none, reason). Runs the analysis in this worker when it
    is missing or outdated."""
    from app.pipeline.analyze import run_analysis

    rows = list(
        db.scalars(select(Analysis).where(Analysis.study_id == study.id).order_by(Analysis.created_at.desc()))
    )
    current = next((a for a in rows if study_analysis.is_current(a, study)), None)
    if current:
        return current, True, "", ""
    a = next((a for a in rows if a.status in ("queued", "running")), None)
    if a is None:
        if not has(owner, "analysis.run"):
            return None, False, "skipped", "Not analysed yet, and your role cannot start an analysis."
        a = Analysis(study_id=study.id, owner_id=study.owner_id)
        db.add(a)
        db.commit()
    run_analysis(
        a.id
    )  # a queued single-run job for the same analysis later finds it completed and does nothing
    db.refresh(a)
    if a.status != "completed":
        return None, False, "failed", a.error or "The analysis failed."
    return a, False, "", ""


def _process(db: Session, b: BatchJob, item: BatchItem) -> None:
    from app.pipeline import routing

    study = db.get(Study, item.study_id)
    owner = db.get(User, b.owner_id)
    if study is None:
        item.status, item.detail = "skipped", "The study was deleted."
        return
    if b.kind in ("diagnosis", "treatment"):  # no validated diagnostic workflow -> no findings to manage
        sup = routing.support(study.modality, study.body_part, study.specimen)
        if not sup["supported"]:
            item.status, item.detail = "skipped", sup["reason"]
            return
    a, reused, status, reason = _analysis(db, study, owner)
    if a is None:
        item.status, item.detail = status, reason
        return
    item.analysis_id = a.id
    if b.kind == "treatment":
        _treatment(db, b, item, a)
        return
    if b.kind != "report":
        item.status, item.reused = "completed", reused
        item.detail = "Existing current analysis reused." if reused else ""
        return
    detail = b.options.get("detail", "balanced")
    if b.options.get("reuse", True):
        rep = db.scalars(
            select(Report)
            .where(Report.analysis_id == a.id, Report.detail == detail, Report.status == "completed")
            .order_by(Report.created_at.desc())
        ).first()
        if rep:
            item.status, item.reused, item.report_id = "completed", True, rep.id
            item.detail = "Existing report for the current analysis reused."
            return
    rep = Report(analysis_id=a.id, owner_id=a.owner_id, detail=detail)
    db.add(rep)
    db.commit()
    item.report_id = rep.id  # status follows the report (sync)
    jobs.enqueue("llm", "app.services.reports.generate_report", rep.id)


def _treatment(db: Session, b: BatchJob, item: BatchItem, a: Analysis) -> None:
    """One treatment & clinical management summary per study, from the study's own positive findings (all of them,
    as on the Treatment page). A completed summary of the current analysis at this detail level is reused."""
    from app.services import treatment

    detail = b.options.get("detail", "balanced")
    if b.options.get("reuse", True):
        prev = db.scalars(
            select(TreatmentBrief)
            .where(
                TreatmentBrief.analysis_id == a.id,
                TreatmentBrief.detail == detail,
                TreatmentBrief.status == "completed",
            )
            .order_by(TreatmentBrief.created_at.desc())
        ).first()
        if prev and not prev.content.get("patient_context"):
            item.status, item.reused, item.treatment_id = "completed", True, prev.id
            item.detail = "Existing summary for the current analysis reused."
            return
    brief = treatment.create_brief(db, b.owner_id, a, [], detail)
    item.treatment_id = brief.id
    if brief.status == "completed":  # nothing to address: the stored no-abnormality / inconclusive summary
        item.status, item.detail = "completed", brief.condition
        return
    jobs.enqueue(
        "llm", "app.services.treatment.generate_treatment", brief.id
    )  # status follows the summary (sync)


def recover() -> None:
    """Vision worker start-up: re-queue batches whose step job was lost with a previous worker process."""
    with session_scope() as db:
        for b in db.scalars(select(BatchJob).where(BatchJob.status.in_(ACTIVE))):
            for it in b.items:
                if it.status == "processing" and not (it.report_id or it.treatment_id):
                    it.status = "queued"  # interrupted mid-item: process it again
            db.commit()
            jobs.enqueue("vision", "app.services.batch.step", b.id)
            log.info("re-queued batch %s", b.id)
