"""MedVision assistant orchestrator: one entry point that decides which internal capabilities a request needs.

Capabilities (the three engines stay internal):
* Disease Detection & Localization Engine - ``ensure_analysis`` reuses the study's current analysis or runs one
  on the imaging worker (and waits for it).
* Medical Language & Reasoning Engine - grounded interpretation / answers (streamed), report and comparison
  narratives.
* Medical Evidence Verification Engine - every generated sentence is checked against the cited evidence
  (``services.grounded``).

The planner is rule-based on purpose: it is instant, deterministic and auditable, and every executed step is
recorded on the assistant message (shown to the user as the assistant's work log).
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent import clinical
from app.core.config import get_settings
from app.core.db import session_scope
from app.db_models import Analysis, Comparison, Conversation, Message, Report, Study
from app.rag import retrieve
from app.rag.verify import CITE
from app.services import grounded, jobs, study_analysis

log = logging.getLogger("medvision.agent")
TOPIC_TTL_S = 7 * 24 * 3600
ANALYSIS_WAIT_S = 600

INTENTS = [  # first match wins; order encodes priority
    ("report", re.compile(r"\b(report|write[- ]?up|dictat\w*)\b", re.I)),
    (
        "compare",
        re.compile(
            r"\b(compar\w*|prior|previous|earlier|follow[- ]?up|interval|progress\w*|since (the )?last)\b",
            re.I,
        ),
    ),
    (
        "treatment",
        re.compile(
            r"\b(treat\w*|therap\w*|manag\w*|medicat\w*|drugs?|antibiotic\w*|surgery|next steps?)\b", re.I
        ),
    ),
]


@dataclass
class Turn:
    """Execution state of one assistant turn, persisted on the message as it progresses."""

    db: Session
    msg: Message
    steps: list[dict] = field(default_factory=list)
    artifacts: list[dict] = field(default_factory=list)
    _last_flush: float = 0.0
    _t0: float = field(default_factory=time.monotonic)

    def step(self, key: str, label: str, status: str = "running", detail: str = "") -> None:
        at = round(time.monotonic() - self._t0, 2)  # seconds since the turn started
        for s in self.steps:
            if s["key"] == key:
                s.update(status=status, label=label, detail=detail or s.get("detail", ""))
                if status != "running":
                    s["done_s"] = at
                break
        else:
            entry = {"key": key, "label": label, "status": status, "detail": detail, "start_s": at}
            if status != "running":
                entry["done_s"] = at
            self.steps.append(entry)
        self.flush(force=True)

    def flush(self, force: bool = False, content: str | None = None) -> None:
        now = time.monotonic()
        if not force and now - self._last_flush < 0.35:
            return
        self._last_flush = now
        if content is not None:
            self.msg.content = content
        self.msg.payload = {
            **(self.msg.payload or {}),
            "steps": list(self.steps),
            "artifacts": list(self.artifacts),
        }
        self.db.commit()


def plan(question: str, has_study: bool) -> str:
    if not has_study:
        return "knowledge"
    for intent, rx in INTENTS:
        if rx.search(question):
            return intent
    return "interpret"


# ----------------------------------------------------------------------------- tools


def ensure_analysis(t: Turn, study: Study) -> Analysis:
    """The study's current analysis; runs the imaging engine when none exists for this pipeline version."""
    db = t.db
    pending, started = study_analysis.ensure(db, study)
    if study_analysis.is_current(pending, study):
        t.step("analysis", "Reviewed the image analysis", "done", "Using the study's current image analysis.")
        return pending
    t.step(
        "analysis",
        "Analysing the image",
        "running",
        "Detecting and localising abnormalities…"
        if started
        else "An analysis of this study is already in progress…",
    )
    deadline = time.monotonic() + ANALYSIS_WAIT_S
    while True:
        db.refresh(pending)
        if pending.status == "completed":
            t.step("analysis", "Analysed the image", "done")
            return pending
        if pending.status == "failed":
            t.step("analysis", "Image analysis failed", "failed", pending.error)
            raise RuntimeError(f"Image analysis failed: {pending.error}")
        if time.monotonic() > deadline:
            raise TimeoutError("Image analysis did not finish in time")
        if pending.progress:
            t.step("analysis", "Analysing the image", "running", pending.progress.capitalize())
        time.sleep(1.0)


def _topic_query(a: Analysis) -> tuple[list[str], list[str] | None]:
    terms = clinical.topic_terms(a)
    return terms, (retrieve.keywords(" ".join(terms)) if terms else None)


def prefetch_evidence(analysis_id: str) -> None:
    """RQ job (llm queue), queued when an analysis completes: run the live literature search on the study's
    findings ahead of the first question, so answers can come from the local index without waiting for PubMed.
    The search runs in a background thread of the (in-process) worker so it never delays a question queued
    behind it; it needs no LLM."""
    if get_settings().is_test:
        _prefetch(analysis_id)
    else:
        threading.Thread(target=_prefetch, args=(analysis_id,), daemon=True, name="prefetch").start()


def _prefetch(analysis_id: str) -> None:
    with session_scope() as db:
        a = db.get(Analysis, analysis_id)
        if a is None or not (a.result or {}).get("supported"):
            return
        terms, topic = _topic_query(a)
        if not terms:
            return
        r = retrieve.gather(db, " ".join(terms), detail="balanced", topic_terms=topic, live=True)
        if not r.live_errors:
            try:
                jobs.redis_conn().setex(f"mv:topic:{a.id}", TOPIC_TTL_S, 1)
            except Exception:  # noqa: BLE001 - cache only
                pass
    if not get_settings().is_test:
        # imaging analysis may have asked the LLM to yield the GPU; a question about this study is the likely next step
        from app.llm import client

        client.warm()


def _topic_retrieval(t: Turn, a: Analysis, question: str, detail: str) -> retrieve.Retrieval:
    """Answer from the local evidence index (MedlinePlus + previously retrieved literature) whenever it holds
    enough relevant sources; the live PubMed search on the study's findings runs once per analysis (prefetched
    after the analysis, or now when local evidence is thin)."""
    terms, topic = _topic_query(a)
    topic = (topic or []) + retrieve.keywords(question, 3) if terms else None
    query = f"{question} {' '.join(terms)}"
    try:
        searched = bool(jobs.redis_conn().exists(f"mv:topic:{a.id}"))
    except Exception:  # noqa: BLE001 - cache only
        searched = False
    r = retrieve.gather(t.db, query, detail=detail, topic_terms=topic, live=False)
    lit = [e for e in r.evidence if e.kind in ("literature", "guideline")]
    if len(lit) >= 3 or (searched and r.evidence):
        return r
    r = retrieve.gather(t.db, query, detail=detail, topic_terms=topic, live=True)
    if not r.live_errors:
        try:
            jobs.redis_conn().setex(f"mv:topic:{a.id}", TOPIC_TTL_S, 1)
        except Exception:  # noqa: BLE001
            pass
    return r


def _history(conv: Conversation, exclude_id: str) -> list[dict]:
    msgs = [m for m in conv.messages if m.id != exclude_id and m.status == "completed" and m.content][-6:]
    return [{"role": m.role, "content": CITE.sub("", m.content)} for m in msgs]


def _stream(t: Turn):
    return lambda text: t.flush(content=text)


def interpret(t: Turn, conv: Conversation, study: Study, a: Analysis, question: str, detail: str) -> None:
    findings = clinical.clinical_findings(a)
    t.step(
        "findings",
        "Interpreted the imaging findings",
        "done",
        ", ".join(f["name"] for f in findings[:4]) or "No abnormality detected by the current analysis",
    )
    t.step("evidence", "Retrieving medical evidence", "running")
    r = _topic_retrieval(t, a, question, detail)
    t.step("evidence", "Retrieved medical evidence", "done", f"{len(r.evidence)} sources")
    t.step("answer", "Composing the answer", "running")
    task = (
        f"The user is asking about the selected medical image ({study.modality}).\nQuestion: {question}\n"
        "Answer as a clinical imaging assistant. Describe what the image shows using the IMG items (findings, "
        "locations, sizes, review state) and explain their clinical meaning using LIT/GDL items. Keep pending "
        "AI-detected findings clearly provisional and never call them confirmed unless the IMG item says "
        "clinician-confirmed. Do not mention software, models, scores or thresholds."
    )
    ans = grounded.generate(
        task,
        evidence=clinical.image_evidence(a, study) + r.evidence,
        passages=r.passages,
        detail=detail,
        history=_history(conv, t.msg.id),
        retrieval=r,
        on_text=_stream(t),
    )
    t.step("answer", "Composed and verified the answer", "done")
    t.msg.content = ans.answer
    t.msg.payload = {**t.msg.payload, **ans.model_dump(mode="json")}


def knowledge(t: Turn, conv: Conversation, question: str, detail: str) -> None:
    prev = [m.payload.get("question", "") for m in conv.messages if m.role == "user" and m.id != t.msg.id]
    rq = f"{prev[-1]} {question}" if prev and len(question.split()) < 8 else question
    t.step("evidence", "Searching medical literature and guidelines", "running")
    r = retrieve.gather(t.db, rq, detail=detail)
    t.step("evidence", "Retrieved medical evidence", "done", f"{len(r.evidence)} sources")
    t.step("answer", "Composing the answer", "running")
    ans = grounded.generate(
        f"Question: {question}\nAnswer as a medical knowledge reference. Where relevant, separate established "
        "knowledge, guideline recommendations, and emerging or disputed research.",
        evidence=r.evidence,
        passages=r.passages,
        detail=detail,
        history=_history(conv, t.msg.id),
        retrieval=r,
        on_text=_stream(t),
    )
    t.step("answer", "Composed and verified the answer", "done")
    t.msg.content = ans.answer
    t.msg.payload = {**t.msg.payload, **ans.model_dump(mode="json")}


def make_report(t: Turn, a: Analysis, detail: str) -> None:
    from app.services.reports import generate_report

    t.step("report", "Writing the imaging report", "running")
    rep = Report(analysis_id=a.id, owner_id=a.owner_id, detail=detail)
    t.db.add(rep)
    t.db.commit()
    generate_report(rep.id)
    t.db.refresh(rep)
    if rep.status != "completed":
        t.step("report", "Report generation failed", "failed", rep.error)
        t.msg.content = f"The report could not be generated: {rep.error}"
        return
    t.artifacts.append(
        {"type": "report", "id": rep.id, "url": f"/reports/{rep.id}", "title": "Imaging report"}
    )
    t.step("report", "Wrote the imaging report (draft, pending clinician sign-off)", "done")
    impression = next((s["body"] for s in rep.content.get("sections", []) if s["title"] == "Impression"), "")
    t.msg.content = (
        "I have drafted the imaging report. It stays a draft until a clinician reviews the findings and signs it.\n\n"
        + (f"**Impression**\n\n{impression}" if impression else "")
    )
    t.msg.payload = {
        **t.msg.payload,
        "evidence": rep.content.get("evidence", []),
        "verification": rep.content.get("verification"),
    }


def prior_candidates(db: Session, study: Study) -> tuple[Study | None, list[Study]]:
    """Same-patient prior (matching patient reference) or the list of studies the user may choose from."""
    others = db.scalars(
        select(Study)
        .where(Study.owner_id == study.owner_id, Study.id != study.id, Study.modality == study.modality)
        .order_by(Study.created_at.desc())
    ).all()
    if study.patient_ref:
        same = [s for s in others if s.patient_ref == study.patient_ref]
        if same:
            return same[0], same
    return None, others[:6]


def make_comparison(t: Turn, conv: Conversation, study: Study, a: Analysis, compare_with: str | None) -> None:
    from app.pipeline.compare import run_comparison

    t.step("prior", "Finding the study to compare with", "running")
    if compare_with:
        prior = t.db.get(Study, compare_with)
        if prior is None or prior.owner_id != study.owner_id:
            raise ValueError("The selected prior study was not found")
    else:
        prior, candidates = prior_candidates(t.db, study)
        if prior is None:
            t.step("prior", "Need the prior study", "needs_input")
            t.msg.content = (
                "Which earlier study should I compare this image with? MedVision cannot match studies to the same "
                "patient automatically when no patient reference is recorded."
                if candidates
                else f"There is no other {study.modality} study in your library to compare with. Upload the prior "
                "study first."
            )
            t.msg.payload = {
                **t.msg.payload,
                "choices": [
                    {
                        "study_id": s.id,
                        "title": s.title,
                        "date": s.acquired_on or s.created_at.date().isoformat(),
                    }
                    for s in candidates
                ],
            }
            return
    t.step("prior", f"Comparing with '{prior.title}'", "done")
    prior_a = ensure_analysis(t, prior)
    t.step("compare", "Comparing the images", "running")
    cmp = Comparison(owner_id=study.owner_id, analysis_ids=[prior_a.id, a.id])
    t.db.add(cmp)
    t.db.commit()
    run_comparison(cmp.id)
    t.db.refresh(cmp)
    if cmp.status != "completed":
        t.step("compare", "Comparison failed", "failed", cmp.error)
        t.msg.content = f"The comparison could not be completed: {cmp.error}"
        return
    t.artifacts.append(
        {
            "type": "comparison",
            "id": cmp.id,
            "url": f"/comparative-analysis/{cmp.id}",
            "title": "Comparative analysis",
        }
    )
    t.step("compare", "Compared the images", "done")
    res = cmp.result or {}
    narrative = (res.get("narrative") or {}).get("answer", "")
    m = re.search(r"#+\s*Comparative impression\s*\n(.+)", narrative, re.S | re.I)
    if m:
        narrative = "**Comparative impression**\n\n" + m.group(1).strip()
    summary = next((s["body"] for s in res.get("report", []) if s["title"] == "Change summary"), "")
    t.msg.content = narrative or summary or res.get("reason", "The comparison is complete.")
    if res.get("narrative"):
        n = res["narrative"]
        t.msg.payload = {
            **t.msg.payload,
            "evidence": n.get("evidence", []),
            "verification": n.get("verification"),
        }


def make_treatment(t: Turn, a: Analysis, detail: str, context: str) -> None:
    from app.services import treatment

    t.step("treatment", "Retrieving clinical management guidance", "running")
    brief = treatment.create_brief(t.db, a.owner_id, a, [], detail, context)
    if brief.status != "completed":
        treatment.generate_treatment(brief.id)
        t.db.refresh(brief)
    c = brief.content or {}
    t.artifacts.append(
        {
            "type": "treatment",
            "id": brief.id,
            "url": f"/treatment/{brief.id}",
            "title": "Treatment & clinical management",
        }
    )
    if c.get("no_abnormality"):
        t.step("treatment", "No abnormality to manage", "done")
        t.msg.content = f"**{c['message']}.** {c['note']}"
        return
    if brief.status != "completed":
        t.step("treatment", "Treatment information failed", "failed", brief.error)
        t.msg.content = f"Treatment information could not be generated: {brief.error}"
        return
    t.step("treatment", "Summarised clinical management (pending clinician review)", "done")
    secs = c.get("sections", [])
    first = secs[0]["body"] if secs else ""
    t.msg.content = (
        f"Clinical management information for: {c.get('condition', '')}. This is general, guideline-based "
        "information; decisions for this patient need clinician assessment.\n\n" + first
    )
    t.msg.payload = {
        **t.msg.payload,
        "evidence": c.get("evidence", []),
        "verification": c.get("verification"),
    }


# ----------------------------------------------------------------------------- entry point


def run_turn(message_id: str) -> None:
    """RQ job (llm queue): execute one assistant turn."""
    with session_scope() as db:
        msg = db.get(Message, message_id)
        conv = db.get(Conversation, msg.conversation_id)
        question = msg.payload.get("question", "")
        detail = msg.detail
        t = Turn(db, msg)
        msg.status = "running"
        try:
            study = db.get(Study, conv.study_id) if conv.study_id else None
            if study is None and conv.analysis_id:  # conversations started from a specific analysis
                study = db.get(Study, db.get(Analysis, conv.analysis_id).study_id)
            intent = plan(question, study is not None)
            msg.payload = {**msg.payload, "intent": intent}
            t.step("plan", PLAN_LABEL[intent], "done")
            if intent == "knowledge":
                knowledge(t, conv, question, detail)
            else:
                a = ensure_analysis(t, study)
                conv.analysis_id = a.id
                if not (a.result or {}).get("supported"):
                    t.step("findings", "No diagnostic assessment available", "done")
                    msg.content = "I cannot interpret this image clinically: " + (a.result or {}).get(
                        "unsupported_reason", "this type of image is not supported."
                    )
                elif intent == "report":
                    make_report(t, a, detail)
                elif intent == "compare":
                    make_comparison(t, conv, study, a, msg.payload.get("compare_with"))
                elif intent == "treatment":
                    make_treatment(t, a, detail, msg.payload.get("context", ""))
                else:
                    interpret(t, conv, study, a, question, detail)
            msg.status = "completed"
        except Exception as exc:
            log.exception("assistant turn failed")
            for s in t.steps:
                if s["status"] == "running":
                    s["status"] = "failed"
            msg.status = "failed"
            msg.content = f"I could not complete this request: {exc}"
        msg.payload = {**msg.payload, "steps": t.steps, "artifacts": t.artifacts}


PLAN_LABEL = {
    "knowledge": "Understood: a general medical question",
    "interpret": "Understood: a question about this image",
    "report": "Understood: write an imaging report",
    "compare": "Understood: compare with a prior study",
    "treatment": "Understood: clinical management of the findings",
}
