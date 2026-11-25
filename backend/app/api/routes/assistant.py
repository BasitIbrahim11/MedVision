"""Medical assistant conversations (study-based or general) and Medical Knowledge conversations.

Both are executed by the assistant orchestrator (app.agent.orchestrator.run_turn)."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_analysis, get_study
from app.core.audit import audit
from app.core.db import get_db
from app.core.security import ensure_access, require_any_perm, require_perm
from app.db_models import Conversation, Message, User
from app.schemas.api import AskIn, ConversationOut, MessageOut
from app.services import jobs

router = APIRouter(prefix="/api", tags=["assistant"])
can_view = require_any_perm("assistant.use", "knowledge.view")  # own conversations
can_ask = require_perm("assistant.use")
can_ask_knowledge = require_perm("knowledge.view")


def title_from(question: str) -> str:
    t = re.sub(r"\s+", " ", question).strip()
    return t[:80] + ("…" if len(t) > 80 else "")


def _conversation(db: Session, user: User, body: AskIn, kind: str) -> Conversation:
    if body.conversation_id:
        conv = db.get(Conversation, body.conversation_id)
        if conv is None or conv.kind not in KINDS[kind]:
            raise HTTPException(404, "Conversation not found")
        ensure_access(user, conv.owner_id, write=True)  # only the owner continues a conversation
        return conv
    study_id = None
    if kind == "assistant":
        if body.study_id:
            study_id = get_study(db, user, body.study_id).id
        elif body.analysis_id:
            study_id = get_analysis(db, user, body.analysis_id).study_id
    conv = Conversation(owner_id=user.id, kind=kind, study_id=study_id, title=title_from(body.question))
    db.add(conv)
    db.flush()
    return conv


KINDS = {"assistant": ("assistant", "image_qa"), "knowledge": ("knowledge",)}


def _ask(kind: str, body: AskIn, request: Request, user: User, db: Session) -> ConversationOut:
    conv = _conversation(db, user, body, kind)
    if body.compare_with:
        get_study(db, user, body.compare_with)
    db.add(
        Message(
            conversation_id=conv.id,
            role="user",
            content=body.question,
            detail=body.detail,
            payload={"question": body.question},
        )
    )
    pending = Message(
        conversation_id=conv.id,
        role="assistant",
        content="",
        detail=body.detail,
        status="queued",
        payload={"question": body.question, "compare_with": body.compare_with},
    )
    db.add(pending)
    db.commit()
    audit(
        db, f"{kind}.ask", user_id=user.id, resource_type="conversation", resource_id=conv.id, request=request
    )
    jobs.enqueue("llm", "app.agent.orchestrator.run_turn", pending.id)
    db.refresh(conv)
    return conv


@router.post("/ask", response_model=ConversationOut, status_code=202)
def ask_assistant(
    body: AskIn, request: Request, user: User = Depends(can_ask), db: Session = Depends(get_db)
):
    """The medical assistant: answers about a study (analysed on demand), writes reports, compares studies,
    retrieves management guidance, or answers general medical questions when no study is selected."""
    return _ask("assistant", body, request, user, db)


@router.post("/knowledge/ask", response_model=ConversationOut, status_code=202)
def ask_knowledge(
    body: AskIn, request: Request, user: User = Depends(can_ask_knowledge), db: Session = Depends(get_db)
):
    return _ask(
        "knowledge", body.model_copy(update={"study_id": None, "analysis_id": None}), request, user, db
    )


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(
    kind: str | None = None,
    analysis_id: str | None = None,
    study_id: str | None = None,
    user: User = Depends(can_view),
    db: Session = Depends(get_db),
):
    # conversations are personal: listed for their owner only, whatever the role
    q = select(Conversation).where(Conversation.owner_id == user.id).order_by(Conversation.created_at.desc())
    if kind:
        q = q.where(Conversation.kind.in_(KINDS.get(kind, (kind,))))
    if study_id:
        q = q.where(Conversation.study_id == study_id)
    if analysis_id:
        q = q.where(Conversation.analysis_id == analysis_id)
    convs = db.scalars(q.limit(100)).all()
    return [
        ConversationOut(
            id=c.id,
            kind=c.kind,
            analysis_id=c.analysis_id,
            study_id=c.study_id,
            title=c.title,
            created_at=c.created_at,
        )
        for c in convs
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
def read_conversation(conversation_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, conv.owner_id)
    return conv


@router.get("/messages/{message_id}", response_model=MessageOut)
def read_message(message_id: str, user: User = Depends(can_view), db: Session = Depends(get_db)):
    msg = db.get(Message, message_id)
    if msg is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, db.get(Conversation, msg.conversation_id).owner_id)
    return msg


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: str, request: Request, user: User = Depends(can_view), db: Session = Depends(get_db)
):
    conv = db.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(404, "Not found")
    ensure_access(user, conv.owner_id, write=True)
    db.delete(conv)
    db.commit()
    audit(
        db,
        "conversation.delete",
        user_id=user.id,
        resource_type="conversation",
        resource_id=conversation_id,
        request=request,
    )
