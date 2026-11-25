"""Persistent data model.

AI outputs are stored as validated JSON documents (see ``app.schemas``) so that
every artefact keeps the exact evidence and provenance it was produced with.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    false,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.db import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _now() -> datetime:
    return datetime.now(UTC)


class User(Base):
    __tablename__ = "users"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(32), default="standard")  # admin | manager | standard | readonly
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    preferences: Mapped[dict] = mapped_column(JSON, default=dict)
    # individual overrides of the role's default permissions: {"grant": [...], "revoke": [...]}; NULL = none
    permissions: Mapped[dict | None] = mapped_column(JSON(none_as_null=True), nullable=True, default=None)
    # incremented when every existing session must end (password reset/change, deactivation)
    token_version: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    # set when an administrator issues a temporary password: the user must choose a new one first
    must_change_password: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    created_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # self-registered account waiting for an administrator to approve it (inactive until then)
    pending_approval: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # soft deletion: the row is kept for audit history and record ownership; the account can never sign in again
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Study(Base):
    """A de-identified imaging study (one or more series) owned by a user."""

    __tablename__ = "studies"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(255))
    patient_ref: Mapped[str] = mapped_column(String(64), default="")  # pseudonymous label only
    modality: Mapped[str] = mapped_column(String(32))  # resolved modality code, e.g. CXR, CT, MR
    modality_source: Mapped[str] = mapped_column(String(32))  # dicom | user | model
    body_part: Mapped[str] = mapped_column(String(64), default="")
    # microscopy / histopathology sample type (cells and specimens are not anatomical body parts)
    specimen: Mapped[str] = mapped_column(String(64), default="", server_default="")
    acquired_on: Mapped[str] = mapped_column(String(32), default="")  # user-supplied ordering label
    notes: Mapped[str] = mapped_column(Text, default="")
    modality_check: Mapped[dict] = mapped_column(JSON, default=dict)  # BiomedCLIP assessment
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    series: Mapped[list[Series]] = relationship(
        back_populates="study", cascade="all, delete-orphan", order_by="Series.created_at"
    )


class Series(Base):
    __tablename__ = "series"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(64), default="")  # e.g. FLAIR, T1c, PA
    source_format: Mapped[str] = mapped_column(String(32))  # dicom | dicom-series | nifti | png | ...
    storage_key: Mapped[str] = mapped_column(String(255))
    ndim: Mapped[int] = mapped_column(Integer)  # 2 or 3 (spatial)
    shape: Mapped[list] = mapped_column(JSON)
    spacing: Mapped[list] = mapped_column(JSON)
    channels: Mapped[int] = mapped_column(Integer, default=1)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)  # whitelisted technical metadata only
    quality: Mapped[dict] = mapped_column(JSON, default=dict)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    study: Mapped[Study] = relationship(back_populates="series")


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.id", ondelete="CASCADE"), index=True)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|completed|failed
    progress: Mapped[str] = mapped_column(String(255), default="")
    error: Mapped[str] = mapped_column(Text, default="")
    result: Mapped[dict] = mapped_column(JSON, default=dict)  # schemas.AnalysisResult
    reviews: Mapped[dict] = mapped_column(JSON, default=dict)  # finding_id -> clinician review
    runtime_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    analysis_id: Mapped[str] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"), index=True)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    detail: Mapped[str] = mapped_column(String(16))  # short | balanced | detailed
    status: Mapped[str] = mapped_column(String(16), default="queued")
    error: Mapped[str] = mapped_column(Text, default="")
    content: Mapped[dict] = mapped_column(JSON, default=dict)  # schemas.ReportContent
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # assistant | knowledge (image_qa: earlier conversations)
    analysis_id: Mapped[str | None] = mapped_column(
        ForeignKey("analyses.id", ondelete="CASCADE"), nullable=True, index=True
    )
    # the study the assistant conversation is about (its analysis can be refreshed by the assistant)
    study_id: Mapped[str | None] = mapped_column(
        ForeignKey("studies.id", ondelete="CASCADE"), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(String(255), default="New conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan", order_by="Message.created_at"
    )


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(16))  # user | assistant
    content: Mapped[str] = mapped_column(Text, default="")
    detail: Mapped[str] = mapped_column(String(16), default="balanced")
    status: Mapped[str] = mapped_column(String(16), default="completed")
    payload: Mapped[dict] = mapped_column(JSON, default=dict)  # schemas.GroundedAnswer
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    conversation: Mapped[Conversation] = relationship(back_populates="messages")


class Comparison(Base):
    __tablename__ = "comparisons"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    analysis_ids: Mapped[list] = mapped_column(JSON)  # chronological: prior ... current
    detail: Mapped[str] = mapped_column(String(16), default="balanced", server_default="balanced")
    status: Mapped[str] = mapped_column(String(16), default="queued")
    error: Mapped[str] = mapped_column(Text, default="")
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class TreatmentBrief(Base):
    __tablename__ = "treatment_briefs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    analysis_id: Mapped[str | None] = mapped_column(
        ForeignKey("analyses.id", ondelete="SET NULL"), nullable=True, index=True
    )
    condition: Mapped[str] = mapped_column(String(255))
    detail: Mapped[str] = mapped_column(String(16), default="balanced")
    status: Mapped[str] = mapped_column(String(16), default="queued")
    error: Mapped[str] = mapped_column(Text, default="")
    content: Mapped[dict] = mapped_column(JSON, default=dict)
    reviewed_by: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    review_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)


class KnowledgeSource(Base):
    """A document indexed into the vector store (MedlinePlus topic, PubMed record, ...)."""

    __tablename__ = "knowledge_sources"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # e.g. pmid:123, mplus:456
    source: Mapped[str] = mapped_column(String(32), index=True)  # medlineplus | pubmed
    title: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    published: Mapped[str] = mapped_column(String(32), default="")
    evidence_type: Mapped[str] = mapped_column(String(32))  # literature | guideline | reference
    publication_types: Mapped[list] = mapped_column(JSON, default=list)
    journal: Mapped[str] = mapped_column(Text, default="")
    chunks: Mapped[int] = mapped_column(Integer, default=0)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    user_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    action: Mapped[str] = mapped_column(String(64), index=True)
    resource_type: Mapped[str] = mapped_column(String(32), default="")
    resource_id: Mapped[str] = mapped_column(String(64), default="")
    ip: Mapped[str] = mapped_column(String(64), default="")
    details: Mapped[dict] = mapped_column(JSON, default=dict)


class RecordShare(Base):
    """A record an administrator explicitly shared with a user (read access). A shared study includes its images,
    analyses, reports and treatment summaries; comparisons are shared individually."""

    __tablename__ = "record_shares"
    __table_args__ = (UniqueConstraint("grantee_id", "resource_type", "resource_id", name="uq_record_share"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    grantee_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    resource_type: Mapped[str] = mapped_column(String(16))  # study | comparison
    resource_id: Mapped[str] = mapped_column(String(32), index=True)
    granted_by: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class BatchJob(Base):
    """One "run for selected studies" request (Image Analysis, Imaging Reports, Disease Diagnosis or Treatment &
    Clinical Management). Processed one
    study at a time by the vision worker (services/batch.py); every item keeps its own persistent status."""

    __tablename__ = "batch_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # analysis | report | diagnosis | treatment
    status: Mapped[str] = mapped_column(String(16), default="queued")  # queued|running|completed|cancelled
    options: Mapped[dict] = mapped_column(JSON, default=dict)  # e.g. {"detail": "balanced", "reuse": true}
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    items: Mapped[list[BatchItem]] = relationship(
        back_populates="batch", cascade="all, delete-orphan", order_by="BatchItem.position"
    )


class BatchItem(Base):
    __tablename__ = "batch_items"
    __table_args__ = (UniqueConstraint("batch_id", "study_id", name="uq_batch_study"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(ForeignKey("batch_jobs.id", ondelete="CASCADE"), index=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.id", ondelete="CASCADE"), index=True)
    position: Mapped[int] = mapped_column(Integer, default=0)
    # queued | processing | completed | failed | skipped | cancelled
    status: Mapped[str] = mapped_column(String(16), default="queued")
    detail: Mapped[str] = mapped_column(Text, default="")  # reason for skipped/failed, or "reused" for reuse
    reused: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    analysis_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    report_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    treatment_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, onupdate=_now)
    batch: Mapped[BatchJob] = relationship(back_populates="items")
