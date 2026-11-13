"""Request/response models for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator

Detail = Literal["short", "balanced", "detailed"]


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class UserOut(ORM):
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    preferences: dict
    created_at: datetime
    last_login_at: datetime | None


class RegisterIn(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=10, max_length=256)


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class ProfileIn(BaseModel):
    full_name: str | None = Field(None, min_length=1, max_length=255)
    preferences: dict | None = None


class PasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=10, max_length=256)


class RoleIn(BaseModel):
    role: Literal["admin", "clinician", "researcher"] | None = None
    is_active: bool | None = None


class SeriesOut(ORM):
    id: str
    label: str
    source_format: str
    ndim: int
    shape: list
    spacing: list
    channels: int
    meta: dict
    quality: dict
    size_bytes: int
    created_at: datetime


class StudyOut(ORM):
    id: str
    owner_id: str
    title: str
    patient_ref: str
    modality: str
    modality_source: str
    body_part: str
    acquired_on: str
    notes: str
    created_at: datetime
    series: list[SeriesOut]
    warnings: list[str] = []


class StudyPatch(BaseModel):
    """User-entered study details only; the source images and their DICOM metadata are never modified."""

    title: str | None = Field(None, min_length=1, max_length=255)
    patient_ref: str | None = Field(None, max_length=64)
    acquired_on: str | None = Field(None, max_length=32)
    notes: str | None = Field(None, max_length=4000)
    body_part: str | None = Field(None, max_length=64)
    modality: str | None = Field(None, max_length=16)
    series_labels: dict[str, str] | None = None


class AnalysisIn(BaseModel):
    force: bool = False


class AnalysisOut(ORM):
    id: str
    study_id: str
    owner_id: str
    status: str
    progress: str
    error: str
    # None until the job has completed: a queued/running analysis has no result, and an empty dict would
    # look like a (malformed) result to clients.
    result: dict | None
    reviews: dict
    runtime_ms: float
    created_at: datetime
    completed_at: datetime | None

    @model_validator(mode="after")
    def _no_partial_result(self) -> AnalysisOut:
        if self.status != "completed":
            self.result = None
        return self


class AnalysisSummary(ORM):
    id: str
    study_id: str
    status: str
    created_at: datetime
    completed_at: datetime | None
    runtime_ms: float
    study_title: str = ""
    modality: str = ""
    n_suspected: int = 0
    n_urgent: int = 0
    supported: bool | None = None


class ReviewIn(BaseModel):
    finding_id: str
    decision: Literal["confirmed", "rejected", "uncertain"]
    note: str = Field("", max_length=2000)


class ReportIn(BaseModel):
    analysis_id: str
    detail: Detail = "balanced"


class ReportOut(ORM):
    id: str
    analysis_id: str
    detail: str
    status: str
    error: str
    content: dict
    created_at: datetime


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    detail: Detail = "balanced"
    conversation_id: str | None = None
    study_id: str | None = None  # assistant: the study the question is about (analysed on demand)
    analysis_id: str | None = None  # earlier clients: a specific analysis
    compare_with: str | None = None  # assistant: prior study chosen for a comparison
    use_vlm: bool = False


class MessageOut(ORM):
    id: str
    role: str
    content: str
    detail: str
    status: str
    payload: dict
    created_at: datetime


class ConversationOut(ORM):
    id: str
    kind: str
    analysis_id: str | None
    study_id: str | None = None
    title: str
    created_at: datetime
    messages: list[MessageOut] = []


class CompareIn(BaseModel):
    analysis_ids: list[str] = Field(min_length=2, max_length=6)


class ComparisonOut(ORM):
    id: str
    analysis_ids: list
    status: str
    error: str
    result: dict
    created_at: datetime


class TreatmentIn(BaseModel):
    """Treatment information is always about the findings of one analysed image."""

    analysis_id: str
    finding_ids: list[str] = Field(default_factory=list, max_length=20)  # empty = all positive findings
    detail: Detail = "balanced"
    patient_context: str = Field("", max_length=2000)  # optional, user-supplied (age, symptoms, history)


class TreatmentReviewIn(BaseModel):
    note: str = Field("", max_length=4000)


class TreatmentOut(ORM):
    id: str
    analysis_id: str | None
    condition: str
    detail: str
    status: str
    error: str
    content: dict
    reviewed_by: str | None
    reviewed_at: datetime | None
    review_note: str
    created_at: datetime


class IngestIn(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    max_results: int = Field(20, ge=1, le=100)
