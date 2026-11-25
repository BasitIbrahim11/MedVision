"""Request/response models for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator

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
    must_change_password: bool = False
    pending_approval: bool = False
    role_label: str = ""
    permissions: list[str] = []  # effective permissions: role defaults + grants - revocations
    overrides: dict = {"grant": [], "revoke": []}  # individual differences from the role defaults
    custom_permissions: bool = False  # True when the user has individual overrides

    @model_validator(mode="before")
    @classmethod
    def _effective(cls, data):
        """From a User row: effective permissions, individual overrides and the role's display name."""
        from app.core.security import ROLES, normalise_overrides, permissions_of
        from app.db_models import User

        if not isinstance(data, User):
            return data
        keys = ("id", "email", "full_name", "role", "is_active", "preferences", "created_at", "last_login_at")
        overrides = (
            normalise_overrides(data.permissions, data.role)
            if data.role != "admin"
            else {"grant": [], "revoke": []}
        )
        return {
            **{k: getattr(data, k) for k in keys},
            "must_change_password": bool(data.must_change_password),
            "pending_approval": bool(data.pending_approval),
            "role_label": ROLES.get(data.role, {}).get("label", data.role),
            "permissions": sorted(permissions_of(data)),
            "overrides": overrides,
            "custom_permissions": bool(overrides["grant"] or overrides["revoke"]),
        }


def _strong(pw: str) -> str:
    if not (any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw)):
        raise ValueError("Password must contain at least one letter and one number")
    return pw


class RegisterIn(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=2, max_length=255)
    password: str = Field(min_length=10, max_length=256)

    @field_validator("full_name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 2:
            raise ValueError("Enter your full name")
        return v

    @field_validator("password")
    @classmethod
    def _pw(cls, v: str) -> str:
        return _strong(v)


class LoginIn(BaseModel):
    email: EmailStr
    password: str
    # False: the sign-in cookie lasts until the browser closes (the token's own lifetime is unchanged either way)
    remember: bool = True


class ProfileIn(BaseModel):
    full_name: str | None = Field(None, min_length=1, max_length=255)
    preferences: dict | None = None


class PasswordIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=10, max_length=256)

    @field_validator("new_password")
    @classmethod
    def _pw(cls, v: str) -> str:
        return _strong(v)


Role = Literal["admin", "manager", "standard", "readonly"]


class AdminUserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=255)
    role: Role = "standard"


class AdminUserPatch(BaseModel):
    """Editing an account: name, e-mail and role only. Activation, access reset and permissions have their own
    endpoints (and screens)."""

    model_config = ConfigDict(extra="forbid")
    email: EmailStr | None = None
    full_name: str | None = Field(None, min_length=1, max_length=255)
    role: Role | None = None


class ActivationIn(BaseModel):
    is_active: bool
    role: Role | None = None  # approving a self-registered account may set its role at the same time


class SharesIn(BaseModel):
    """Records explicitly shared with a user (replaces the current set)."""

    studies: list[str] = Field(default_factory=list, max_length=2000)
    comparisons: list[str] = Field(default_factory=list, max_length=2000)


class PermissionOverridesIn(BaseModel):
    """Individual differences from the role defaults."""

    grant: list[str] = Field(default_factory=list, max_length=64)
    revoke: list[str] = Field(default_factory=list, max_length=64)


class TemporaryAccess(BaseModel):
    """Returned once when an administrator creates an account or resets access: the temporary password is never
    stored in clear and the user must replace it at first sign-in."""

    user: UserOut
    temporary_password: str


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
    specimen: str = ""
    acquired_on: str
    notes: str
    created_at: datetime
    series: list[SeriesOut]
    warnings: list[str] = []
    # latest analysis of the study (list view): none | queued | running | completed | failed
    analysis_status: str = "none"
    # diagnostic workflow for this study's modality / body part / specimen and whether its models are installed
    diagnosis: dict = {}

    @model_validator(mode="after")
    def _diagnostic_support(self) -> StudyOut:
        from app.pipeline.routing import support

        self.diagnosis = support(self.modality, self.body_part, self.specimen)
        return self


class StudyPatch(BaseModel):
    """User-entered study details only; the source images and their DICOM metadata are never modified."""

    title: str | None = Field(None, min_length=1, max_length=255)
    patient_ref: str | None = Field(None, max_length=64)
    acquired_on: str | None = Field(None, max_length=32)
    notes: str | None = Field(None, max_length=4000)
    body_part: str | None = Field(None, max_length=64)
    specimen: str | None = Field(None, max_length=64)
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
    assessment: str | None = None  # normal | abnormal | indeterminate (Disease Diagnosis outcome)
    positive_findings: list[str] = []  # clinical names of the positive findings (Disease Diagnosis History)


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
    # list views: the study the report belongs to
    study_id: str | None = None
    study_title: str = ""
    modality: str = ""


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
    detail: Detail = "balanced"


class ComparisonOut(ORM):
    id: str
    analysis_ids: list
    detail: str = "balanced"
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
    # list views: the study the summary belongs to
    study_id: str | None = None
    study_title: str = ""
    modality: str = ""


class IngestIn(BaseModel):
    query: str = Field(min_length=2, max_length=300)
    max_results: int = Field(20, ge=1, le=100)
