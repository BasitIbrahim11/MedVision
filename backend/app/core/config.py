"""Central configuration. Every setting is read from environment variables
(prefix ``MEDVISION_``) or a ``.env`` file at the repository root."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEDVISION_", env_file=str(REPO_ROOT / ".env"), extra="ignore"
    )

    env: str = Field("development", description="development | production | test")

    # persistence
    database_url: str = "postgresql+psycopg://medvision:medvision@127.0.0.1:5432/medvision"
    redis_url: str = "redis://127.0.0.1:6379/0"
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "medvision_evidence"  # a separate name isolates a test stack on a shared Qdrant
    data_dir: Path = REPO_ROOT / "data"
    model_dir: Path = REPO_ROOT / "data" / "models"

    # security
    jwt_secret: str = Field("dev-only-change-me-dev-only-change-me", min_length=32)
    access_token_minutes: int = 60 * 8
    storage_key: str = Field(
        "",
        description="base64 32-byte AES-256 key for encrypting stored images. "
        "Generated into data/storage.key on first start when empty (development only).",
    )
    allow_registration: bool = True
    # self-registered accounts stay inactive (no access) until an administrator approves them and picks their role
    registration_requires_approval: bool = True
    cookie_secure: bool = False
    # attempt limits (core/ratelimit.py): failed sign-ins per e-mail address and client, per client, in a window
    login_max_failures: int = 5
    login_account_max_failures: int = 20  # per e-mail address from any client
    login_client_max_failures: int = 30
    login_window_s: int = 15 * 60
    register_client_max: int = 20  # registrations per client address per hour
    # Sign In names the failure ("User Not Registered", "Invalid Password", deactivated account). This tells anyone
    # which e-mail addresses have accounts; the limits below slow automated probing. false = one generic message.
    specific_sign_in_errors: bool = True
    login_unknown_client_max: int = 10  # "User Not Registered" answers per client per window
    login_unknown_global_max: int = 100  # ... and from all clients together (client addresses can be forged)
    allowed_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    frontend_url: str = "http://127.0.0.1:3000"  # health-checked in Settings > System & AI Infrastructure
    max_upload_mb: int = 1024

    # privacy
    retention_days: int = Field(0, description="0 disables automatic deletion of studies")
    keep_study_dates: bool = Field(False, description="keep DICOM StudyDate (a HIPAA identifier)")

    # AI runtime
    device: str = Field("auto", description="auto | cuda | cpu")
    vision_gpu_budget_mb: int = Field(4096, description="VRAM the vision models may hold at once")
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3-vl:8b-instruct"
    llm_num_ctx: int = 12288  # long structured documents (treatment) need evidence + ~3k output tokens
    llm_timeout_s: float = 300.0
    embed_model: str = "bge-small-en-v1.5"

    # evidence sources
    ncbi_email: str = ""
    ncbi_api_key: str = ""

    @property
    def storage_dir(self) -> Path:
        return self.data_dir / "storage"

    @property
    def is_test(self) -> bool:
        return self.env == "test"


@lru_cache
def get_settings() -> Settings:
    return Settings()
