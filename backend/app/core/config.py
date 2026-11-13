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
    cookie_secure: bool = False
    allowed_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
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
