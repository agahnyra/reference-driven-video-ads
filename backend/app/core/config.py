"""Environment configuration (secrets come from .env via docker compose)."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Env(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    database_url: str = "postgresql+psycopg://mis492:mis492@localhost:5433/mis492"
    test_database_url: str = ""
    redis_url: str = "redis://localhost:6379/0"
    storage_root: Path = Path("storage")
    config_root: Path = Path("config")
    docs_root: Path = Path("docs")

    jwt_secret: str = "dev-only-secret"
    jwt_expire_hours: int = 12
    token_encryption_key: str = ""

    admin_email: str = ""
    admin_password: str = ""

    anthropic_api_key: str = ""
    glm_api_key: str = ""
    gemini_api_key: str = ""
    fal_key: str = ""  # Fal.AI music generation and voiceover (app.core.fal)
    run_live_llm: bool = False

    # F5 audio libraries / TTS (optional; features stay disabled without keys)
    elevenlabs_api_key: str = ""
    freesound_api_key: str = ""
    openverse_client_id: str = ""
    openverse_client_secret: str = ""


@lru_cache
def get_env() -> Env:
    return Env()
