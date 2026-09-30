"""
app/config.py
─────────────
Central configuration loaded from environment variables (or a .env file).
All other modules import `settings` from here — never read os.environ directly.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings resolved from environment variables / .env file."""

    # ── Office Location ───────────────────────────────────────────────────────
    office_latitude: float = 28.6139   # degrees
    office_longitude: float = 77.2090  # degrees

    # ── Geofence ──────────────────────────────────────────────────────────────
    geofence_radius_m: float = 100.0   # metres

    # ── Face Recognition ──────────────────────────────────────────────────────
    recognition_threshold: float = 0.4  # cosine-similarity lower bound

    # ── Security ──────────────────────────────────────────────────────────────
    api_key: str = "change_me_to_a_secure_random_string"

    # ── Database ──────────────────────────────────────────────────────────────
    database_url: str = "sqlite:///./data/attendance.db"

    # ── App ───────────────────────────────────────────────────────────────────
    app_env: str = "development"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (loaded once at startup)."""
    return Settings()


# Module-level convenience alias so callers can do:
#   from app.config import settings
settings: Settings = get_settings()
