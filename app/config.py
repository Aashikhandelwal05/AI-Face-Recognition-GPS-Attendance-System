from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Office location
    office_latitude: float = 28.6139
    office_longitude: float = 77.2090

    # Geofence
    geofence_radius_m: float = 100.0

    # Face recognition
    recognition_threshold: float = 0.4  # cosine similarity lower bound

    # Auth
    api_key: str = "change_me_to_a_secure_random_string"

    # Database
    database_url: str = "sqlite:///./data/attendance.db"

    # App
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
    return Settings()


settings: Settings = get_settings()
