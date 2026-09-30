"""
app/database.py
───────────────
Database engine, session factory, and table-creation helper.

Usage (in other modules):
    from app.database import get_session

    def my_route(session: Session = Depends(get_session)):
        ...
"""

import os
from pathlib import Path

from sqlmodel import SQLModel, create_engine, Session

from app.config import settings


def _ensure_db_dir() -> None:
    """Create the data/ directory if it doesn't exist (SQLite requirement)."""
    db_url = settings.database_url
    # Extract file path from 'sqlite:///./data/attendance.db'
    if db_url.startswith("sqlite:///"):
        db_path = db_url.replace("sqlite:///", "")
        db_dir = Path(db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)


_ensure_db_dir()

# SQLite-specific: enable WAL for better concurrent read performance
connect_args = (
    {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
)

engine = create_engine(
    settings.database_url,
    connect_args=connect_args,
    echo=(settings.app_env == "development"),  # Log SQL in dev mode
)


def create_db_and_tables() -> None:
    """Create all SQLModel tables. Called once at application startup."""
    SQLModel.metadata.create_all(engine)


def get_session():
    """FastAPI dependency that yields a database session and closes it afterwards."""
    with Session(engine) as session:
        yield session
