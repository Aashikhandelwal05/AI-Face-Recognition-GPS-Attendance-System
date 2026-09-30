"""
tests/conftest.py
──────────────────
Shared Pytest fixtures used across the test suite.

  • `client`   — TestClient wired to an in-memory SQLite database.
  • `api_key`  — The test API key that matches the overridden settings.
  • `fake_embedding` — A deterministic 512-dim float32 vector for mocking.
"""

import json
import os
from typing import Generator
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, SQLModel, create_engine
from sqlmodel.pool import StaticPool

# ── Point settings at a test database BEFORE importing app modules ─────────────
os.environ["DATABASE_URL"] = "sqlite://"         # In-memory SQLite
os.environ["API_KEY"] = "test-api-key"
os.environ["OFFICE_LATITUDE"] = "28.6139"
os.environ["OFFICE_LONGITUDE"] = "77.2090"
os.environ["GEOFENCE_RADIUS_M"] = "100"
os.environ["RECOGNITION_THRESHOLD"] = "0.4"

from app.database import get_session                 # noqa: E402
from app.main import app                             # noqa: E402
from app.models import Employee, FaceEmbedding       # noqa: E402


# ─── In-memory database ───────────────────────────────────────────────────────

@pytest.fixture(name="session", scope="function")
def session_fixture() -> Generator[Session, None, None]:
    """Create a fresh in-memory SQLite DB for each test function."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        yield session


@pytest.fixture(name="client", scope="function")
def client_fixture(session: Session) -> Generator[TestClient, None, None]:
    """TestClient with DB dependency overridden to use the test session."""
    def override_get_session():
        yield session

    app.dependency_overrides[get_session] = override_get_session
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


# ─── Helpers ──────────────────────────────────────────────────────────────────

@pytest.fixture(name="api_key")
def api_key_fixture() -> str:
    return "test-api-key"


@pytest.fixture(name="fake_embedding")
def fake_embedding_fixture() -> np.ndarray:
    """A deterministic normalised 512-dim float32 vector (zero-mean, so similarity to
    other random vectors is near 0 — important for meaningful threshold tests)."""
    rng = np.random.default_rng(seed=42)
    vec = rng.standard_normal(512).astype(np.float32)
    return vec / np.linalg.norm(vec)


@pytest.fixture(name="registered_employee")
def registered_employee_fixture(
    session: Session,
    fake_embedding: np.ndarray,
) -> Employee:
    """Insert a pre-registered employee with one stored embedding."""
    emp = Employee(employee_id="EMP001", name="Alice Smith")
    session.add(emp)
    session.flush()

    fe = FaceEmbedding(
        employee_db_id=emp.id,
        embedding_json=json.dumps(fake_embedding.tolist()),
    )
    session.add(fe)
    session.commit()
    session.refresh(emp)
    return emp
