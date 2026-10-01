"""
tests/test_face_api.py
───────────────────────
Integration tests for face registration, recognition, info, and deletion endpoints.

The InsightFace model is mocked so tests run without a GPU or internet connection.
The database uses an in-memory SQLite fixture from conftest.py.
"""

import json
import io
from datetime import date, datetime, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _make_fake_image() -> bytes:
    """Return a minimal valid PNG (1×1 white pixel)."""
    import struct, zlib
    def chunk(name: bytes, data: bytes) -> bytes:
        c = name + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    png += chunk(b"IEND", b"")
    return png


def _headers(api_key: str) -> dict:
    return {"X-API-Key": api_key}


def _fake_embedding_a() -> np.ndarray:
    rng = np.random.default_rng(seed=10)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


def _fake_embedding_b() -> np.ndarray:
    """Deliberately different from embedding_a — near-orthogonal."""
    rng = np.random.default_rng(seed=999)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


# ─── Test: POST /face/register ────────────────────────────────────────────────


class TestFaceRegister:

    @patch("app.services.face_service.get_face_embedding")
    def test_register_success_single_image(self, mock_emb, client, api_key):
        """Registering a new employee with one image returns 201."""
        mock_emb.return_value = _fake_embedding_a()
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("photo.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["employee_id"] == "EMP001"
        assert body["embeddings_stored"] == 1

    @patch("app.services.face_service.get_face_embedding")
    def test_register_success_multiple_images(self, mock_emb, client, api_key):
        """Registering with 3 images stores 3 embeddings."""
        # Each image must return a distinct-enough embedding to pass dup check
        mock_emb.return_value = _fake_embedding_a()  # same employee — ok
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[
                ("images", ("p1.jpg", io.BytesIO(img), "image/jpeg")),
                ("images", ("p2.jpg", io.BytesIO(img), "image/jpeg")),
                ("images", ("p3.jpg", io.BytesIO(img), "image/jpeg")),
            ],
        )
        assert resp.status_code == 201
        assert resp.json()["embeddings_stored"] == 3

    @patch("app.services.face_service.get_face_embedding")
    def test_register_duplicate_employee_id_returns_409(self, mock_emb, client, api_key, registered_employee):
        """Re-registering an existing employee_id returns 409 Conflict."""
        mock_emb.return_value = _fake_embedding_b()
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice Duplicate"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 409

    @patch("app.services.face_service.get_face_embedding")
    def test_register_duplicate_face_returns_409(self, mock_emb, client, api_key, registered_employee, fake_embedding):
        """
        Registering a NEW employee whose face matches an existing employee
        must return 409.
        """
        # Return the same embedding as the fixture employee → should be rejected
        mock_emb.return_value = fake_embedding
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP002", "name": "Bob (duplicate face)"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 409
        assert "matches an existing employee" in resp.json()["detail"]

    def test_register_no_api_key_returns_401(self, client):
        """Missing API key must return 401 Unauthorized."""
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/register",
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 401

    @patch("app.services.face_service.get_face_embedding")
    def test_register_no_face_detected_returns_422(self, mock_emb, client, api_key):
        """If the model finds no face, the endpoint returns 422."""
        from app.ai.face_model import FaceDetectionError
        mock_emb.side_effect = FaceDetectionError("No face detected.")
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422

    def test_register_unsupported_file_type_returns_415(self, client, api_key):
        """Uploading a PDF should be rejected with 415."""
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("file.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        )
        assert resp.status_code == 415


# ─── Test: POST /face/recognize ───────────────────────────────────────────────


class TestFaceRecognize:

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_known_face(self, mock_emb, client, api_key, registered_employee, fake_embedding):
        """A known face should return recognized=True and the correct employee."""
        mock_emb.return_value = fake_embedding  # Same as stored in fixture
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["recognized"] is True
        assert body["employee_id"] == "EMP001"
        assert body["similarity_score"] is not None

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_unknown_face(self, mock_emb, client, api_key, registered_employee):
        """A face with very low similarity should return recognized=False."""
        mock_emb.return_value = _fake_embedding_b()  # Different embedding
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["recognized"] is False

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_no_employees_returns_not_recognized(self, mock_emb, client, api_key):
        """With an empty DB, recognize should return recognized=False (not an error)."""
        mock_emb.return_value = _fake_embedding_a()
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        assert resp.json()["recognized"] is False


# ─── Test: GET /face/{employee_id} ────────────────────────────────────────────


class TestGetEmployeeInfo:

    def test_get_existing_employee(self, client, api_key, registered_employee):
        resp = client.get("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp.status_code == 200
        body = resp.json()
        assert body["employee_id"] == "EMP001"
        assert body["name"] == "Alice Smith"
        assert body["embeddings_count"] == 1

    def test_get_nonexistent_employee_returns_404(self, client, api_key):
        resp = client.get("/api/v1/face/DOESNOTEXIST", headers=_headers(api_key))
        assert resp.status_code == 404


# ─── Test: DELETE /face/{employee_id} ─────────────────────────────────────────


class TestDeleteEmployee:

    def test_delete_existing_employee(self, client, api_key, registered_employee, session):
        resp = client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp.status_code == 200
        body = resp.json()
        assert body["embeddings_deleted"] == 1

        # Verify the employee is gone
        resp2 = client.get("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp2.status_code == 404

    def test_delete_nonexistent_employee_returns_404(self, client, api_key):
        resp = client.delete("/api/v1/face/GHOST", headers=_headers(api_key))
        assert resp.status_code == 404

    def test_delete_twice_returns_404_on_second_attempt(self, client, api_key, registered_employee):
        """Deleting the same employee_id twice must return 404 the second time, not 500."""
        resp1 = client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp1.status_code == 200

        resp2 = client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp2.status_code == 404
        assert "not found" in resp2.json()["detail"].lower()

    def test_delete_employee_with_attendance_records_succeeds(
        self, client, api_key, registered_employee, session
    ):
        """
        Deleting an employee who has existing attendance records must not raise
        a 500 IntegrityError.  The attendance rows must be removed together with
        the employee row in a single atomic operation.

        Regression test for: DELETE /api/v1/face/{employee_id} crashing with
        sqlalchemy.exc.IntegrityError (NOT NULL constraint failed: attendance.employee_id)
        when the employee has related attendance rows.
        """
        from app.models.attendance import AttendanceRecord, AttendanceStatus

        # Seed one attendance record for the registered employee
        record = AttendanceRecord(
            employee_id=registered_employee.id,
            date=date.today(),
            timestamp=datetime.now(timezone.utc),
            latitude=28.6139,
            longitude=77.2090,
            distance_m=42.0,
            face_score=0.95,
            status=AttendanceStatus.SUCCESS,
        )
        session.add(record)
        session.commit()

        # Delete should succeed (200) despite the attendance record
        resp = client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp.status_code == 200, (
            f"Expected 200 but got {resp.status_code}: {resp.json()}"
        )
        body = resp.json()
        assert body["employee_id"] == "EMP001"
        assert body["embeddings_deleted"] == 1

        # Employee must be gone
        resp2 = client.get("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp2.status_code == 404

        # Attendance record must also be gone (no orphans left behind)
        from sqlmodel import select
        from app.models.attendance import AttendanceRecord as AR
        remaining = session.exec(
            select(AR).where(AR.employee_id == registered_employee.id)
        ).all()
        assert remaining == [], "Attendance records were not deleted with the employee"
