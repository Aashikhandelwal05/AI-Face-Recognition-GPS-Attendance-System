"""
tests/test_attendance_api.py
─────────────────────────────
Integration tests for POST /api/v1/attendance/mark.

Face recognition and location service are mocked so tests run without a
real model or GPS signal.
"""

import io
import json
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _make_fake_image() -> bytes:
    """Minimal valid JPEG bytes (1×1 grey pixel)."""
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


def _fake_embedding() -> np.ndarray:
    rng = np.random.default_rng(seed=42)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


# ─── Attendance tests ─────────────────────────────────────────────────────────


class TestMarkAttendance:

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_mark_success(self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding):
        """Both checks pass → status=success."""
        mock_emb.return_value = fake_embedding        # recognized
        mock_geo.return_value = (True, 45.0)          # inside geofence

        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "28.6139", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["employee_id"] == "EMP001"
        assert body["distance_m"] == pytest.approx(45.0)

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_mark_failed_location(self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding):
        """Face recognized but outside geofence → status=failed_location."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (False, 250.0)        # outside

        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "28.6200", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "failed_location"
        assert body["failure_reason"] is not None

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_mark_failed_face(self, mock_geo, mock_emb, client, api_key, registered_employee):
        """Unrecognized face + inside geofence → status=failed_face."""
        # Return an embedding that won't match the stored one
        rng = np.random.default_rng(seed=999)
        unrelated = rng.random(512).astype(np.float32)
        mock_emb.return_value = unrelated / np.linalg.norm(unrelated)
        mock_geo.return_value = (True, 30.0)

        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "28.6139", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "failed_face"

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_mark_failed_both(self, mock_geo, mock_emb, client, api_key, registered_employee):
        """Neither check passes → status=failed_both."""
        rng = np.random.default_rng(seed=999)
        unrelated = rng.random(512).astype(np.float32)
        mock_emb.return_value = unrelated / np.linalg.norm(unrelated)
        mock_geo.return_value = (False, 500.0)

        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "28.7000", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "failed_both"

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_mark_already_marked_today(self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding):
        """Second successful mark attempt on the same day → status=already_marked."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 10.0)

        img = _make_fake_image()
        params = {
            "data": {"employee_id": "EMP001", "latitude": "28.6139", "longitude": "77.2090"},
            "files": [("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
            "headers": _headers(api_key),
        }
        # First attempt: should succeed
        resp1 = client.post("/api/v1/attendance/mark", **params)
        assert resp1.json()["status"] == "success"

        # Second attempt same day: should be rejected
        params["files"] = [("image", ("selfie2.jpg", io.BytesIO(_make_fake_image()), "image/jpeg"))]
        mock_emb.return_value = fake_embedding  # reset mock (read consumed)
        resp2 = client.post("/api/v1/attendance/mark", **params)
        assert resp2.json()["status"] == "already_marked"

    def test_mark_unregistered_employee_returns_404(self, client, api_key):
        """Submitting for an unknown employee_id must return 404."""
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "UNKNOWN", "latitude": "28.6139", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 404

    def test_mark_no_api_key_returns_401(self, client):
        """Missing API key must return 401 Unauthorized."""
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            data={"employee_id": "EMP001", "latitude": "28.6139", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 401

    def test_mark_invalid_latitude_returns_422(self, client, api_key):
        """Latitude out of valid range must be rejected by FastAPI validation."""
        img = _make_fake_image()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "999", "longitude": "77.2090"},
            files=[("image", ("selfie.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422


class TestHealthCheck:

    def test_health_returns_ok(self, client):
        """GET /health must return 200 without any authentication."""
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
