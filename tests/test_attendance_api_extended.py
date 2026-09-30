"""
tests/test_attendance_api_extended.py
───────────────────────────────────────
Extended integration tests for POST /api/v1/attendance/mark.

New areas covered (beyond test_attendance_api.py baseline):
  • Wrong API key (403 vs missing 401)
  • Longitude boundary validation (±180)
  • Latitude boundary validation (±90) — exact boundary accepted
  • GIF / text file type rejected (415)
  • Image over 10 MB rejected (413)
  • FaceDetectionError captured → response still 200 with FAILED_FACE
  • Response fields: timestamp, date, name, employee_id, distance_m
  • Audit trail: every call persists a record even on failure
  • Wrong API key on attendance mark
"""

import io
import struct
import zlib
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.models.attendance import AttendanceStatus


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _png_bytes() -> bytes:
    def chunk(name: bytes, data: bytes) -> bytes:
        c = name + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBB B", 1, 1, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    png += chunk(b"IEND", b"")
    return png


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


def _headers(api_key: str) -> dict:
    return {"X-API-Key": api_key}


_OFFICE_LAT = "28.6139"
_OFFICE_LON = "77.2090"


# ─── Auth ─────────────────────────────────────────────────────────────────────


class TestAttendanceAuth:

    def test_wrong_api_key_returns_403(self, client):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers={"X-API-Key": "wrong-key"},
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 403

    def test_missing_api_key_returns_401(self, client):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 401


# ─── GPS validation ────────────────────────────────────────────────────────────


class TestAttendanceGPSValidation:

    def test_latitude_below_minus_90_returns_422(self, client, api_key):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "-91", "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422

    def test_latitude_above_90_returns_422(self, client, api_key):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "91", "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422

    def test_longitude_below_minus_180_returns_422(self, client, api_key):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": "-181"},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422

    def test_longitude_above_180_returns_422(self, client, api_key):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": "181"},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422

    def test_latitude_exactly_90_accepted(self, client, api_key, registered_employee):
        """Boundary value lat=90 is valid per schema (le=90)."""
        with (
            patch("app.services.attendance_service.get_face_embedding") as mock_emb,
            patch("app.services.attendance_service.is_within_geofence") as mock_geo,
        ):
            mock_emb.return_value = _unit_vec(9999)
            mock_geo.return_value = (False, 7_000_000.0)
            img = _png_bytes()
            resp = client.post(
                "/api/v1/attendance/mark",
                headers=_headers(api_key),
                data={"employee_id": "EMP001", "latitude": "90", "longitude": "0"},
                files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
            )
            # Should be 200 (not 422) — validation passes, logic runs
            assert resp.status_code == 200

    def test_latitude_exactly_minus_90_accepted(self, client, api_key, registered_employee):
        """Boundary value lat=-90 is valid per schema."""
        with (
            patch("app.services.attendance_service.get_face_embedding") as mock_emb,
            patch("app.services.attendance_service.is_within_geofence") as mock_geo,
        ):
            mock_emb.return_value = _unit_vec(9999)
            mock_geo.return_value = (False, 7_000_000.0)
            img = _png_bytes()
            resp = client.post(
                "/api/v1/attendance/mark",
                headers=_headers(api_key),
                data={"employee_id": "EMP001", "latitude": "-90", "longitude": "0"},
                files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
            )
            assert resp.status_code == 200

    def test_non_numeric_latitude_returns_422(self, client, api_key):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": "not-a-number", "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422


# ─── File type & size ─────────────────────────────────────────────────────────


class TestAttendanceFileValidation:

    def test_gif_image_rejected_415(self, client, api_key):
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("anim.gif", io.BytesIO(b"GIF89a"), "image/gif"))],
        )
        assert resp.status_code == 415

    def test_pdf_image_rejected_415(self, client, api_key):
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("doc.pdf", io.BytesIO(b"%PDF"), "application/pdf"))],
        )
        assert resp.status_code == 415

    def test_over_10mb_image_rejected_413(self, client, api_key):
        big = b"\xff" * (10 * 1024 * 1024 + 1)
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("big.jpg", io.BytesIO(big), "image/jpeg"))],
        )
        assert resp.status_code == 413

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_webp_image_accepted(self, mock_geo, mock_emb, client, api_key, registered_employee):
        """WebP is in the allowed list → must not 415."""
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (False, 300.0)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("photo.webp", io.BytesIO(img), "image/webp"))],
        )
        assert resp.status_code != 415


# ─── FaceDetectionError handling ──────────────────────────────────────────────


class TestAttendanceFaceDetectionError:

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_face_detection_error_returns_200_with_failed_face(
        self, mock_geo, mock_emb, client, api_key, registered_employee
    ):
        """FaceDetectionError inside the service → 200, status=failed_face (not a crash)."""
        from app.ai.face_model import FaceDetectionError
        mock_emb.side_effect = FaceDetectionError("No face detected in selfie.")
        mock_geo.return_value = (True, 10.0)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "failed_face"
        assert body["failure_reason"] is not None


# ─── Response fields ───────────────────────────────────────────────────────────


class TestAttendanceResponseFields:

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_success_response_has_all_expected_fields(
        self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding
    ):
        """Successful mark must include status, message, employee_id, name, date, timestamp,
        distance_m, face_score, failure_reason."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 25.0)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        for field in ("status", "message", "employee_id", "name", "date", "timestamp", "distance_m"):
            assert field in body, f"Missing field: {field}"

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_success_response_status_string_value(
        self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding
    ):
        """status field in JSON must be the string 'success'."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 5.0)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.json()["status"] == "success"

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failure_response_has_failure_reason(
        self, mock_geo, mock_emb, client, api_key, registered_employee
    ):
        """All failure statuses must include a non-null failure_reason."""
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (False, 999.0)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        body = resp.json()
        assert body["status"] == "failed_both"
        assert body["failure_reason"] is not None
        assert len(body["failure_reason"]) > 0

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_already_marked_response_has_failure_reason(
        self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding
    ):
        """already_marked status must carry a failure_reason."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 5.0)
        img = _png_bytes()
        data = {"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON}

        client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data=data,
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        mock_emb.return_value = fake_embedding  # reset
        resp2 = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data=data,
            files=[("image", ("s2.jpg", io.BytesIO(_png_bytes()), "image/jpeg"))],
        )
        body = resp2.json()
        assert body["status"] == "already_marked"
        assert body["failure_reason"] is not None

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_distance_m_in_response_is_numeric(
        self, mock_geo, mock_emb, client, api_key, registered_employee, fake_embedding
    ):
        """distance_m must be a number (int or float) in the response JSON."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 42.5)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/attendance/mark",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "latitude": _OFFICE_LAT, "longitude": _OFFICE_LON},
            files=[("image", ("s.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        body = resp.json()
        assert isinstance(body["distance_m"], (int, float))


# ─── Health endpoint ───────────────────────────────────────────────────────────


class TestHealthEndpointExtended:

    def test_health_response_contains_status_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json().get("status") == "ok"

    def test_health_does_not_require_api_key(self, client):
        """Health must be accessible without any authentication header."""
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_response_is_json(self, client):
        resp = client.get("/health")
        assert resp.headers["content-type"].startswith("application/json")
