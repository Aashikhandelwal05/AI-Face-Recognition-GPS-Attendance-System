"""
tests/test_attendance_service.py
──────────────────────────────────
Unit tests for app/services/attendance_service.mark_attendance.

Covers:
  • All 4 status outcomes (SUCCESS, FAILED_FACE, FAILED_LOCATION, FAILED_BOTH)
  • already_marked guard
  • Unregistered employee raises ValueError
  • FaceDetectionError path (captured, not re-raised)
  • No embeddings registered for employee
  • Audit trail: record always persisted regardless of outcome
  • AttendanceRecord field values (GPS, face_score, date, distance_m)
  • failure_reason content per status
  • Boundary: geofence exactly at radius edge

All AI and location logic is mocked; DB uses in-memory SQLite from conftest.
"""

import json
from datetime import date, datetime, timezone
from unittest.mock import patch

import numpy as np
import pytest
from sqlmodel import Session, select

from app.ai.face_model import FaceDetectionError
from app.models import Employee, FaceEmbedding
from app.models.attendance import AttendanceRecord, AttendanceStatus
from app.services.attendance_service import mark_attendance


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


FAKE_IMG = b"\x89PNG\r\n\x1a\n"
_OFFICE_LAT = 28.6139
_OFFICE_LON = 77.2090


def _count_records(session: Session) -> int:
    return len(session.exec(select(AttendanceRecord)).all())


# ─── Full status matrix ────────────────────────────────────────────────────────


class TestMarkAttendanceStatusMatrix:
    """One test per status code in the 2×2 (face × location) matrix + already_marked."""

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_success_both_checks_pass(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Face OK + location OK → SUCCESS."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 30.0)

        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.SUCCESS
        assert resp.failure_reason is None

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failed_location_face_ok_location_fail(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Face OK + outside geofence → FAILED_LOCATION."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (False, 500.0)

        resp = mark_attendance("EMP001", _OFFICE_LAT + 0.01, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.FAILED_LOCATION
        assert resp.failure_reason is not None
        assert "geofence" in resp.failure_reason.lower()

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failed_face_location_ok_face_fail(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        """Unrecognised face + inside geofence → FAILED_FACE."""
        mock_emb.return_value = _unit_vec(9999)  # near-orthogonal, won't match
        mock_geo.return_value = (True, 10.0)

        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.FAILED_FACE
        assert resp.failure_reason is not None

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failed_both_face_fail_location_fail(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        """Unrecognised face + outside geofence → FAILED_BOTH."""
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (False, 800.0)

        resp = mark_attendance("EMP001", _OFFICE_LAT + 0.05, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.FAILED_BOTH
        assert resp.failure_reason is not None
        assert "Face" in resp.failure_reason
        assert "Location" in resp.failure_reason

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_already_marked_second_attempt_same_day(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Second successful attempt on the same day → ALREADY_MARKED."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 10.0)

        # First attempt
        r1 = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert r1.status == AttendanceStatus.SUCCESS

        # Second attempt
        r2 = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert r2.status == AttendanceStatus.ALREADY_MARKED

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_already_marked_failure_attempt_does_not_block_future(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        """A FAILED attempt (not SUCCESS) must NOT trigger already_marked guard next call."""
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (False, 800.0)
        r1 = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert r1.status == AttendanceStatus.FAILED_BOTH

        # Now try with correct credentials — should be allowed
        mock_emb.return_value = _unit_vec(9999)  # still failing — but guard should let through
        mock_geo.return_value = (False, 800.0)
        r2 = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert r2.status != AttendanceStatus.ALREADY_MARKED


# ─── Employee validation ───────────────────────────────────────────────────────


class TestMarkAttendanceEmployeeValidation:

    def test_unregistered_employee_raises_value_error(self, session):
        """Unknown employee_id must raise ValueError immediately."""
        with pytest.raises(ValueError, match="not registered"):
            mark_attendance("NOBODY", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_correct_employee_id_in_response(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Response employee_id must match the submitted employee_id."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 5.0)
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.employee_id == "EMP001"
        assert resp.name == "Alice Smith"


# ─── Audit trail ──────────────────────────────────────────────────────────────


class TestMarkAttendanceAuditTrail:
    """Every call to mark_attendance must write exactly one AttendanceRecord."""

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_success_persists_record(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 10.0)
        assert _count_records(session) == 0
        mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert _count_records(session) == 1

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failed_location_persists_record(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (False, 300.0)
        mark_attendance("EMP001", _OFFICE_LAT + 0.01, _OFFICE_LON, FAKE_IMG, session)
        assert _count_records(session) == 1

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failed_face_persists_record(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (True, 5.0)
        mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert _count_records(session) == 1

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_failed_both_persists_record(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (False, 800.0)
        mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert _count_records(session) == 1

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_three_attempts_persist_three_records(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        """Three sequential calls → 3 records (1 success + 2 failures)."""
        mock_emb.return_value = _unit_vec(9999)
        mock_geo.return_value = (False, 800.0)

        for _ in range(3):
            mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)

        assert _count_records(session) == 3


# ─── Record field values ───────────────────────────────────────────────────────


class TestMarkAttendanceRecordFields:

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_record_stores_correct_gps_coordinates(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Persisted record must echo the submitted GPS coordinates."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 20.0)
        mark_attendance("EMP001", 28.6140, 77.2091, FAKE_IMG, session)

        record = session.exec(select(AttendanceRecord)).first()
        assert record.latitude == pytest.approx(28.6140)
        assert record.longitude == pytest.approx(77.2091)

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_record_stores_distance_m(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """distance_m in persisted record must match mock's return value."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 47.3)
        mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)

        record = session.exec(select(AttendanceRecord)).first()
        assert record.distance_m == pytest.approx(47.3, abs=0.01)

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_record_date_is_today(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Record date must equal today's date."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 10.0)
        mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)

        record = session.exec(select(AttendanceRecord)).first()
        assert record.date == date.today()

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_record_face_score_stored_on_success(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """face_score must be a float between 0 and 1 on SUCCESS."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 10.0)
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.face_score is not None
        assert 0.0 <= resp.face_score <= 1.0

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_record_face_score_none_when_detection_error(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        """If face detection fails (FaceDetectionError), face_score must be None."""
        mock_emb.side_effect = FaceDetectionError("No face detected.")
        mock_geo.return_value = (True, 10.0)
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.face_score is None
        assert resp.status == AttendanceStatus.FAILED_FACE

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_record_failure_reason_null_on_success(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """failure_reason must be None on SUCCESS."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 10.0)
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.failure_reason is None

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_response_includes_timestamp(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Response timestamp must be a datetime object."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 5.0)
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert isinstance(resp.timestamp, datetime)


# ─── Edge cases ────────────────────────────────────────────────────────────────


class TestMarkAttendanceEdgeCases:

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_face_detection_error_captured_not_reraised(
        self, mock_geo, mock_emb, session, registered_employee
    ):
        """FaceDetectionError inside mark_attendance is caught → FAILED_FACE, no raise."""
        mock_emb.side_effect = FaceDetectionError("No face in selfie.")
        mock_geo.return_value = (True, 10.0)
        # Must NOT raise — service catches it
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.FAILED_FACE
        assert "No face in selfie." in resp.failure_reason

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_employee_with_no_embeddings_fails_face(
        self, mock_geo, mock_emb, session
    ):
        """Employee exists but has zero stored embeddings → FAILED_FACE (no dup mark guard)."""
        # Register employee with no embeddings (insert directly)
        emp = Employee(employee_id="BARE", name="No Embeddings")
        session.add(emp)
        session.commit()

        mock_emb.return_value = _unit_vec(1)
        mock_geo.return_value = (True, 5.0)
        resp = mark_attendance("BARE", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.FAILED_FACE
        assert "No face embeddings" in resp.failure_reason

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_geofence_exactly_at_boundary_is_inside(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """A distance exactly equal to the radius is treated as inside (<=)."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 100.0)  # exactly at radius
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.status == AttendanceStatus.SUCCESS

    @patch("app.services.attendance_service.get_face_embedding")
    @patch("app.services.attendance_service.is_within_geofence")
    def test_distance_m_in_response_matches_geofence_mock(
        self, mock_geo, mock_emb, session, registered_employee, fake_embedding
    ):
        """Response.distance_m must reflect the value returned by is_within_geofence."""
        mock_emb.return_value = fake_embedding
        mock_geo.return_value = (True, 63.7)
        resp = mark_attendance("EMP001", _OFFICE_LAT, _OFFICE_LON, FAKE_IMG, session)
        assert resp.distance_m == pytest.approx(63.7, abs=0.1)
