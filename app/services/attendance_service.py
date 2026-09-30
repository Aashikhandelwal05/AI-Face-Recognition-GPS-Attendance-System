"""
app/services/attendance_service.py
────────────────────────────────────
Business logic for marking employee attendance.

A single mark-attendance call:
  1. Verifies the employee is registered.
  2. Checks the employee hasn't already marked attendance today.
  3. Runs face recognition on the submitted image.
  4. Runs geofence check on the submitted GPS coordinates.
  5. Writes an AttendanceRecord regardless of outcome (audit trail).
  6. Returns a structured response.

Both checks must pass for status=SUCCESS. Partial failures are stored
with a descriptive failure_reason so admins can investigate.
"""

import logging
from datetime import date, datetime, timezone

from sqlmodel import Session, select

from app.ai.face_model import FaceDetectionError, get_face_embedding, compare_embeddings
from app.config import settings
from app.models import Employee, FaceEmbedding
from app.models.attendance import AttendanceRecord, AttendanceStatus
from app.schemas.attendance import AttendanceMarkResponse
from app.services.location_service import is_within_geofence

import json
import numpy as np

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _json_to_embedding(json_str: str) -> np.ndarray:
    return np.array(json.loads(json_str), dtype=np.float32)


# ─── Public API ───────────────────────────────────────────────────────────────


def mark_attendance(
    employee_id: str,
    latitude: float,
    longitude: float,
    image_bytes: bytes,
    session: Session,
) -> AttendanceMarkResponse:
    """
    Attempt to mark attendance for *employee_id*.

    Both face recognition and geofence checks are evaluated independently
    so that the failure_reason can describe exactly what went wrong.

    Args:
        employee_id:  Business-level employee identifier.
        latitude:     Employee's reported GPS latitude.
        longitude:    Employee's reported GPS longitude.
        image_bytes:  Raw bytes of the selfie image (single face).
        session:      Active SQLModel session.

    Returns:
        AttendanceMarkResponse with final status and details.

    Raises:
        ValueError: If the employee is not registered.
    """
    # ── 1. Verify employee exists ─────────────────────────────────────────────
    employee = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if not employee:
        raise ValueError(f"Employee '{employee_id}' is not registered.")

    today = date.today()

    # ── 2. Duplicate attendance guard ─────────────────────────────────────────
    existing_today = session.exec(
        select(AttendanceRecord).where(
            AttendanceRecord.employee_id == employee.id,
            AttendanceRecord.date == today,
            AttendanceRecord.status == AttendanceStatus.SUCCESS,
        )
    ).first()
    if existing_today:
        return AttendanceMarkResponse(
            status=AttendanceStatus.ALREADY_MARKED,
            message="Attendance already marked for today.",
            employee_id=employee_id,
            name=employee.name,
            date=today,
            timestamp=existing_today.timestamp,
            failure_reason="Attendance already successfully recorded for this employee today.",
        )

    # ── 3. Geofence check ────────────────────────────────────────────────────
    within_geofence, distance_m = is_within_geofence(latitude, longitude)
    location_ok = within_geofence
    location_failure: str | None = None
    if not location_ok:
        location_failure = (
            f"Outside geofence: {distance_m:.1f} m from office "
            f"(allowed: {settings.geofence_radius_m} m)."
        )

    # ── 4. Face recognition ───────────────────────────────────────────────────
    face_ok = False
    face_score: float | None = None
    face_failure: str | None = None

    try:
        query_emb = get_face_embedding(image_bytes)

        # Load all embeddings for this employee only (faster + no cross-employee risk)
        fe_rows = session.exec(
            select(FaceEmbedding).where(FaceEmbedding.employee_db_id == employee.id)
        ).all()

        if not fe_rows:
            face_failure = "No face embeddings registered for this employee."
        else:
            stored_vectors = [_json_to_embedding(fe.embedding_json) for fe in fe_rows]
            match_idx, score = compare_embeddings(
                query=query_emb,
                candidates=stored_vectors,
                threshold=settings.recognition_threshold,
            )
            face_score = round(score, 4)
            if match_idx is not None:
                face_ok = True
            else:
                face_failure = (
                    f"Face not recognized (similarity={score:.4f}, "
                    f"threshold={settings.recognition_threshold})."
                )

    except FaceDetectionError as exc:
        face_failure = str(exc)
    except Exception as exc:
        logger.exception("Unexpected error during face recognition.")
        face_failure = f"Face recognition error: {exc}"

    # ── 5. Determine overall status and failure reason ────────────────────────
    if face_ok and location_ok:
        status = AttendanceStatus.SUCCESS
        failure_reason = None
        message = "Attendance marked successfully."
    elif face_ok and not location_ok:
        status = AttendanceStatus.FAILED_LOCATION
        failure_reason = location_failure
        message = "Attendance failed: location check did not pass."
    elif not face_ok and location_ok:
        status = AttendanceStatus.FAILED_FACE
        failure_reason = face_failure
        message = "Attendance failed: face recognition did not pass."
    else:
        status = AttendanceStatus.FAILED_BOTH
        failure_reason = f"Face: {face_failure} | Location: {location_failure}"
        message = "Attendance failed: both face recognition and location checks failed."

    # ── 6. Persist attendance record (always, for audit trail) ────────────────
    record = AttendanceRecord(
        employee_id=employee.id,
        date=today,
        timestamp=datetime.now(timezone.utc),
        latitude=latitude,
        longitude=longitude,
        distance_m=round(distance_m, 2),
        face_score=face_score,
        status=status,
        failure_reason=failure_reason,
    )
    session.add(record)
    session.commit()
    session.refresh(record)

    logger.info(
        "Attendance attempt for '%s': status=%s, distance=%.1f m, face_score=%s",
        employee_id,
        status.value,
        distance_m,
        face_score,
    )

    return AttendanceMarkResponse(
        status=status,
        message=message,
        employee_id=employee_id,
        name=employee.name,
        date=today,
        timestamp=record.timestamp,
        distance_m=record.distance_m,
        face_score=face_score,
        failure_reason=failure_reason,
    )
