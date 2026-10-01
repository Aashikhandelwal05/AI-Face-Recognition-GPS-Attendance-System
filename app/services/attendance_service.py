import json
import logging
from datetime import date, datetime, timezone

import numpy as np
from sqlmodel import Session, select

from app.ai.face_model import FaceDetectionError, compare_embeddings, get_face_embedding
from app.config import settings
from app.models import Employee, FaceEmbedding
from app.models.attendance import AttendanceRecord, AttendanceStatus
from app.schemas.attendance import AttendanceMarkResponse
from app.services.location_service import is_within_geofence

logger = logging.getLogger(__name__)


def _json_to_embedding(json_str: str) -> np.ndarray:
    return np.array(json.loads(json_str), dtype=np.float32)


def mark_attendance(
    employee_id: str,
    latitude: float,
    longitude: float,
    image_bytes: bytes,
    session: Session,
) -> AttendanceMarkResponse:
    employee = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if not employee:
        raise ValueError(f"Employee '{employee_id}' is not registered.")

    today = date.today()

    # Reject if already successfully marked today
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
            failure_reason="Already recorded for today.",
        )

    within_geofence, distance_m = is_within_geofence(latitude, longitude)
    location_ok = within_geofence
    location_failure: str | None = (
        f"Outside geofence: {distance_m:.1f} m from office (allowed: {settings.geofence_radius_m} m)."
        if not location_ok else None
    )

    face_ok = False
    face_score: float | None = None
    face_failure: str | None = None

    try:
        query_emb = get_face_embedding(image_bytes)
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
                    f"Face not recognized (score={score:.4f}, "
                    f"threshold={settings.recognition_threshold})."
                )

    except FaceDetectionError as exc:
        face_failure = str(exc)
    except Exception as exc:
        logger.exception("Unexpected error during face recognition.")
        face_failure = f"Face recognition error: {exc}"

    if face_ok and location_ok:
        status = AttendanceStatus.SUCCESS
        failure_reason = None
        message = "Attendance marked successfully."
    elif face_ok:
        status = AttendanceStatus.FAILED_LOCATION
        failure_reason = location_failure
        message = "Location check failed."
    elif location_ok:
        status = AttendanceStatus.FAILED_FACE
        failure_reason = face_failure
        message = "Face recognition failed."
    else:
        status = AttendanceStatus.FAILED_BOTH
        failure_reason = f"Face: {face_failure} | Location: {location_failure}"
        message = "Both face and location checks failed."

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
        "Attendance for '%s': %s, dist=%.1f m, face_score=%s",
        employee_id, status.value, distance_m, face_score,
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
