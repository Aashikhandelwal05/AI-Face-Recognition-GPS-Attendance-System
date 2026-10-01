"""
app/services/face_service.py
─────────────────────────────
Business logic for employee face registration and recognition.

Responsibilities:
  • register_employee  — store a new employee and 1–30 face embeddings.
  • recognize_face     — match an image against all stored embeddings.
  • get_employee_info  — retrieve registration metadata for one employee.
  • delete_employee    — remove an employee and all their embeddings.

Duplicate-face prevention (two checks):
  1. Intra-batch check: all images submitted in one registration call must
     belong to the same person (compared against the first image as anchor).
  2. Cross-employee check: no embedding in the new batch may match an
     embedding already stored for a different employee.
"""

import json
import logging
from typing import List

import numpy as np
from sqlmodel import Session, select

from app.ai.face_model import (
    FaceDetectionError,
    compare_embeddings,
    get_face_embedding,
)
from app.config import settings
from app.models import Employee, FaceEmbedding
from app.models.attendance import AttendanceRecord
from app.schemas.face import (
    DeleteResponse,
    EmployeeFaceInfo,
    FaceRecognizeResponse,
    FaceRegisterResponse,
)

logger = logging.getLogger(__name__)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _embedding_to_json(embedding: np.ndarray) -> str:
    """Serialise a NumPy float32 array to a compact JSON string."""
    return json.dumps(embedding.tolist())


def _json_to_embedding(json_str: str) -> np.ndarray:
    """Deserialise a JSON string back to a float32 NumPy array."""
    return np.array(json.loads(json_str), dtype=np.float32)


def _load_all_embeddings(session: Session) -> List[tuple[FaceEmbedding, np.ndarray]]:
    """
    Load every FaceEmbedding row and deserialise its vector.

    Returns:
        List of (FaceEmbedding ORM object, numpy array) pairs.
    """
    rows = session.exec(select(FaceEmbedding)).all()
    return [(row, _json_to_embedding(row.embedding_json)) for row in rows]


# ─── Public API ───────────────────────────────────────────────────────────────


def register_employee(
    employee_id: str,
    name: str,
    image_bytes_list: List[bytes],
    session: Session,
) -> FaceRegisterResponse:
    """
    Register a new employee with 1–30 face images.

    Steps:
      1. Validate image count.
      2. Check employee_id is not already registered.
      3. Extract embedding from each image (raises FaceDetectionError on bad images).
      4. Verify all images belong to the same person (intra-batch check).
      5. Reject any image whose embedding matches an *existing* employee in the DB.
      6. Persist the Employee record and all FaceEmbedding rows.

    Args:
        employee_id:      Business-level unique identifier.
        name:             Full name.
        image_bytes_list: 1–30 raw image byte strings.
        session:          Active SQLModel session.

    Returns:
        FaceRegisterResponse with stored embedding count.

    Raises:
        ValueError:         Duplicate employee_id, wrong image count, or
                            images belonging to different people.
        FaceDetectionError: Any image has zero or multiple faces.
    """
    # ── Validate image count ──────────────────────────────────────────────────
    if not image_bytes_list:
        raise ValueError("At least one image is required.")
    if len(image_bytes_list) > 30:
        raise ValueError("A maximum of 30 images can be provided per registration.")

    # ── Check uniqueness of employee_id ───────────────────────────────────────
    existing = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if existing:
        raise ValueError(
            f"Employee '{employee_id}' is already registered. "
            "To update, delete the employee first and re-register."
        )

    # ── Extract embeddings from all images ────────────────────────────────────
    logger.info("Extracting embeddings from %d image(s) for %s …", len(image_bytes_list), employee_id)
    new_embeddings: List[np.ndarray] = []
    for idx, img_bytes in enumerate(image_bytes_list):
        emb = get_face_embedding(img_bytes)  # raises FaceDetectionError if needed
        new_embeddings.append(emb)
        logger.debug("  Image %d/%d: embedding extracted.", idx + 1, len(image_bytes_list))

    # ── Intra-batch same-person check ─────────────────────────────────────────
    # Every image must belong to the same person. We use the first image as the
    # anchor and compare every subsequent embedding against it using the same
    # cosine-similarity threshold that governs recognition. This happens entirely
    # in memory — no DB writes yet, so failure is automatically atomic.
    if len(new_embeddings) > 1:
        anchor = new_embeddings[0]
        for i, emb in enumerate(new_embeddings[1:], start=2):
            match_idx, score = compare_embeddings(
                query=emb,
                candidates=[anchor],
                threshold=settings.recognition_threshold,
            )
            if match_idx is None:
                raise ValueError(
                    f"Image {i} does not appear to belong to the same person as "
                    f"image 1 (similarity={score:.3f}, "
                    f"threshold={settings.recognition_threshold}). "
                    "All registration images must belong to the same person."
                )
        logger.debug("Intra-batch same-person check passed for %d images.", len(new_embeddings))

    # ── Duplicate-face check against existing employees ───────────────────────
    existing_rows = _load_all_embeddings(session)
    existing_vectors = [vec for _, vec in existing_rows]
    existing_fe_rows = [fe for fe, _ in existing_rows]

    for new_emb in new_embeddings:
        match_idx, score = compare_embeddings(
            query=new_emb,
            candidates=existing_vectors,
            threshold=settings.recognition_threshold,
        )
        if match_idx is not None:
            # Fetch the conflicting employee's business ID
            conflicting_fe = existing_fe_rows[match_idx]
            conflicting_emp = session.get(Employee, conflicting_fe.employee_db_id)
            conflict_id = conflicting_emp.employee_id if conflicting_emp else "unknown"
            raise ValueError(
                f"One of the provided images matches an existing employee "
                f"('{conflict_id}', similarity={score:.3f}). "
                "Each face must belong to exactly one employee."
            )

    # ── Persist employee and embeddings ───────────────────────────────────────
    employee = Employee(employee_id=employee_id, name=name)
    session.add(employee)
    session.flush()  # Populate employee.id without committing

    for emb in new_embeddings:
        fe = FaceEmbedding(
            employee_db_id=employee.id,
            embedding_json=_embedding_to_json(emb),
        )
        session.add(fe)

    session.commit()
    session.refresh(employee)

    logger.info("Registered employee '%s' with %d embedding(s).", employee_id, len(new_embeddings))
    return FaceRegisterResponse(
        message="Employee registered successfully.",
        employee_id=employee_id,
        name=name,
        embeddings_stored=len(new_embeddings),
    )


def recognize_face(
    image_bytes: bytes,
    session: Session,
) -> FaceRecognizeResponse:
    """
    Recognise whose face appears in *image_bytes*.

    Steps:
      1. Extract embedding from the image.
      2. Compare against all stored embeddings.
      3. Return the best match if similarity exceeds the threshold.

    Args:
        image_bytes: Raw bytes of a single-face image.
        session:     Active SQLModel session.

    Returns:
        FaceRecognizeResponse with match details.

    Raises:
        FaceDetectionError: If the image has zero or multiple faces.
    """
    query_emb = get_face_embedding(image_bytes)

    rows = _load_all_embeddings(session)
    if not rows:
        return FaceRecognizeResponse(
            recognized=False,
            message="No employees are registered in the system yet.",
        )

    vectors = [vec for _, vec in rows]
    fe_rows = [fe for fe, _ in rows]

    match_idx, score = compare_embeddings(
        query=query_emb,
        candidates=vectors,
        threshold=settings.recognition_threshold,
    )

    if match_idx is None:
        return FaceRecognizeResponse(
            recognized=False,
            similarity_score=round(score, 4),
            message=f"Face not recognized (best similarity={score:.4f}, threshold={settings.recognition_threshold}).",
        )

    matched_fe = fe_rows[match_idx]
    employee = session.get(Employee, matched_fe.employee_db_id)

    return FaceRecognizeResponse(
        recognized=True,
        employee_id=employee.employee_id,
        name=employee.name,
        similarity_score=round(score, 4),
        message="Face recognized successfully.",
    )


def get_employee_info(employee_id: str, session: Session) -> EmployeeFaceInfo:
    """
    Return registration metadata for one employee.

    Raises:
        ValueError: If the employee is not found.
    """
    employee = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if not employee:
        raise ValueError(f"Employee '{employee_id}' not found.")

    count = len(
        session.exec(
            select(FaceEmbedding).where(FaceEmbedding.employee_db_id == employee.id)
        ).all()
    )

    return EmployeeFaceInfo(
        employee_id=employee.employee_id,
        name=employee.name,
        embeddings_count=count,
        registered_at=employee.created_at,
    )


def delete_employee(employee_id: str, session: Session) -> DeleteResponse:
    """
    Delete an employee and ALL their associated data:
      • face_embeddings rows
      • attendance records

    Children must be deleted explicitly before the parent Employee row
    because the FK columns are NOT NULL (no SET NULL cascade is possible)
    and SQLite does not support ON DELETE CASCADE by default.

    Raises:
        ValueError: If the employee is not found.
    """
    employee = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if not employee:
        raise ValueError(f"Employee '{employee_id}' not found.")

    # ── Delete face embeddings ────────────────────────────────────────────────
    embeddings = session.exec(
        select(FaceEmbedding).where(FaceEmbedding.employee_db_id == employee.id)
    ).all()
    deleted_count = len(embeddings)
    for fe in embeddings:
        session.delete(fe)

    # ── Delete attendance records ─────────────────────────────────────────────
    attendance_records = session.exec(
        select(AttendanceRecord).where(AttendanceRecord.employee_id == employee.id)
    ).all()
    deleted_attendance = len(attendance_records)
    for record in attendance_records:
        session.delete(record)

    # ── Delete the employee row itself ────────────────────────────────────────
    session.delete(employee)
    session.commit()

    logger.info(
        "Deleted employee '%s': %d embedding(s), %d attendance record(s).",
        employee_id, deleted_count, deleted_attendance,
    )
    return DeleteResponse(
        message=f"Employee '{employee_id}' and all associated data deleted.",
        employee_id=employee_id,
        embeddings_deleted=deleted_count,
    )
