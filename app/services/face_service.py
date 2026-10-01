import json
import logging
from typing import List

import numpy as np
from sqlmodel import Session, select

from app.ai.face_model import FaceDetectionError, compare_embeddings, get_face_embedding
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


def _embedding_to_json(embedding: np.ndarray) -> str:
    return json.dumps(embedding.tolist())


def _json_to_embedding(json_str: str) -> np.ndarray:
    return np.array(json.loads(json_str), dtype=np.float32)


def _load_all_embeddings(session: Session) -> List[tuple[FaceEmbedding, np.ndarray]]:
    rows = session.exec(select(FaceEmbedding)).all()
    return [(row, _json_to_embedding(row.embedding_json)) for row in rows]


def register_employee(
    employee_id: str,
    name: str,
    image_bytes_list: List[bytes],
    session: Session,
) -> FaceRegisterResponse:
    if not image_bytes_list:
        raise ValueError("At least one image is required.")
    if len(image_bytes_list) > 30:
        raise ValueError("A maximum of 30 images can be provided per registration.")

    existing = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if existing:
        raise ValueError(
            f"Employee '{employee_id}' is already registered. "
            "Delete the employee first to re-register."
        )

    logger.info("Extracting embeddings from %d image(s) for %s …", len(image_bytes_list), employee_id)
    new_embeddings: List[np.ndarray] = []
    for img_bytes in image_bytes_list:
        new_embeddings.append(get_face_embedding(img_bytes))

    # All images must belong to the same person — compare each against the first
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
                    f"Image {i} doesn't appear to be the same person as image 1 "
                    f"(similarity={score:.3f}, threshold={settings.recognition_threshold})."
                )

    # Reject if any new embedding matches an already-registered employee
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
            conflicting_fe = existing_fe_rows[match_idx]
            conflicting_emp = session.get(Employee, conflicting_fe.employee_db_id)
            conflict_id = conflicting_emp.employee_id if conflicting_emp else "unknown"
            raise ValueError(
                f"One of the provided images matches existing employee '{conflict_id}' "
                f"(similarity={score:.3f}). Each face must belong to one employee only."
            )

    employee = Employee(employee_id=employee_id, name=name)
    session.add(employee)
    session.flush()  # get employee.id before committing

    for emb in new_embeddings:
        session.add(FaceEmbedding(
            employee_db_id=employee.id,
            embedding_json=_embedding_to_json(emb),
        ))

    session.commit()
    session.refresh(employee)

    logger.info("Registered '%s' with %d embedding(s).", employee_id, len(new_embeddings))
    return FaceRegisterResponse(
        message="Employee registered successfully.",
        employee_id=employee_id,
        name=name,
        embeddings_stored=len(new_embeddings),
    )


def recognize_face(image_bytes: bytes, session: Session) -> FaceRecognizeResponse:
    query_emb = get_face_embedding(image_bytes)

    rows = _load_all_embeddings(session)
    if not rows:
        return FaceRecognizeResponse(
            recognized=False,
            message="No employees registered yet.",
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
            message=f"Face not recognized (best score={score:.4f}, threshold={settings.recognition_threshold}).",
        )

    matched_fe = fe_rows[match_idx]
    employee = session.get(Employee, matched_fe.employee_db_id)

    return FaceRecognizeResponse(
        recognized=True,
        employee_id=employee.employee_id,
        name=employee.name,
        similarity_score=round(score, 4),
        message="Face recognized.",
    )


def get_employee_info(employee_id: str, session: Session) -> EmployeeFaceInfo:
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
    employee = session.exec(
        select(Employee).where(Employee.employee_id == employee_id)
    ).first()
    if not employee:
        raise ValueError(f"Employee '{employee_id}' not found.")

    embeddings = session.exec(
        select(FaceEmbedding).where(FaceEmbedding.employee_db_id == employee.id)
    ).all()
    for fe in embeddings:
        session.delete(fe)

    attendance_records = session.exec(
        select(AttendanceRecord).where(AttendanceRecord.employee_id == employee.id)
    ).all()
    for record in attendance_records:
        session.delete(record)

    session.delete(employee)
    session.commit()

    logger.info(
        "Deleted '%s': %d embedding(s), %d attendance record(s).",
        employee_id, len(embeddings), len(attendance_records),
    )
    return DeleteResponse(
        message=f"Employee '{employee_id}' deleted.",
        employee_id=employee_id,
        embeddings_deleted=len(embeddings),
    )
