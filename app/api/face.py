"""
app/api/face.py
────────────────
Face-related API routes:

  POST   /api/v1/face/register       — register a new employee with face images
  POST   /api/v1/face/recognize      — identify whose face is in an image
  GET    /api/v1/face/{employee_id}  — get registration info for one employee
  DELETE /api/v1/face/{employee_id}  — delete an employee and their embeddings

All routes are protected by the X-API-Key dependency.
Images are accepted as multipart/form-data file uploads.
"""

import logging
from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlmodel import Session

from app.ai.face_model import FaceDetectionError
from app.api.deps import verify_api_key
from app.database import get_session
from app.schemas.face import (
    DeleteResponse,
    EmployeeFaceInfo,
    FaceRecognizeResponse,
    FaceRegisterResponse,
)
from app.services import face_service

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/face",
    tags=["Face Recognition"],
    dependencies=[Depends(verify_api_key)],
)

# ─── Acceptable image MIME types ──────────────────────────────────────────────
_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
_MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def _validate_image(file: UploadFile) -> None:
    """Raise HTTPException if the uploaded file is not an acceptable image type."""
    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{file.content_type}'. "
                f"Allowed: {sorted(_ALLOWED_CONTENT_TYPES)}"
            ),
        )


# ─── Routes ───────────────────────────────────────────────────────────────────


@router.post(
    "/register",
    response_model=FaceRegisterResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new employee with face images",
    description=(
        "Upload 1–30 face images for a new employee. "
        "The system generates and stores face embeddings. "
        "Rejects if the face matches an already-registered employee."
    ),
)
async def register_employee(
    employee_id: str = Form(..., description="Unique employee identifier, e.g. EMP001"),
    name: str = Form(..., description="Full name of the employee"),
    images: List[UploadFile] = File(..., description="1 to 30 face images (JPEG/PNG)"),
    session: Session = Depends(get_session),
) -> FaceRegisterResponse:
    """Register an employee with one or more face photos."""
    if len(images) > 30:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 30 images allowed per registration.",
        )

    for img in images:
        _validate_image(img)

    # Read all images into memory
    image_bytes_list: List[bytes] = []
    for img in images:
        data = await img.read()
        if len(data) > _MAX_IMAGE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Image '{img.filename}' exceeds the 10 MB size limit.",
            )
        image_bytes_list.append(data)

    try:
        return face_service.register_employee(
            employee_id=employee_id,
            name=name,
            image_bytes_list=image_bytes_list,
            session=session,
        )
    except FaceDetectionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))


@router.post(
    "/recognize",
    response_model=FaceRecognizeResponse,
    summary="Identify whose face is in an image",
    description=(
        "Submit a single-face image. The system compares its embedding against "
        "all registered employees and returns the best match if it exceeds the "
        "configured similarity threshold."
    ),
)
async def recognize_face(
    image: UploadFile = File(..., description="Image containing exactly one face"),
    session: Session = Depends(get_session),
) -> FaceRecognizeResponse:
    """Identify an employee by their face."""
    _validate_image(image)
    image_bytes = await image.read()

    try:
        return face_service.recognize_face(image_bytes=image_bytes, session=session)
    except FaceDetectionError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))


@router.get(
    "/{employee_id}",
    response_model=EmployeeFaceInfo,
    summary="Get face registration info for an employee",
)
def get_employee_info(
    employee_id: str,
    session: Session = Depends(get_session),
) -> EmployeeFaceInfo:
    """Return registration metadata (name, embedding count, registered_at) for an employee."""
    try:
        return face_service.get_employee_info(employee_id=employee_id, session=session)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.delete(
    "/{employee_id}",
    response_model=DeleteResponse,
    summary="Delete an employee and all their face data",
)
def delete_employee(
    employee_id: str,
    session: Session = Depends(get_session),
) -> DeleteResponse:
    """Permanently remove an employee and all stored face embeddings."""
    try:
        return face_service.delete_employee(employee_id=employee_id, session=session)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
