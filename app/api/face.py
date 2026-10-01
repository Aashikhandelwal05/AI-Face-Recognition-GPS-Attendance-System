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

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
_MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


def _validate_image(file: UploadFile) -> None:
    if file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {sorted(_ALLOWED_CONTENT_TYPES)}",
        )


@router.post(
    "/register",
    response_model=FaceRegisterResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new employee with face images",
)
async def register_employee(
    employee_id: str = Form(..., description="Unique employee identifier, e.g. EMP001"),
    name: str = Form(..., description="Full name of the employee"),
    images: List[UploadFile] = File(..., description="1 to 30 face images (JPEG/PNG)"),
    session: Session = Depends(get_session),
) -> FaceRegisterResponse:
    if len(images) > 30:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Maximum 30 images allowed per registration.",
        )

    for img in images:
        _validate_image(img)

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
)
async def recognize_face(
    image: UploadFile = File(..., description="Image containing exactly one face"),
    session: Session = Depends(get_session),
) -> FaceRecognizeResponse:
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
    try:
        return face_service.delete_employee(employee_id=employee_id, session=session)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
