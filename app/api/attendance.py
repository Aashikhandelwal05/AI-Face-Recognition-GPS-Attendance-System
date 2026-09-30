"""
app/api/attendance.py
──────────────────────
Attendance API route:

  POST /api/v1/attendance/mark — submit selfie + GPS to mark attendance

Protected by X-API-Key. Image is multipart; GPS coordinates are form fields.
"""

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlmodel import Session

from app.api.deps import verify_api_key
from app.database import get_session
from app.schemas.attendance import AttendanceMarkResponse
from app.services import attendance_service

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/attendance",
    tags=["Attendance"],
    dependencies=[Depends(verify_api_key)],
)

_ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
_MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


@router.post(
    "/mark",
    response_model=AttendanceMarkResponse,
    summary="Mark attendance via face + GPS",
    description=(
        "Submit a selfie image and GPS coordinates. "
        "Attendance is marked as SUCCESS only when both the face is recognized "
        "and the employee is within the configured geofence radius. "
        "Every attempt (success or failure) is recorded for audit purposes."
    ),
)
async def mark_attendance(
    employee_id: str = Form(..., description="Registered employee identifier"),
    latitude: float = Form(..., ge=-90.0, le=90.0, description="Employee GPS latitude"),
    longitude: float = Form(..., ge=-180.0, le=180.0, description="Employee GPS longitude"),
    image: UploadFile = File(..., description="Selfie image (single face, JPEG/PNG)"),
    session: Session = Depends(get_session),
) -> AttendanceMarkResponse:
    """Mark attendance for an employee using face recognition and GPS verification."""
    # Validate image type
    if image.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type '{image.content_type}'. "
                f"Allowed: {sorted(_ALLOWED_CONTENT_TYPES)}"
            ),
        )

    image_bytes = await image.read()
    if len(image_bytes) > _MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Image exceeds the 10 MB size limit.",
        )

    try:
        return attendance_service.mark_attendance(
            employee_id=employee_id,
            latitude=latitude,
            longitude=longitude,
            image_bytes=image_bytes,
            session=session,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
