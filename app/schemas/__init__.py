"""
app/schemas/__init__.py
────────────────────────
Re-exports all Pydantic request/response schemas.
"""

from app.schemas.face import (
    FaceRegisterRequest,
    FaceRegisterResponse,
    FaceRecognizeResponse,
    EmployeeFaceInfo,
    DeleteResponse,
)
from app.schemas.attendance import (
    AttendanceMarkRequest,
    AttendanceMarkResponse,
    AttendanceRecordOut,
)
from app.schemas.common import HealthResponse, ErrorDetail

__all__ = [
    # Face
    "FaceRegisterRequest",
    "FaceRegisterResponse",
    "FaceRecognizeResponse",
    "EmployeeFaceInfo",
    "DeleteResponse",
    # Attendance
    "AttendanceMarkRequest",
    "AttendanceMarkResponse",
    "AttendanceRecordOut",
    # Common
    "HealthResponse",
    "ErrorDetail",
]
