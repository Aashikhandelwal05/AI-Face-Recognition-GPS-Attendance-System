"""
app/schemas/attendance.py
──────────────────────────
Pydantic schemas for the attendance endpoints.
"""

from datetime import date as Date_, datetime
from typing import Optional

from pydantic import BaseModel, Field

from app.models.attendance import AttendanceStatus


class AttendanceMarkRequest(BaseModel):
    """
    Request body for POST /attendance/mark.
    The employee submits their face image (multipart form) plus GPS coordinates.
    This schema covers the non-file fields.
    """

    employee_id: str = Field(
        ...,
        description="Employee's business identifier (must be registered first)",
        examples=["EMP001"],
    )
    latitude: float = Field(
        ...,
        ge=-90.0,
        le=90.0,
        description="Employee's current GPS latitude in decimal degrees",
        examples=[28.6150],
    )
    longitude: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Employee's current GPS longitude in decimal degrees",
        examples=[77.2100],
    )


class AttendanceMarkResponse(BaseModel):
    """Response body for POST /attendance/mark."""

    status: AttendanceStatus
    message: str
    employee_id: Optional[str] = None
    name: Optional[str] = None
    date: Optional[Date_] = None
    timestamp: Optional[datetime] = None
    distance_m: Optional[float] = Field(
        default=None,
        description="Distance from office in metres at time of attempt",
    )
    face_score: Optional[float] = Field(
        default=None,
        description="Cosine-similarity score of the best face match",
    )
    failure_reason: Optional[str] = None


class AttendanceRecordOut(BaseModel):
    """Full attendance record as returned by the API."""

    id: int
    employee_id: str
    name: str
    date: Date_
    timestamp: datetime
    latitude: float
    longitude: float
    distance_m: float
    face_score: Optional[float]
    status: AttendanceStatus
    failure_reason: Optional[str]
