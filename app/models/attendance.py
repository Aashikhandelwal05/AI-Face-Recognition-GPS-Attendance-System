"""
app/models/attendance.py
────────────────────────
SQLModel table model for attendance records.
Stores both successful and failed mark-attendance attempts with a detailed
failure reason so administrators can audit the system.
"""

from datetime import date as Date_, datetime, timezone
from enum import Enum
from typing import Optional, TYPE_CHECKING

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.employee import Employee


class AttendanceStatus(str, Enum):
    """Outcome of a single mark-attendance attempt."""

    SUCCESS = "success"
    FAILED_FACE = "failed_face"        # Face recognition failed
    FAILED_LOCATION = "failed_location"  # Outside geofence
    FAILED_BOTH = "failed_both"        # Both checks failed
    ALREADY_MARKED = "already_marked"  # Duplicate attempt on the same day


class AttendanceRecord(SQLModel, table=True):
    """
    A single mark-attendance event (success or failure).

    Every call to POST /attendance/mark writes a record here so the
    system maintains a full audit trail.
    """

    __tablename__ = "attendance"

    id: Optional[int] = Field(default=None, primary_key=True)

    # ── Employee link ─────────────────────────────────────────────────────────
    employee_id: int = Field(
        foreign_key="employees.id",
        index=True,
        description="FK → employees.id (internal integer PK)",
    )

    # ── Temporal ──────────────────────────────────────────────────────────────
    date: Date_ = Field(
        index=True,
        description="Calendar date of the attendance attempt (local date)",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Exact UTC datetime of the attempt",
    )

    # ── Location ──────────────────────────────────────────────────────────────
    latitude: float = Field(description="Employee-reported latitude")
    longitude: float = Field(description="Employee-reported longitude")
    distance_m: float = Field(
        description="Haversine distance in metres from office at time of attempt"
    )

    # ── Face recognition ──────────────────────────────────────────────────────
    face_score: Optional[float] = Field(
        default=None,
        description="Best cosine-similarity score from the recognition attempt (None if detection failed)",
    )

    # ── Outcome ───────────────────────────────────────────────────────────────
    status: AttendanceStatus = Field(
        index=True,
        description="Final outcome of the attendance attempt",
    )
    failure_reason: Optional[str] = Field(
        default=None,
        description="Human-readable reason for failure (null on success)",
    )

    # ── Relationships ─────────────────────────────────────────────────────────
    employee: Optional["Employee"] = Relationship(
        back_populates="attendance_records"
    )
