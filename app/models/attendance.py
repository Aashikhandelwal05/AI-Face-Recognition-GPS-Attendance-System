from datetime import date as Date_, datetime, timezone
from enum import Enum
from typing import Optional, TYPE_CHECKING

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.employee import Employee


class AttendanceStatus(str, Enum):
    SUCCESS = "success"
    FAILED_FACE = "failed_face"
    FAILED_LOCATION = "failed_location"
    FAILED_BOTH = "failed_both"
    ALREADY_MARKED = "already_marked"


class AttendanceRecord(SQLModel, table=True):
    __tablename__ = "attendance"

    id: Optional[int] = Field(default=None, primary_key=True)

    employee_id: int = Field(foreign_key="employees.id", index=True)

    date: Date_ = Field(index=True)
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    latitude: float
    longitude: float
    distance_m: float

    face_score: Optional[float] = Field(default=None)

    status: AttendanceStatus = Field(index=True)
    failure_reason: Optional[str] = Field(default=None)

    employee: Optional["Employee"] = Relationship(back_populates="attendance_records")
