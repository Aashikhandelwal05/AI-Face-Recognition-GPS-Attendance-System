"""
app/models/employee.py
──────────────────────
SQLModel table model for registered employees.
"""

from datetime import datetime, timezone
from typing import Optional, List, TYPE_CHECKING

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.face_embedding import FaceEmbedding
    from app.models.attendance import AttendanceRecord


class Employee(SQLModel, table=True):
    """Represents a registered employee in the system."""

    __tablename__ = "employees"

    id: Optional[int] = Field(default=None, primary_key=True)
    employee_id: str = Field(
        unique=True,
        index=True,
        description="Business-level unique identifier (e.g. EMP001)",
    )
    name: str = Field(description="Full name of the employee")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the employee was registered",
    )

    # ── Relationships ─────────────────────────────────────────────────────────
    embeddings: List["FaceEmbedding"] = Relationship(back_populates="employee")
    attendance_records: List["AttendanceRecord"] = Relationship(
        back_populates="employee"
    )
