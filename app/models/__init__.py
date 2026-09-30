"""
app/models/__init__.py
──────────────────────
Re-exports all SQLModel table models so the rest of the codebase can
import from a single location:

    from app.models import Employee, FaceEmbedding, AttendanceRecord
"""

from app.models.employee import Employee
from app.models.face_embedding import FaceEmbedding
from app.models.attendance import AttendanceRecord

__all__ = ["Employee", "FaceEmbedding", "AttendanceRecord"]
