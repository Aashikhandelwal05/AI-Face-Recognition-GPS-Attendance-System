"""
app/models/face_embedding.py
─────────────────────────────
SQLModel table model for storing face embeddings (512-dim float vectors).

Embeddings are serialised to JSON strings for SQLite compatibility.
"""

from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.employee import Employee


class FaceEmbedding(SQLModel, table=True):
    """
    A single face embedding vector linked to an employee.
    An employee can have 1–30 embeddings (one per registration photo).
    """

    __tablename__ = "face_embeddings"

    id: Optional[int] = Field(default=None, primary_key=True)
    employee_db_id: int = Field(
        foreign_key="employees.id",
        index=True,
        description="FK → employees.id",
    )
    # 512-dimensional float32 vector serialised as JSON string
    embedding_json: str = Field(
        description="JSON-encoded list of 512 floats representing the face embedding"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when this embedding was stored",
    )

    # ── Relationships ─────────────────────────────────────────────────────────
    employee: Optional["Employee"] = Relationship(back_populates="embeddings")
