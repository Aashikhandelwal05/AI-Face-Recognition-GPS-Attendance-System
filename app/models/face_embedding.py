from datetime import datetime, timezone
from typing import Optional, TYPE_CHECKING

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from app.models.employee import Employee


class FaceEmbedding(SQLModel, table=True):
    """One face embedding per registration photo. An employee can have 1–30."""

    __tablename__ = "face_embeddings"

    id: Optional[int] = Field(default=None, primary_key=True)
    employee_db_id: int = Field(foreign_key="employees.id", index=True)
    embedding_json: str  # JSON-encoded list of 512 floats
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    employee: Optional["Employee"] = Relationship(back_populates="embeddings")
