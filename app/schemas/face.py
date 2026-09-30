"""
app/schemas/face.py
────────────────────
Pydantic schemas for face registration and recognition endpoints.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class FaceRegisterRequest(BaseModel):
    """
    Request body for POST /face/register.
    Images are sent as multipart form data — this schema covers the
    non-file fields only.
    """

    employee_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Unique employee identifier (e.g. EMP001)",
        examples=["EMP001"],
    )
    name: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Full name of the employee",
        examples=["Alice Smith"],
    )


class FaceRegisterResponse(BaseModel):
    """Response body for a successful POST /face/register."""

    message: str
    employee_id: str
    name: str
    embeddings_stored: int = Field(
        description="Number of face embeddings successfully stored"
    )


class FaceRecognizeResponse(BaseModel):
    """Response body for POST /face/recognize."""

    recognized: bool
    employee_id: Optional[str] = Field(
        default=None,
        description="Matched employee's business ID (null if not recognized)",
    )
    name: Optional[str] = Field(
        default=None,
        description="Matched employee's name (null if not recognized)",
    )
    similarity_score: Optional[float] = Field(
        default=None,
        description="Best cosine-similarity score (0-1). Higher = more similar.",
    )
    message: str


class EmployeeFaceInfo(BaseModel):
    """Response body for GET /face/{employee_id}."""

    employee_id: str
    name: str
    embeddings_count: int = Field(description="Number of stored face embeddings")
    registered_at: datetime


class DeleteResponse(BaseModel):
    """Response body for DELETE /face/{employee_id}."""

    message: str
    employee_id: str
    embeddings_deleted: int
