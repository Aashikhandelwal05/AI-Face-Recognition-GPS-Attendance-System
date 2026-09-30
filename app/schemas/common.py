"""
app/schemas/common.py
─────────────────────
Shared Pydantic schemas used across multiple routes.
"""

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str = "ok"
    version: str = "1.0.0"


class ErrorDetail(BaseModel):
    """Standard error envelope returned by exception handlers."""

    detail: str
