"""
app/api/deps.py
────────────────
Shared FastAPI dependencies used across multiple routers.

  • verify_api_key  — rejects requests that don't present a valid X-API-Key header.
"""

import logging
from typing import Optional

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import settings

logger = logging.getLogger(__name__)

# Registers the security scheme in OpenAPI → shows Authorize button in Swagger UI
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(x_api_key: Optional[str] = Security(_api_key_header)) -> None:
    """
    FastAPI dependency that validates the X-API-Key request header.

    Raises:
        HTTPException 401: Header is missing entirely.
        HTTPException 403: Header value is incorrect.

    Usage in a router:
        @router.get("/protected", dependencies=[Depends(verify_api_key)])
    """
    if x_api_key is None:
        logger.warning("Request missing X-API-Key header.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide the X-API-Key header.",
        )
    if x_api_key != settings.api_key:
        logger.warning("Invalid API key attempt.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key. Set the correct key in the X-API-Key header.",
        )
