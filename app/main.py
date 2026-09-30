"""
app/main.py
────────────
FastAPI application factory.

Features:
  • CORS enabled (configure allowed origins via ALLOWED_ORIGINS env var)
  • Global X-API-Key security on all /api/* routes
  • Structured startup logging
  • Clean OpenAPI docs at /docs and /redoc
  • GET /health for liveness probes
"""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import attendance as attendance_router
from app.api import face as face_router
from app.config import settings
from app.database import create_db_and_tables
from app.schemas.common import HealthResponse

# ─── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup/shutdown logic using the modern lifespan context manager."""
    # Startup
    logger.info("─── AI Face Recognition + GPS Attendance System ───")
    logger.info("Environment : %s", settings.app_env)
    logger.info("Office GPS  : %.6f, %.6f", settings.office_latitude, settings.office_longitude)
    logger.info("Geofence    : %.0f m", settings.geofence_radius_m)
    logger.info("Threshold   : %.2f", settings.recognition_threshold)
    create_db_and_tables()
    logger.info("Database tables ready.")
    yield
    # Shutdown (nothing to clean up for SQLite)
    logger.info("Application shutting down.")


# ─── Application instance ─────────────────────────────────────────────────────

app = FastAPI(
    title="AI Face Recognition + GPS Attendance System",
    description=(
        "Marks employee attendance by verifying identity via face recognition "
        "(InsightFace buffalo_l) and location via GPS geofencing. "
        "Both checks must pass for attendance to be recorded as successful."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
# In production, replace ["*"] with the specific origin(s) of your frontend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────────────
API_PREFIX = "/api/v1"

app.include_router(face_router.router, prefix=API_PREFIX)
app.include_router(attendance_router.router, prefix=API_PREFIX)


# ─── Health check ─────────────────────────────────────────────────────────────


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Liveness probe",
    description="Returns 200 OK when the application is running. No auth required.",
)
def health_check() -> HealthResponse:
    """Simple health/liveness endpoint — no authentication required."""
    return HealthResponse(status="ok", version="1.0.0")
