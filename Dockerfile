# ─── Stage 1: Build ───────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install system dependencies required by OpenCV and InsightFace
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies into a separate directory for clean copy
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ─── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Same system libraries needed at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY app/ ./app/

# Create data directory (SQLite DB will be stored here)
RUN mkdir -p data

# ─── Runtime configuration ────────────────────────────────────────────────────
# These are defaults — override with -e flags or docker-compose environment:
ENV OFFICE_LATITUDE=28.6139 \
    OFFICE_LONGITUDE=77.2090 \
    GEOFENCE_RADIUS_M=100 \
    RECOGNITION_THRESHOLD=0.4 \
    API_KEY=change_me \
    DATABASE_URL=sqlite:///./data/attendance.db \
    APP_ENV=production \
    LOG_LEVEL=INFO

EXPOSE 8000

# The InsightFace model is downloaded on first request and cached in ~/.insightface.
# Mount a volume at /root/.insightface to persist the model across restarts:
#   -v insightface_models:/root/.insightface
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
