# Stage 1 - install all the python packages here
FROM python:3.12-slim AS builder

WORKDIR /app

# opencv and insightface need these linux libraries to work
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# Stage 2 - the actual image that runs the app

FROM python:3.12-slim AS runtime

# need the same libraries here too
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# grab the packages we installed in stage 1
COPY --from=builder /install /usr/local

# copy our app code
COPY app/ ./app/

# sqlite needs this folder to exist
RUN mkdir -p data

# default env vars - override these when running the container
ENV OFFICE_LATITUDE=28.6139 \
    OFFICE_LONGITUDE=77.2090 \
    GEOFENCE_RADIUS_M=100 \
    RECOGNITION_THRESHOLD=0.4 \
    API_KEY=change_me \
    DATABASE_URL=sqlite:///./data/attendance.db \
    APP_ENV=production \
    LOG_LEVEL=INFO

EXPOSE 8000

# the face model gets downloaded on first run (~500MB), mount a volume
# at /root/.insightface so it doesn't re-download every time
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
