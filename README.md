# AI Face Recognition + GPS Attendance System

A production-ready backend API that marks employee attendance by verifying **two things simultaneously**:

1. **Identity** — face recognition using InsightFace (`buffalo_l`, ArcFace, ONNX Runtime)
2. **Location** — GPS geofencing using the Haversine formula

Both checks must pass for attendance to be recorded as `success`. Every attempt — whether it succeeds or fails — is stored in the database for full audit traceability.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.11+, FastAPI, Uvicorn, Pydantic |
| **AI / Computer Vision** | InsightFace (buffalo_l), ONNX Runtime, OpenCV, NumPy |
| **Database** | SQLite, SQLAlchemy / SQLModel |
| **Testing** | pytest, httpx, 162 automated tests |
| **Deployment** | Docker (multi-stage build), Swagger / OpenAPI |

---

## Architecture

```
app/
├── main.py              FastAPI app factory + CORS + lifespan startup
├── config.py            Settings loaded from .env via pydantic-settings
├── database.py          SQLite engine + session factory
│
├── ai/
│   └── face_model.py    InsightFace buffalo_l wrapper
│                         • Load model once (cached)
│                         • Extract 512-dim face embeddings
│                         • Cosine similarity comparison
│
├── models/              SQLModel table definitions
│   ├── employee.py      employees table
│   ├── face_embedding.py face_embeddings table (JSON-serialised vectors)
│   └── attendance.py    attendance table (full audit trail)
│
├── services/            Business logic (no HTTP concerns)
│   ├── face_service.py         Register / recognize / get / delete employee
│   ├── attendance_service.py   Mark attendance (face + GPS combined)
│   └── location_service.py     Haversine distance + geofence check
│
├── api/                 HTTP layer (routes, validation, error codes)
│   ├── deps.py          X-API-Key authentication dependency
│   ├── face.py          /api/v1/face/* routes
│   └── attendance.py    /api/v1/attendance/* routes
│
└── schemas/             Pydantic request/response schemas
    ├── face.py
    ├── attendance.py
    └── common.py

tests/                   162 tests across 10 test files
├── conftest.py          Shared fixtures (in-memory DB, TestClient)
├── test_face_api.py
├── test_face_api_extended.py
├── test_attendance_api.py
├── test_attendance_api_extended.py
├── test_face_service.py
├── test_face_model.py
├── test_attendance_service.py
└── test_location_service.py
```

---

## How It Works

### Employee Registration
1. Admin uploads 1–30 face photos for an employee via `POST /api/v1/face/register`
2. The system extracts a **512-dimensional embedding vector** from each photo using InsightFace
3. **Intra-batch check**: All photos must belong to the same person
4. **Cross-employee check**: No photo can match an already-registered employee (prevents duplicate faces)
5. Employee record + embeddings are stored in the database

### Attendance Marking
1. Employee submits a selfie + GPS coordinates via `POST /api/v1/attendance/mark`
2. **Face check**: Selfie embedding is compared against stored embeddings using cosine similarity (threshold: 0.55)
3. **GPS check**: Haversine distance from office must be ≤ 100 metres
4. Both checks must pass → `status: success`
5. Every attempt (pass or fail) is logged with timestamp, GPS, face score, and failure reason

### Possible Outcomes

| Status | Meaning |
|---|---|
| `success` | Face recognized + within geofence |
| `failed_face` | Face not recognized |
| `failed_location` | Outside geofence radius |
| `failed_both` | Both checks failed |
| `already_marked` | Attendance already recorded today |

---

## AI / Face Recognition Pipeline

```
Image bytes → cv2.imdecode → InsightFace buffalo_l → 512-dim embedding
                                   │
                                   ├── Face detection (RetinaFace)
                                   └── Face recognition (ArcFace)
                                        │
                                        └── L2-normalised embedding
                                             │
                                             ├── Stored as JSON in DB (registration)
                                             └── Compared via cosine similarity (attendance)
```

**Key design decisions:**

- **No fine-tuning**: buffalo_l achieves **99.83% accuracy on LFW** for zero-shot face verification — the exact task this system performs. Fine-tuning on < 500 images would cause catastrophic overfitting.
- **Multi-embedding approach**: Up to 30 embeddings per employee provides angle/lighting coverage without retraining.
- **Threshold tuning**: Default 0.55 was calibrated during development (0.4 produced false positives).

---

## Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `OFFICE_LATITUDE` | `28.6139` | Office GPS latitude (decimal degrees) |
| `OFFICE_LONGITUDE` | `77.2090` | Office GPS longitude (decimal degrees) |
| `GEOFENCE_RADIUS_M` | `100` | Max distance from office in metres |
| `RECOGNITION_THRESHOLD` | `0.55` | Cosine-similarity minimum for face match (0–1) |
| `API_KEY` | *(required)* | Secret key; include as `X-API-Key` header |
| `DATABASE_URL` | `sqlite:///./data/attendance.db` | SQLAlchemy connection string |
| `APP_ENV` | `development` | `development` or `production` |
| `LOG_LEVEL` | `INFO` | Python logging level |

> **Security**: Generate a strong API key with: `python -c "import secrets; print(secrets.token_hex(32))"`

---

## Running Locally

### Prerequisites
- Python 3.11+
- (Optional) CUDA-capable GPU — not required, model runs on CPU

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/Aashikhandelwal05/-AI-Face-Recognition-GPS-Attendance-System.git
cd "-AI-Face-Recognition-GPS-Attendance-System"

# 2. Create and activate virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env — set your API_KEY, office coordinates

# 5. Start the server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API is now live at **http://localhost:8000**

- Interactive docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- Health check: http://localhost:8000/health

> On first startup, InsightFace downloads the `buffalo_l` model (~500 MB) to `~/.insightface/`. This only happens once.

---

## Running with Docker

```bash
# Build
docker build -t attendance-api .

# Run
docker run -d \
  --name attendance-api \
  -p 8000:8000 \
  -e API_KEY=your_secure_key_here \
  -e OFFICE_LATITUDE=28.6139 \
  -e OFFICE_LONGITUDE=77.2090 \
  -v $(pwd)/data:/app/data \
  -v insightface_models:/root/.insightface \
  attendance-api
```

---

## API Reference

All endpoints except `GET /health` require the header: `X-API-Key: <your-api-key>`

### Register Employee

```http
POST /api/v1/face/register
Content-Type: multipart/form-data

employee_id: EMP001
name: Alice Smith
images: <file1.jpg>
images: <file2.jpg>   (1 to 30 images)
```

**201 Created:**
```json
{
  "message": "Employee registered successfully.",
  "employee_id": "EMP001",
  "name": "Alice Smith",
  "embeddings_stored": 2
}
```

### Mark Attendance

```http
POST /api/v1/attendance/mark
Content-Type: multipart/form-data

employee_id: EMP001
latitude: 28.6140
longitude: 77.2091
image: <selfie.jpg>
```

**200 OK:**
```json
{
  "status": "success",
  "message": "Attendance marked successfully.",
  "employee_id": "EMP001",
  "name": "Alice Smith",
  "date": "2026-10-01",
  "timestamp": "2026-10-01T06:34:11.123456Z",
  "distance_m": 14.6,
  "face_score": 0.8721,
  "failure_reason": null
}
```

### Other Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/face/recognize` | Identify whose face is in an image |
| `GET` | `/api/v1/face/{employee_id}` | Get registration info for an employee |
| `DELETE` | `/api/v1/face/{employee_id}` | Delete employee and all associated data |
| `GET` | `/health` | Liveness probe (no auth required) |

Full interactive reference at **http://localhost:8000/docs**

---

## Error Handling

| Code | When |
|---|---|
| `401` | Missing `X-API-Key` header |
| `403` | Invalid API key |
| `404` | Employee not found |
| `409` | Duplicate employee ID or duplicate face |
| `413` | Image exceeds 10 MB |
| `415` | Unsupported file type (only JPEG, PNG, WebP, BMP) |
| `422` | Invalid input (bad GPS, no face, multiple faces) |

---

## Security

- **API key authentication** on all protected endpoints (401/403 separation)
- **Duplicate-face prevention** — same face cannot register under two different IDs
- **Intra-batch verification** — all registration photos must be the same person
- **Full audit trail** — every attendance attempt logged (success and failure)
- **Input validation** — GPS range, file type, file size, employee ID length
- **No raw SQL** — all queries via SQLModel ORM (parameterized)
- **`.env` gitignored** — secrets never committed

---

## Running Tests

```bash
# All 162 tests
pytest tests/ -v

# With coverage
pip install pytest-cov
pytest tests/ -v --cov=app --cov-report=term-missing
```

Tests use an **in-memory SQLite database** and **mock the InsightFace model**, so they run in under 3 seconds without a GPU.

---

## Design Decisions

| Decision | Rationale |
|---|---|
| **InsightFace buffalo_l (no fine-tuning)** | 99.83% LFW accuracy out-of-the-box; fine-tuning on < 500 images causes overfitting |
| **Multi-embedding (up to 30)** | Provides angle/lighting coverage without retraining |
| **Cosine similarity** | InsightFace embeddings are L2-normalised → dot product = cosine similarity |
| **Independent dual checks** | Face and GPS run independently so failure reason is specific |
| **Audit trail (all attempts)** | Admins can investigate failures, fraud attempts, and system issues |
| **SQLite** | Zero-config, portable; swap `DATABASE_URL` for PostgreSQL in production |
| **pydantic-settings** | Type-safe config with `.env` support and validation |
| **No Streamlit** | Per project requirement: FastAPI-based REST API |

---

## GPU Support

To enable GPU inference, change in `app/ai/face_model.py`:

```python
# CPU (default)
providers=["CPUExecutionProvider"]

# CUDA GPU
providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
```

And in `requirements.txt`, replace `onnxruntime` with `onnxruntime-gpu`.

---

## License

MIT
