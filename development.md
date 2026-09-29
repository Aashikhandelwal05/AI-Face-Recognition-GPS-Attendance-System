# Development Log — AI Face Recognition + GPS Attendance System

---

## Task 2 — InsightFace Embedding Pipeline

**29 Sep** — Built the InsightFace `buffalo_l` embedding pipeline (`app/ai/face_model.py`).
- Wraps the pretrained ONNX model with a clean `get_face_embedding()` function that returns a 512-dim float32 vector.
- Enforces "exactly one face" constraint — raises `FaceDetectionError` for zero or multiple faces.
- Adds `compare_embeddings()` using cosine similarity (dot product on L2-normed vectors) with a configurable threshold.
- Model is loaded once at startup via `@lru_cache`; supports easy GPU swap by changing the ONNX provider.
- `app/models/face_embedding.py` — SQLModel table for persisting JSON-serialised embedding vectors per employee.
