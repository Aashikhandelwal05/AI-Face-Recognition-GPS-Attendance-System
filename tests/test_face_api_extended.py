"""
tests/test_face_api_extended.py
────────────────────────────────
Extended integration tests for face API endpoints that complement the
baseline coverage in test_face_api.py.

New areas covered:
  • Wrong API key value (403 vs 401)
  • WebP / BMP images accepted; GIF rejected (415)
  • Image over 10 MB rejected (413)
  • Multiple-face detection returns 422
  • Recognize with unsupported content type (415)
  • GET employee info response shape (registered_at field)
  • DELETE verified through subsequent GET (404 post-delete)
  • Boundary: exactly 30 images accepted via register
  • Response body fields for register (name, message, employee_id)
"""

import io
import struct
import zlib
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _png_bytes() -> bytes:
    """Return a valid minimal 1×1 PNG."""
    def chunk(name: bytes, data: bytes) -> bytes:
        c = name + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBB B", 1, 1, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
    png += chunk(b"IEND", b"")
    return png


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


def _headers(api_key: str) -> dict:
    return {"X-API-Key": api_key}


# ─── Auth ─────────────────────────────────────────────────────────────────────


class TestAuthBehaviour:

    def test_wrong_api_key_returns_403(self, client):
        """An incorrect (non-empty) API key must return 403 Forbidden."""
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/register",
            headers={"X-API-Key": "completely-wrong-key"},
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 403

    def test_missing_api_key_returns_401(self, client):
        """No API key header at all → 401."""
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/register",
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 401

    def test_missing_api_key_recognize_returns_401(self, client):
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/recognize",
            files=[("image", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 401

    def test_missing_api_key_get_employee_returns_401(self, client):
        resp = client.get("/api/v1/face/EMP001")
        assert resp.status_code == 401

    def test_missing_api_key_delete_employee_returns_401(self, client):
        resp = client.delete("/api/v1/face/EMP001")
        assert resp.status_code == 401


# ─── File type validation ──────────────────────────────────────────────────────


class TestFileTypeValidation:

    @patch("app.services.face_service.get_face_embedding")
    def test_webp_image_accepted(self, mock_emb, client, api_key):
        """WebP is listed in _ALLOWED_CONTENT_TYPES → must not return 415."""
        mock_emb.return_value = _unit_vec(10)
        img = _png_bytes()  # real bytes irrelevant — model is mocked
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP_WP", "name": "WebP User"},
            files=[("images", ("photo.webp", io.BytesIO(img), "image/webp"))],
        )
        assert resp.status_code != 415

    @patch("app.services.face_service.get_face_embedding")
    def test_bmp_image_accepted(self, mock_emb, client, api_key):
        """BMP is allowed → must not return 415."""
        mock_emb.return_value = _unit_vec(11)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP_BMP", "name": "BMP User"},
            files=[("images", ("photo.bmp", io.BytesIO(img), "image/bmp"))],
        )
        assert resp.status_code != 415

    def test_gif_rejected_with_415(self, client, api_key):
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("anim.gif", io.BytesIO(b"GIF89a"), "image/gif"))],
        )
        assert resp.status_code == 415

    def test_plain_text_rejected_with_415(self, client, api_key):
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("note.txt", io.BytesIO(b"hello"), "text/plain"))],
        )
        assert resp.status_code == 415

    def test_recognize_gif_rejected_with_415(self, client, api_key):
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("anim.gif", io.BytesIO(b"GIF89a"), "image/gif"))],
        )
        assert resp.status_code == 415


# ─── Image size validation ─────────────────────────────────────────────────────


class TestImageSizeValidation:

    def test_image_over_10mb_returns_413(self, client, api_key):
        """A > 10 MB image must be rejected with 413."""
        big_image = b"\xff" * (10 * 1024 * 1024 + 1)
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("big.jpg", io.BytesIO(big_image), "image/jpeg"))],
        )
        assert resp.status_code == 413


# ─── Multi-face detection ──────────────────────────────────────────────────────


class TestMultiFaceDetection:

    @patch("app.services.face_service.get_face_embedding")
    def test_multiple_faces_in_registration_returns_422(self, mock_emb, client, api_key):
        """If the model detects >1 face, registration must return 422."""
        from app.ai.face_model import FaceDetectionError
        mock_emb.side_effect = FaceDetectionError("2 faces detected.")
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP001", "name": "Alice"},
            files=[("images", ("group.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422

    @patch("app.services.face_service.get_face_embedding")
    def test_multiple_faces_in_recognize_returns_422(self, mock_emb, client, api_key):
        """Recognize with >1 face → 422."""
        from app.ai.face_model import FaceDetectionError
        mock_emb.side_effect = FaceDetectionError("3 faces detected.")
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("group.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 422


# ─── Register response shape ───────────────────────────────────────────────────


class TestRegisterResponseShape:

    @patch("app.services.face_service.get_face_embedding")
    def test_register_response_has_all_required_fields(self, mock_emb, client, api_key):
        """Response JSON must contain employee_id, name, embeddings_stored, message."""
        mock_emb.return_value = _unit_vec(10)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP_SHAPE", "name": "Shape Test"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 201
        body = resp.json()
        for field in ("employee_id", "name", "embeddings_stored", "message"):
            assert field in body, f"Missing field: {field}"

    @patch("app.services.face_service.get_face_embedding")
    def test_register_status_code_is_201(self, mock_emb, client, api_key):
        mock_emb.return_value = _unit_vec(10)
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP_201", "name": "Alice"},
            files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert resp.status_code == 201

    @patch("app.services.face_service.get_face_embedding")
    def test_register_exactly_30_images_accepted(self, mock_emb, client, api_key):
        """Boundary: exactly 30 images must succeed with embeddings_stored == 30."""
        mock_emb.return_value = _unit_vec(10)
        img = _png_bytes()
        files = [("images", (f"p{i}.jpg", io.BytesIO(img), "image/jpeg")) for i in range(30)]
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP_30", "name": "Max Images"},
            files=files,
        )
        assert resp.status_code == 201
        assert resp.json()["embeddings_stored"] == 30

    @patch("app.services.face_service.get_face_embedding")
    def test_register_31_images_returns_400(self, mock_emb, client, api_key):
        """31 images must be rejected at the API layer with 400."""
        mock_emb.return_value = _unit_vec(10)
        img = _png_bytes()
        files = [("images", (f"p{i}.jpg", io.BytesIO(img), "image/jpeg")) for i in range(31)]
        resp = client.post(
            "/api/v1/face/register",
            headers=_headers(api_key),
            data={"employee_id": "EMP_31", "name": "Too Many"},
            files=files,
        )
        assert resp.status_code == 400


# ─── GET employee info response shape ─────────────────────────────────────────


class TestGetEmployeeInfoShape:

    def test_get_employee_info_has_registered_at(self, client, api_key, registered_employee):
        """Response must include registered_at as an ISO-format string."""
        resp = client.get("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp.status_code == 200
        body = resp.json()
        assert "registered_at" in body
        assert body["registered_at"] is not None

    def test_get_employee_info_has_all_fields(self, client, api_key, registered_employee):
        resp = client.get("/api/v1/face/EMP001", headers=_headers(api_key))
        body = resp.json()
        for field in ("employee_id", "name", "embeddings_count", "registered_at"):
            assert field in body, f"Missing field: {field}"

    def test_get_employee_wrong_api_key_returns_403(self, client, registered_employee):
        resp = client.get("/api/v1/face/EMP001", headers={"X-API-Key": "wrong"})
        assert resp.status_code == 403


# ─── DELETE ───────────────────────────────────────────────────────────────────


class TestDeleteEndpoint:

    def test_delete_returns_employee_id_in_response(
        self, client, api_key, registered_employee
    ):
        resp = client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp.status_code == 200
        assert resp.json()["employee_id"] == "EMP001"

    def test_delete_then_get_returns_404(self, client, api_key, registered_employee):
        """Deleted employee must not be findable via GET."""
        client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
        resp = client.get("/api/v1/face/EMP001", headers=_headers(api_key))
        assert resp.status_code == 404

    def test_delete_then_re_register_succeeds(self, client, api_key, registered_employee):
        """After deletion, the same employee_id can be re-registered."""
        with patch("app.services.face_service.get_face_embedding") as mock_emb:
            mock_emb.return_value = _unit_vec(10)
            client.delete("/api/v1/face/EMP001", headers=_headers(api_key))
            img = _png_bytes()
            resp = client.post(
                "/api/v1/face/register",
                headers=_headers(api_key),
                data={"employee_id": "EMP001", "name": "Alice Again"},
                files=[("images", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
            )
            assert resp.status_code == 201


# ─── Recognize response shape ──────────────────────────────────────────────────


class TestRecognizeResponseShape:

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_response_has_recognized_field(
        self, mock_emb, client, api_key, registered_employee, fake_embedding
    ):
        mock_emb.return_value = fake_embedding
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        assert "recognized" in resp.json()

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_success_includes_name(
        self, mock_emb, client, api_key, registered_employee, fake_embedding
    ):
        mock_emb.return_value = fake_embedding
        img = _png_bytes()
        resp = client.post(
            "/api/v1/face/recognize",
            headers=_headers(api_key),
            files=[("image", ("p.jpg", io.BytesIO(img), "image/jpeg"))],
        )
        body = resp.json()
        assert body["recognized"] is True
        assert body["name"] == "Alice Smith"
