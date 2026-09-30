"""
tests/test_face_model.py
─────────────────────────
Unit tests for app/ai/face_model.py.

Covers:
  • compare_embeddings  — cosine-similarity logic, threshold boundary, edge cases
  • get_face_embedding  — image-decode failure path (real function, mocked model)
  • FaceDetectionError  — zero-face and multi-face enforcement

The real InsightFace model is NEVER loaded; _load_model is always mocked.
"""

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.ai.face_model import FaceDetectionError, compare_embeddings, get_face_embedding


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    """Return a deterministic, L2-normalised float32 vector."""
    rng = np.random.default_rng(seed=seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _identical_vec(seed: int) -> np.ndarray:
    return _unit_vec(seed)


# ─── compare_embeddings ────────────────────────────────────────────────────────


class TestCompareEmbeddings:
    """Tests for the compare_embeddings function."""

    # ── Empty candidates ──────────────────────────────────────────────────────

    def test_empty_candidates_returns_none_index(self):
        """No candidates → (None, 0.0)."""
        idx, score = compare_embeddings(
            query=_unit_vec(1), candidates=[], threshold=0.4
        )
        assert idx is None
        assert score == 0.0

    # ── Identical vector ──────────────────────────────────────────────────────

    def test_identical_vector_score_is_one(self):
        """Cosine similarity of a vector with itself must be ≈ 1.0."""
        v = _unit_vec(10)
        idx, score = compare_embeddings(query=v, candidates=[v], threshold=0.4)
        assert idx == 0
        assert score == pytest.approx(1.0, abs=1e-5)

    # ── Threshold boundary ────────────────────────────────────────────────────

    def test_score_exactly_at_threshold_matches(self):
        """A score that exactly meets the threshold must be accepted (>=)."""
        v = _unit_vec(20)
        # Fake: make compare return exactly threshold by patching np.dot
        threshold = 0.4
        with patch("app.ai.face_model.np.dot", return_value=threshold):
            idx, score = compare_embeddings(
                query=v, candidates=[v], threshold=threshold
            )
        assert idx == 0

    def test_score_just_below_threshold_no_match(self):
        """A score just below the threshold must return idx=None."""
        v = _unit_vec(30)
        threshold = 0.99  # Very high threshold — random vectors won't reach it
        idx, score = compare_embeddings(
            query=v,
            candidates=[_unit_vec(31), _unit_vec(32)],
            threshold=threshold,
        )
        assert idx is None

    # ── Best-candidate selection ──────────────────────────────────────────────

    def test_best_candidate_selected_among_many(self):
        """The candidate with the highest similarity must be returned."""
        query = _unit_vec(42)
        # candidate[1] is the same as query → score ≈ 1.0
        # candidate[0] and [2] are orthogonal-ish random vectors
        candidates = [_unit_vec(100), query.copy(), _unit_vec(200)]
        idx, score = compare_embeddings(query=query, candidates=candidates, threshold=0.4)
        assert idx == 1
        assert score == pytest.approx(1.0, abs=1e-5)

    def test_score_returned_even_on_no_match(self):
        """When no match exceeds threshold, the best score is still returned."""
        v1 = _unit_vec(1)
        v2 = _unit_vec(999)  # orthogonal-ish
        idx, score = compare_embeddings(query=v1, candidates=[v2], threshold=0.99)
        assert idx is None
        assert isinstance(score, float)
        assert score >= -1.0 and score <= 1.0

    # ── Single candidate ──────────────────────────────────────────────────────

    def test_single_candidate_above_threshold(self):
        """Single candidate above threshold → idx=0."""
        v = _unit_vec(7)
        idx, score = compare_embeddings(query=v, candidates=[v], threshold=0.4)
        assert idx == 0

    def test_single_candidate_below_threshold(self):
        """Single candidate below threshold → idx=None."""
        query = _unit_vec(7)
        other = _unit_vec(8)
        idx, score = compare_embeddings(query=query, candidates=[other], threshold=0.99)
        assert idx is None

    # ── Normalisation safety ──────────────────────────────────────────────────

    def test_unnormalised_vectors_handled_safely(self):
        """compare_embeddings must normalise internally — scale must not affect result."""
        v = _unit_vec(5)
        # Scale one candidate by 100× — similarity should still be ≈1.0 after norm
        big_v = v * 100.0
        idx_scaled, score_scaled = compare_embeddings(
            query=v, candidates=[big_v], threshold=0.4
        )
        idx_norm, score_norm = compare_embeddings(
            query=v, candidates=[v], threshold=0.4
        )
        assert score_scaled == pytest.approx(score_norm, abs=1e-4)

    # ── Return type ───────────────────────────────────────────────────────────

    def test_return_types_on_match(self):
        """On a match, idx must be int and score must be float."""
        v = _unit_vec(3)
        idx, score = compare_embeddings(query=v, candidates=[v], threshold=0.4)
        assert isinstance(idx, int)
        assert isinstance(score, float)

    def test_return_types_on_no_match(self):
        """On no match, idx must be None and score must be float."""
        v1, v2 = _unit_vec(3), _unit_vec(4)
        idx, score = compare_embeddings(query=v1, candidates=[v2], threshold=0.99)
        assert idx is None
        assert isinstance(score, float)

    # ── Many candidates ───────────────────────────────────────────────────────

    def test_thirty_candidates_returns_correct_best(self):
        """With 30 stored candidates, the correct one is found."""
        target_idx = 15
        query = _unit_vec(target_idx)
        candidates = [_unit_vec(i) for i in range(30)]
        candidates[target_idx] = query.copy()
        idx, score = compare_embeddings(query=query, candidates=candidates, threshold=0.4)
        assert idx == target_idx
        assert score == pytest.approx(1.0, abs=1e-5)

    # ── Orthogonal vectors ────────────────────────────────────────────────────

    def test_orthogonal_vectors_score_near_zero(self):
        """Two orthogonal 512-dim unit vectors must produce similarity close to 0."""
        # Construct exact orthogonal pair
        e1 = np.zeros(512, dtype=np.float32)
        e1[0] = 1.0
        e2 = np.zeros(512, dtype=np.float32)
        e2[1] = 1.0
        idx, score = compare_embeddings(query=e1, candidates=[e2], threshold=0.4)
        assert idx is None
        assert score == pytest.approx(0.0, abs=1e-6)


# ─── get_face_embedding ────────────────────────────────────────────────────────


class TestGetFaceEmbedding:
    """Tests for get_face_embedding — always mocks _load_model."""

    def _make_mock_model(self, faces):
        """Return a MagicMock FaceAnalysis whose .get() returns *faces*."""
        m = MagicMock()
        m.get.return_value = faces
        return m

    def _make_fake_face(self, seed: int = 42) -> MagicMock:
        """Return a mock face object with a realistic embedding."""
        face = MagicMock()
        face.embedding = _unit_vec(seed)
        return face

    @patch("app.ai.face_model._load_model")
    def test_exactly_one_face_returns_embedding(self, mock_load):
        """One face detected → returns a 512-dim float32 ndarray."""
        import struct, zlib

        def chunk(name, data):
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBB B", 1, 1, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        png += chunk(b"IEND", b"")

        fake_face = self._make_fake_face(42)
        mock_load.return_value = self._make_mock_model([fake_face])

        result = get_face_embedding(png)
        assert isinstance(result, np.ndarray)
        assert result.shape == (512,)

    @patch("app.ai.face_model._load_model")
    def test_zero_faces_raises_face_detection_error(self, mock_load):
        """Zero faces detected → FaceDetectionError."""
        import struct, zlib

        def chunk(name, data):
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBB B", 1, 1, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        png += chunk(b"IEND", b"")

        mock_load.return_value = self._make_mock_model([])  # no faces
        with pytest.raises(FaceDetectionError, match="No face detected"):
            get_face_embedding(png)

    @patch("app.ai.face_model._load_model")
    def test_multiple_faces_raises_face_detection_error(self, mock_load):
        """More than one face detected → FaceDetectionError mentioning count."""
        import struct, zlib

        def chunk(name, data):
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBB B", 1, 1, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(b"\x00\xff\xff\xff"))
        png += chunk(b"IEND", b"")

        two_faces = [self._make_fake_face(1), self._make_fake_face(2)]
        mock_load.return_value = self._make_mock_model(two_faces)
        with pytest.raises(FaceDetectionError, match="2 faces"):
            get_face_embedding(png)

    def test_invalid_bytes_raises_value_error(self):
        """Passing corrupt bytes (not a valid image) raises ValueError."""
        with pytest.raises(ValueError, match="Could not decode"):
            get_face_embedding(b"not-an-image")

    def test_empty_bytes_raises(self):
        """Empty bytes must raise an error (cv2 raises cv2.error for empty buffers —
        an AssertionError subclass — before we can return ValueError)."""
        import cv2
        with pytest.raises((ValueError, cv2.error)):
            get_face_embedding(b"")


# ─── FaceDetectionError ────────────────────────────────────────────────────────


class TestFaceDetectionError:
    """Verify the exception class behaves like a standard Exception."""

    def test_is_exception_subclass(self):
        assert issubclass(FaceDetectionError, Exception)

    def test_message_preserved(self):
        err = FaceDetectionError("No face in photo.")
        assert str(err) == "No face in photo."

    def test_can_be_caught_as_exception(self):
        with pytest.raises(Exception):
            raise FaceDetectionError("test")
