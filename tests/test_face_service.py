"""
tests/test_face_service.py
───────────────────────────
Unit / integration tests for app/services/face_service.py.

Covers:
  • register_employee  — validation, duplicate ID, duplicate face, max images,
                         persistence, response shape
  • recognize_face     — match, no-match, empty DB, FaceDetectionError propagation
  • get_employee_info  — happy path, 404 path
  • delete_employee    — cascade, 404 path
  • Helper internals   — _embedding_to_json / _json_to_embedding round-trip

The InsightFace model is mocked throughout; the DB uses the in-memory SQLite
session fixture from conftest.py.
"""

import json
from unittest.mock import patch

import numpy as np
import pytest
from sqlmodel import Session, select

from app.ai.face_model import FaceDetectionError
from app.models import Employee, FaceEmbedding
from app.services.face_service import (
    _embedding_to_json,
    _json_to_embedding,
    delete_employee,
    get_employee_info,
    recognize_face,
    register_employee,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed=seed)
    v = rng.standard_normal(512).astype(np.float32)
    return v / np.linalg.norm(v)


FAKE_IMG = b"\x89PNG\r\n\x1a\n"  # trivial placeholder bytes (model is mocked)


# ─── Helper functions ─────────────────────────────────────────────────────────


class TestEmbeddingSerialisation:
    """_embedding_to_json / _json_to_embedding round-trip."""

    def test_round_trip_preserves_values(self):
        v = _unit_vec(99)
        restored = _json_to_embedding(_embedding_to_json(v))
        np.testing.assert_allclose(v, restored, atol=1e-6)

    def test_output_is_float32(self):
        v = _unit_vec(88)
        restored = _json_to_embedding(_embedding_to_json(v))
        assert restored.dtype == np.float32

    def test_output_shape_preserved(self):
        v = _unit_vec(77)
        restored = _json_to_embedding(_embedding_to_json(v))
        assert restored.shape == (512,)

    def test_json_string_is_valid_json(self):
        v = _unit_vec(66)
        s = _embedding_to_json(v)
        parsed = json.loads(s)
        assert isinstance(parsed, list)
        assert len(parsed) == 512


# ─── register_employee ────────────────────────────────────────────────────────


class TestRegisterEmployee:

    @patch("app.services.face_service.get_face_embedding")
    def test_register_one_image_persists_employee_and_embedding(self, mock_emb, session):
        """Single-image registration creates exactly one Employee + one FaceEmbedding."""
        mock_emb.return_value = _unit_vec(10)
        resp = register_employee("EMP100", "Carol", [FAKE_IMG], session)
        assert resp.employee_id == "EMP100"
        assert resp.name == "Carol"
        assert resp.embeddings_stored == 1

        # Verify DB state
        emp = session.exec(select(Employee).where(Employee.employee_id == "EMP100")).first()
        assert emp is not None
        embeddings = session.exec(
            select(FaceEmbedding).where(FaceEmbedding.employee_db_id == emp.id)
        ).all()
        assert len(embeddings) == 1

    @patch("app.services.face_service.get_face_embedding")
    def test_register_five_images_stores_five_embeddings(self, mock_emb, session):
        """Five images → five FaceEmbedding rows."""
        mock_emb.return_value = _unit_vec(10)
        resp = register_employee("EMP101", "Dave", [FAKE_IMG] * 5, session)
        assert resp.embeddings_stored == 5

    @patch("app.services.face_service.get_face_embedding")
    def test_register_thirty_images_accepted(self, mock_emb, session):
        """30 images is the upper boundary — must succeed."""
        mock_emb.return_value = _unit_vec(10)
        resp = register_employee("EMP102", "Eve", [FAKE_IMG] * 30, session)
        assert resp.embeddings_stored == 30

    @patch("app.services.face_service.get_face_embedding")
    def test_register_thirty_one_images_raises(self, mock_emb, session):
        """31 images must raise ValueError."""
        mock_emb.return_value = _unit_vec(10)
        with pytest.raises(ValueError, match="maximum of 30"):
            register_employee("EMP103", "Frank", [FAKE_IMG] * 31, session)

    def test_register_zero_images_raises(self, session):
        """No images must raise ValueError."""
        with pytest.raises(ValueError, match="At least one image"):
            register_employee("EMP104", "Grace", [], session)

    @patch("app.services.face_service.get_face_embedding")
    def test_register_duplicate_employee_id_raises(self, mock_emb, session, registered_employee):
        """Re-registering the same employee_id raises ValueError."""
        mock_emb.return_value = _unit_vec(99)  # different face → no dup-face conflict
        with pytest.raises(ValueError, match="already registered"):
            register_employee("EMP001", "Alice Dupe", [FAKE_IMG], session)

    @patch("app.services.face_service.get_face_embedding")
    def test_register_duplicate_face_raises(self, mock_emb, session, registered_employee, fake_embedding):
        """Face matching an existing employee raises ValueError."""
        mock_emb.return_value = fake_embedding  # same as fixture employee
        with pytest.raises(ValueError, match="matches an existing employee"):
            register_employee("EMP200", "New Person", [FAKE_IMG], session)

    @patch("app.services.face_service.get_face_embedding")
    def test_register_face_detection_error_propagates(self, mock_emb, session):
        """FaceDetectionError from get_face_embedding must propagate unchanged."""
        mock_emb.side_effect = FaceDetectionError("No face.")
        with pytest.raises(FaceDetectionError, match="No face."):
            register_employee("EMP999", "Nobody", [FAKE_IMG], session)

    @patch("app.services.face_service.get_face_embedding")
    def test_register_response_message_non_empty(self, mock_emb, session):
        """Response must include a non-empty message string."""
        mock_emb.return_value = _unit_vec(10)
        resp = register_employee("EMP300", "Henry", [FAKE_IMG], session)
        assert resp.message and len(resp.message) > 0

    @patch("app.services.face_service.get_face_embedding")
    def test_register_failed_embedding_does_not_persist_partial_employee(
        self, mock_emb, session
    ):
        """If embedding extraction fails on image 2/3, no employee row must be committed."""
        call_count = {"n": 0}

        def side_effect(img):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise FaceDetectionError("Bad image #2")
            return _unit_vec(10)

        mock_emb.side_effect = side_effect
        with pytest.raises(FaceDetectionError):
            register_employee("EMP400", "Iris", [FAKE_IMG, FAKE_IMG, FAKE_IMG], session)

        # No employee should be persisted
        emp = session.exec(
            select(Employee).where(Employee.employee_id == "EMP400")
        ).first()
        assert emp is None

    @patch("app.services.face_service.get_face_embedding")
    def test_register_mixed_identities_raises_value_error(self, mock_emb, session):
        """Two images of different people in one batch must be rejected.

        The first call returns a unit vector with seed 1 (person A),
        the second returns a near-orthogonal vector with seed 9999 (person B).
        Their cosine similarity is close to zero — well below the threshold —
        so the intra-batch check must raise ValueError before any DB write.
        """
        person_a = _unit_vec(1)
        person_b = _unit_vec(9999)  # orthogonal-ish to person_a

        mock_emb.side_effect = [person_a, person_b]

        with pytest.raises(ValueError, match="same person"):
            register_employee("EMP_MIX", "Mixed Batch", [FAKE_IMG, FAKE_IMG], session)

        # No employee or embedding rows must remain
        emp = session.exec(
            select(Employee).where(Employee.employee_id == "EMP_MIX")
        ).first()
        assert emp is None

        embeddings = session.exec(select(FaceEmbedding)).all()
        assert len(embeddings) == 0

    @patch("app.services.face_service.get_face_embedding")
    def test_register_same_person_multiple_images_succeeds(self, mock_emb, session):
        """Three images of the same person (identical embedding) must succeed."""
        same_person = _unit_vec(42)
        mock_emb.return_value = same_person  # all images return the same vector

        resp = register_employee("EMP_SAME", "Same Person", [FAKE_IMG] * 3, session)
        assert resp.embeddings_stored == 3

        emp = session.exec(
            select(Employee).where(Employee.employee_id == "EMP_SAME")
        ).first()
        assert emp is not None


# ─── recognize_face ───────────────────────────────────────────────────────────


class TestRecognizeFace:

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_exact_match_returns_recognized_true(
        self, mock_emb, session, registered_employee, fake_embedding
    ):
        """Same embedding as stored → recognized=True with correct employee."""
        mock_emb.return_value = fake_embedding
        resp = recognize_face(FAKE_IMG, session)
        assert resp.recognized is True
        assert resp.employee_id == "EMP001"
        assert resp.name == "Alice Smith"
        assert resp.similarity_score is not None

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_dissimilar_face_returns_recognized_false(
        self, mock_emb, session, registered_employee
    ):
        """A face with low similarity → recognized=False."""
        mock_emb.return_value = _unit_vec(9999)  # orthogonal-ish
        resp = recognize_face(FAKE_IMG, session)
        assert resp.recognized is False

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_empty_db_returns_not_recognized(self, mock_emb, session):
        """Empty employee database → recognized=False, no error."""
        mock_emb.return_value = _unit_vec(1)
        resp = recognize_face(FAKE_IMG, session)
        assert resp.recognized is False
        assert "No employees" in resp.message

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_returns_similarity_score_on_no_match(
        self, mock_emb, session, registered_employee
    ):
        """Even when not recognized, similarity_score must be a float (not None)."""
        mock_emb.return_value = _unit_vec(9999)
        resp = recognize_face(FAKE_IMG, session)
        assert resp.similarity_score is not None
        assert isinstance(resp.similarity_score, float)

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_face_detection_error_propagates(self, mock_emb, session):
        """FaceDetectionError from get_face_embedding propagates to caller."""
        mock_emb.side_effect = FaceDetectionError("No face.")
        with pytest.raises(FaceDetectionError):
            recognize_face(FAKE_IMG, session)

    @patch("app.services.face_service.get_face_embedding")
    def test_recognize_score_is_rounded_to_four_decimals(
        self, mock_emb, session, registered_employee, fake_embedding
    ):
        """Similarity score in response must be rounded to 4 decimal places."""
        mock_emb.return_value = fake_embedding
        resp = recognize_face(FAKE_IMG, session)
        # Check it's not a raw float with excessive precision
        assert resp.similarity_score == round(resp.similarity_score, 4)


# ─── get_employee_info ────────────────────────────────────────────────────────


class TestGetEmployeeInfo:

    def test_get_info_existing_employee(self, session, registered_employee):
        """Returns correct name, employee_id, and embedding count."""
        info = get_employee_info("EMP001", session)
        assert info.employee_id == "EMP001"
        assert info.name == "Alice Smith"
        assert info.embeddings_count == 1

    def test_get_info_nonexistent_raises_value_error(self, session):
        """Unknown employee_id raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            get_employee_info("GHOST", session)

    @patch("app.services.face_service.get_face_embedding")
    def test_get_info_after_multiple_registrations_shows_correct_count(
        self, mock_emb, session
    ):
        """Employee info reflects the actual number of stored embeddings."""
        mock_emb.return_value = _unit_vec(10)
        register_employee("EMP500", "Jack", [FAKE_IMG] * 5, session)
        info = get_employee_info("EMP500", session)
        assert info.embeddings_count == 5

    def test_get_info_registered_at_is_not_none(self, session, registered_employee):
        """registered_at timestamp must be populated."""
        info = get_employee_info("EMP001", session)
        assert info.registered_at is not None


# ─── delete_employee ──────────────────────────────────────────────────────────


class TestDeleteEmployee:

    def test_delete_existing_removes_employee_and_embeddings(
        self, session, registered_employee
    ):
        """After deletion, employee row and embedding rows are gone."""
        resp = delete_employee("EMP001", session)
        assert resp.employee_id == "EMP001"
        assert resp.embeddings_deleted == 1

        emp = session.exec(
            select(Employee).where(Employee.employee_id == "EMP001")
        ).first()
        assert emp is None

        embeddings = session.exec(select(FaceEmbedding)).all()
        assert len(embeddings) == 0

    def test_delete_nonexistent_raises_value_error(self, session):
        """Deleting a non-existent employee raises ValueError."""
        with pytest.raises(ValueError, match="not found"):
            delete_employee("NOBODY", session)

    @patch("app.services.face_service.get_face_embedding")
    def test_delete_cascades_all_embeddings(self, mock_emb, session):
        """Deleting an employee with 5 embeddings removes all 5."""
        mock_emb.return_value = _unit_vec(10)
        register_employee("EMP600", "Karen", [FAKE_IMG] * 5, session)
        resp = delete_employee("EMP600", session)
        assert resp.embeddings_deleted == 5

        remaining = session.exec(select(FaceEmbedding)).all()
        assert len(remaining) == 0

    @patch("app.services.face_service.get_face_embedding")
    def test_delete_does_not_affect_other_employees(self, mock_emb, session):
        """Deleting EMP_A must not remove EMP_B's data."""
        mock_emb.return_value = _unit_vec(10)
        register_employee("EMP_A", "Alpha", [FAKE_IMG], session)
        mock_emb.return_value = _unit_vec(20)
        register_employee("EMP_B", "Beta", [FAKE_IMG], session)

        delete_employee("EMP_A", session)

        emp_b = session.exec(
            select(Employee).where(Employee.employee_id == "EMP_B")
        ).first()
        assert emp_b is not None
        emb_b = session.exec(
            select(FaceEmbedding).where(FaceEmbedding.employee_db_id == emp_b.id)
        ).all()
        assert len(emb_b) == 1

    def test_delete_response_contains_message(self, session, registered_employee):
        """DeleteResponse.message must be non-empty."""
        resp = delete_employee("EMP001", session)
        assert resp.message and len(resp.message) > 0
