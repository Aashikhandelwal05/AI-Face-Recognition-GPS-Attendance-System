import logging
from functools import lru_cache
from typing import List

import cv2
import numpy as np
from insightface.app import FaceAnalysis

logger = logging.getLogger(__name__)


class FaceDetectionError(Exception):
    """Raised when the image doesn't contain exactly one face."""


@lru_cache(maxsize=1)
def _load_model() -> FaceAnalysis:
    logger.info("Loading InsightFace buffalo_l model …")
    model = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"],  # switch to CUDAExecutionProvider for GPU
    )
    model.prepare(ctx_id=0, det_size=(640, 640))
    logger.info("InsightFace model ready.")
    return model


def get_face_embedding(image_bytes: bytes) -> np.ndarray:
    """
    Detect exactly one face in the image and return its 512-dim embedding.
    Raises FaceDetectionError if zero or multiple faces are found.
    """
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Make sure it is a valid JPEG or PNG.")

    faces = _load_model().get(img)

    if len(faces) == 0:
        raise FaceDetectionError(
            "No face detected. Make sure the photo is well-lit and the face is clearly visible."
        )
    if len(faces) > 1:
        raise FaceDetectionError(
            f"{len(faces)} faces detected. Please provide a photo with exactly one face."
        )

    return faces[0].embedding


def compare_embeddings(
    query: np.ndarray,
    candidates: List[np.ndarray],
    threshold: float,
) -> tuple[int, float] | tuple[None, float]:
    """
    Find the best cosine-similarity match for query among candidates.
    InsightFace embeddings are L2-normalised so dot product == cosine similarity.
    Returns (best_index, score) if score >= threshold, else (None, score).
    """
    if not candidates:
        return None, 0.0

    query_norm = query / (np.linalg.norm(query) + 1e-10)

    best_index, best_score = -1, -1.0
    for i, candidate in enumerate(candidates):
        cand_norm = candidate / (np.linalg.norm(candidate) + 1e-10)
        score = float(np.dot(query_norm, cand_norm))
        if score > best_score:
            best_score = score
            best_index = i

    if best_score >= threshold:
        return best_index, best_score
    return None, best_score
