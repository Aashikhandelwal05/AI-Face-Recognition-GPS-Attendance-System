"""
app/ai/face_model.py
─────────────────────
InsightFace model wrapper (buffalo_l, ONNX Runtime backend).

Responsibilities:
  1. Load the pretrained buffalo_l model once at startup.
  2. Detect faces in an image and return aligned embedding vectors.
  3. Enforce "exactly one face" constraint for both registration and attendance.

The model is NOT fine-tuned — it is used as-is for embedding generation.
Buffalo_l produces 512-dimensional float32 embedding vectors.
"""

import io
import logging
from functools import lru_cache
from typing import List

import cv2
import insightface
import numpy as np
from insightface.app import FaceAnalysis

logger = logging.getLogger(__name__)


# ─── Exceptions ───────────────────────────────────────────────────────────────


class FaceDetectionError(Exception):
    """Raised when the face detector finds zero or more-than-one face."""


# ─── Model loader ─────────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _load_model() -> FaceAnalysis:
    """
    Load and prepare the InsightFace buffalo_l model.

    The model is downloaded to ~/.insightface on first run and cached
    locally for subsequent starts. @lru_cache ensures it is loaded
    exactly once per process.

    Returns:
        A prepared FaceAnalysis instance ready for inference.
    """
    logger.info("Loading InsightFace buffalo_l model …")
    model = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"],  # Switch to CUDAExecutionProvider for GPU
    )
    # det_size: detection resolution — 640×640 balances speed and accuracy
    model.prepare(ctx_id=0, det_size=(640, 640))
    logger.info("InsightFace model ready.")
    return model


# ─── Public API ───────────────────────────────────────────────────────────────


def get_face_embedding(image_bytes: bytes) -> np.ndarray:
    """
    Detect exactly one face in *image_bytes* and return its 512-dim embedding.

    Args:
        image_bytes: Raw bytes of a JPEG / PNG / BMP image.

    Returns:
        A 512-dimensional float32 NumPy array (the face embedding).

    Raises:
        FaceDetectionError: If zero faces or more than one face are detected.
        ValueError: If the image cannot be decoded.
    """
    # Decode image bytes → BGR NumPy array (OpenCV convention)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Make sure it is a valid JPEG or PNG.")

    model = _load_model()
    faces = model.get(img)

    if len(faces) == 0:
        raise FaceDetectionError(
            "No face detected in the image. "
            "Please ensure the photo is well-lit and the face is clearly visible."
        )
    if len(faces) > 1:
        raise FaceDetectionError(
            f"{len(faces)} faces detected in the image. "
            "Please provide a photo with exactly one face."
        )

    # faces[0].embedding is the normed 512-dim float32 vector
    embedding: np.ndarray = faces[0].embedding
    return embedding


def compare_embeddings(
    query: np.ndarray,
    candidates: List[np.ndarray],
    threshold: float,
) -> tuple[int, float] | tuple[None, float]:
    """
    Find the best matching embedding from *candidates* using cosine similarity.

    InsightFace embeddings are L2-normalised, so cosine similarity reduces to
    a simple dot product.

    Args:
        query:      512-dim embedding to look up.
        candidates: List of stored embeddings to compare against.
        threshold:  Minimum similarity score to count as a match.

    Returns:
        (best_index, best_score) if the best match exceeds *threshold*.
        (None, best_score)       if no match reaches the threshold.
    """
    if not candidates:
        return None, 0.0

    # Normalise query (defensive — InsightFace already returns normed vectors)
    query_norm = query / (np.linalg.norm(query) + 1e-10)

    best_index: int = -1
    best_score: float = -1.0

    for i, candidate in enumerate(candidates):
        cand_norm = candidate / (np.linalg.norm(candidate) + 1e-10)
        score = float(np.dot(query_norm, cand_norm))
        if score > best_score:
            best_score = score
            best_index = i

    if best_score >= threshold:
        return best_index, best_score
    return None, best_score
