"""Shared landmark feature extraction for training and inference."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

EXPECTED_LANDMARK_COUNT = 21
WRIST_INDEX = 0
PALM_REF_INDEX = 9


class LandmarkLike(Protocol):
    """Minimal protocol for a MediaPipe-style 2D/3D landmark."""

    x: float
    y: float


def _validate_landmarks(hand_landmarks: Sequence[LandmarkLike]) -> None:
    if len(hand_landmarks) != EXPECTED_LANDMARK_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_LANDMARK_COUNT} landmarks, got {len(hand_landmarks)}."
        )
    for idx, lm in enumerate(hand_landmarks):
        if not (math.isfinite(lm.x) and math.isfinite(lm.y)):
            raise ValueError(f"Non-finite coordinates at landmark index {idx}.")


def compute_palm_scale(
    hand_landmarks: Sequence[LandmarkLike],
    wrist_idx: int = WRIST_INDEX,
    palm_ref_idx: int = PALM_REF_INDEX,
) -> float:
    """Return Euclidean distance between wrist and palm reference landmark."""
    _validate_landmarks(hand_landmarks)
    wrist = hand_landmarks[wrist_idx]
    ref = hand_landmarks[palm_ref_idx]
    scale = math.hypot(ref.x - wrist.x, ref.y - wrist.y)
    return max(scale, 1e-6)


def extract_landmark_features(
    hand_landmarks: Sequence[LandmarkLike],
    wrist_idx: int = WRIST_INDEX,
    palm_ref_idx: int = PALM_REF_INDEX,
) -> list[float]:
    """Extract wrist-centered, palm-scale-normalized (x, y) landmark features."""
    scale = compute_palm_scale(
        hand_landmarks, wrist_idx=wrist_idx, palm_ref_idx=palm_ref_idx
    )
    wrist = hand_landmarks[wrist_idx]
    features: list[float] = []
    for lm in hand_landmarks:
        features.append((lm.x - wrist.x) / scale)
        features.append((lm.y - wrist.y) / scale)
    return features
