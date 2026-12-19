"""Unit and regression tests for shared landmark features and GestureDetector."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from visio.hand_interaction.features import compute_palm_scale, extract_landmark_features

from src.gesture_detector import GestureDetector


@dataclass
class DummyLandmark:
    x: float
    y: float


def _make_hand(
    offset_x: float = 0.2, offset_y: float = 0.3, scale: float = 1.0
) -> list[DummyLandmark]:
    base = [
        DummyLandmark(offset_x + i * 0.01 * scale, offset_y + i * 0.015 * scale) for i in range(21)
    ]
    # Ensure middle MCP (index 9) is distinct from wrist (index 0)
    base[9] = DummyLandmark(offset_x + 0.0 * scale, offset_y - 0.1 * scale)
    return base


def test_translation_and_scale_invariance() -> None:
    hand_a = _make_hand(offset_x=0.1, offset_y=0.2, scale=1.0)
    hand_b = _make_hand(offset_x=0.6, offset_y=0.7, scale=2.5)

    feats_a = extract_landmark_features(hand_a)
    feats_b = extract_landmark_features(hand_b)

    assert len(feats_a) == 42
    assert feats_a == pytest.approx(feats_b, abs=1e-6)


def test_rejects_incomplete_or_nonfinite_landmarks() -> None:
    with pytest.raises(ValueError, match="Expected 21 landmarks"):
        extract_landmark_features(_make_hand()[:20])

    bad_hand = _make_hand()
    bad_hand[5] = DummyLandmark(float("nan"), 0.5)
    with pytest.raises(ValueError, match="Non-finite coordinates"):
        compute_palm_scale(bad_hand)


def test_gesture_detector_missing_model_and_empty_hand(tmp_path) -> None:
    detector = GestureDetector(model_path=str(tmp_path / "missing.pkl"))
    assert detector.ml_active is False

    label, fingers = detector.detect(None, 640, 480)
    assert label == "No Hand"
    assert fingers == [0, 0, 0, 0, 0]

    label_u, _ = detector.detect(_make_hand(), 640, 480)
    assert label_u == "Unknown"


def test_gesture_detector_uses_normalized_features() -> None:
    class SpyModel:
        def __init__(self) -> None:
            self.received: list[list[float]] = []

        def predict(self, x: list[list[float]]) -> list[str]:
            self.received = x
            return ["Open Palm"]

    detector = GestureDetector(model_path="nonexistent.pkl")
    spy = SpyModel()
    detector.model = spy
    detector.ml_active = True

    hand = _make_hand(offset_x=0.4, offset_y=0.5, scale=1.5)
    label, fingers = detector.detect(hand, 640, 480, "Right")

    assert label == "Open Palm"
    assert len(fingers) == 5
    assert spy.received[0] == pytest.approx(extract_landmark_features(hand), abs=1e-6)
