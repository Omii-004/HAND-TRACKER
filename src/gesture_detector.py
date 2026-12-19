import logging
import warnings
from collections.abc import Sequence

import joblib
from visio.hand_interaction.features import LandmarkLike, extract_landmark_features

# Suppress sklearn version warnings for a clean terminal
warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)


class GestureDetector:
    """Static hand pose classifier combining finger-state heuristics and ML."""

    def __init__(self, model_path: str = "models/pose_model.pkl") -> None:
        logger.info("Initializing ML Gesture Classifier from %s", model_path)
        try:
            self.model = joblib.load(model_path)
            self.ml_active = True
        except FileNotFoundError:
            logger.warning("Could not find %s. Falling back to Unknown.", model_path)
            self.model = None
            self.ml_active = False

    def detect(
        self,
        hand_landmarks: Sequence[LandmarkLike] | None,
        w: int,
        h: int,
        hand_label: str = "Right",
    ) -> tuple[str, list[int]]:
        if not hand_landmarks or len(hand_landmarks) < 21:
            return "No Hand", [0, 0, 0, 0, 0]

        # -------------------------
        # 1. CALCULATE WHICH FINGERS ARE UP (Required for Main.py Trails)
        # -------------------------
        pts = [(lm.x * w, lm.y * h) for lm in hand_landmarks]
        fingers = []

        if hand_label == "Right":
            fingers.append(1 if pts[4][0] > pts[3][0] else 0)
        else:
            fingers.append(1 if pts[4][0] < pts[3][0] else 0)

        tip_ids = [8, 12, 16, 20]
        lower_ids = [6, 10, 14, 18]

        for tip, low in zip(tip_ids, lower_ids):
            fingers.append(1 if pts[tip][1] < pts[low][1] else 0)

        # -------------------------
        # 2. ML GESTURE CLASSIFICATION
        # -------------------------
        if not self.ml_active:
            return "Unknown", fingers

        try:
            features = extract_landmark_features(hand_landmarks)
            gesture_name = str(self.model.predict([features])[0])
        except (ValueError, RuntimeError, IndexError) as exc:
            logger.warning("Gesture inference failed: %s", exc)
            return "Unknown", fingers

        return gesture_name, fingers
