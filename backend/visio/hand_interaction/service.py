"""Headless hand-tracking and gesture service for REST and WebSocket APIs."""

from __future__ import annotations

import logging
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from src.gesture_detector import GestureDetector
from src.hand_tracker import HandTracker
from src.motion_detector import MotionDetector
from src.utils import draw_hand, draw_movement_trail
from visio.preprocessing import validate_bgr_image
from visio.schemas import HandResult

logger = logging.getLogger(__name__)
FINGERTIP_IDS = (4, 8, 12, 16, 20)


class HandInteractionService:
    """Thread-safe/per-session hand tracker, pose classifier, and motion recognizer."""

    def __init__(
        self,
        landmarker_path: Path,
        pose_model_path: Path,
        motion_model_path: Path,
    ) -> None:
        self.landmarker_path = Path(landmarker_path)
        self.pose_model_path = Path(pose_model_path)
        self.motion_model_path = Path(motion_model_path)
        self._tracker: HandTracker | None = None
        self._gesture: GestureDetector | None = None
        self._motion: MotionDetector | None = None
        self._init_failed = False
        self._history: dict[str, dict[int, deque[tuple[int, int]]]] = {
            lbl: {fid: deque(maxlen=30) for fid in FINGERTIP_IDS} for lbl in ("Left", "Right")
        }

    def is_available(self) -> bool:
        return self.landmarker_path.is_file()

    def _ensure_loaded(self) -> bool:
        if self._tracker is not None:
            return True
        if self._init_failed or not self.is_available():
            return False
        try:
            self._tracker = HandTracker(str(self.landmarker_path))
            self._gesture = GestureDetector(str(self.pose_model_path))
            self._motion = MotionDetector(str(self.motion_model_path), cooldown_seconds=2.0)
            return True
        except Exception as exc:
            logger.error("HandInteractionService init failed: %s", exc)
            self._init_failed = True
            return False

    def process_frame(
        self, bgr_image: np.ndarray, track_motion: bool = False, draw: bool = False
    ) -> tuple[list[HandResult], np.ndarray]:
        validate_bgr_image(bgr_image)
        if not self._ensure_loaded() or self._tracker is None:
            return [], bgr_image

        h, w, _ = bgr_image.shape
        out_frame = bgr_image.copy() if draw else bgr_image
        result: Any = self._tracker.detect(bgr_image)
        hands_out: list[HandResult] = []
        seen: set[str] = set()

        if result.hand_landmarks and result.handedness:
            for hand, handed in zip(result.hand_landmarks, result.handedness):
                label = str(handed[0].category_name)
                seen.add(label)
                if draw:
                    out_frame = draw_hand(out_frame, hand, w, h)
                pose, fingers = self._gesture.detect(hand, w, h, label)  # type: ignore[union-attr]
                motion_label: str | None = None
                if track_motion and label in self._history and self._motion is not None:
                    for idx, fid in enumerate(FINGERTIP_IDS):
                        pt = (int(hand[fid].x * w), int(hand[fid].y * h))
                        if fid in (4, 8) or fingers[idx] == 1:
                            self._history[label][fid].append(pt)
                        else:
                            self._history[label][fid].clear()
                    palm_px = math.hypot((hand[9].x - hand[0].x) * w, (hand[9].y - hand[0].y) * h)
                    motion_label = self._motion.detect_motion(
                        self._history[label][4], self._history[label][8], palm_scale=palm_px
                    )
                hands_out.append(
                    HandResult(
                        handedness=label, pose=pose, fingers_up=fingers, motion=motion_label
                    )
                )

        for label in ("Left", "Right"):
            if label not in seen:
                for fid in FINGERTIP_IDS:
                    self._history[label][fid].clear()
        if draw and track_motion:
            out_frame = draw_movement_trail(out_frame, self._history)
        return hands_out, out_frame

    def close(self) -> None:
        if self._tracker is not None:
            self._tracker.close()
            self._tracker = None
