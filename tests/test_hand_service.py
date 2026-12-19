"""Unit tests for HandInteractionService fallback and frame processing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from visio.hand_interaction.service import HandInteractionService


def test_service_unavailable_returns_empty_without_crash(tmp_path: Path) -> None:
    svc = HandInteractionService(
        landmarker_path=tmp_path / "missing.task",
        pose_model_path=tmp_path / "pose.pkl",
        motion_model_path=tmp_path / "motion.pkl",
    )
    assert svc.is_available() is False
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    hands, out = svc.process_frame(img, track_motion=True, draw=False)
    assert hands == []
    assert out is img
    svc.close()
