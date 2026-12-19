"""Unit tests for MotionDetector and SystemController safety."""

from __future__ import annotations

import pytest
from visio.hand_interaction.motion_features import extract_motion_features

from src.motion_detector import MotionDetector
from src.system_controller import SystemController


def _make_swipe(step_x: float, count: int = 30) -> list[tuple[float, float]]:
    return [(100.0 + i * step_x, 100.0) for i in range(count)]


def test_motion_features_scale_invariance() -> None:
    f1 = extract_motion_features(_make_swipe(2.0), _make_swipe(4.0), palm_scale=50.0)
    f2 = extract_motion_features(_make_swipe(4.0), _make_swipe(8.0), palm_scale=100.0)
    assert len(f1) == 120
    assert f1 == pytest.approx(f2, abs=1e-6)


def test_motion_detector_deadzone_and_confidence_gate(tmp_path) -> None:
    class LowConfModel:
        def predict(self, _x: list[list[float]]) -> list[str]:
            return ["Swipe Right"]

        def predict_proba(self, _x: list[list[float]]) -> list[list[float]]:
            return [[0.40, 0.60]]

    detector = MotionDetector(model_path=str(tmp_path / "missing.pkl"), min_confidence=0.75)
    assert detector.detect_motion(_make_swipe(5.0), _make_swipe(5.0), palm_scale=100.0) is None

    detector.model = LowConfModel()
    detector.ml_active = True
    # Below deadzone: total x displacement = 2.9 < 100 * 0.25
    assert detector.detect_motion(_make_swipe(0.1), _make_swipe(0.1), palm_scale=100.0) is None
    # Above deadzone, but confidence 0.60 < 0.75
    assert detector.detect_motion(_make_swipe(5.0), _make_swipe(5.0), palm_scale=100.0) is None


def test_system_controller_disabled_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakePyAutoGUI:
        class FailSafeException(Exception):
            pass

        def __init__(self) -> None:
            self.pressed: list[str] = []

        def press(self, key: str) -> None:
            self.pressed.append(key)

        def hotkey(self, *_keys: str) -> None:
            pass

    ctrl = SystemController(enabled=False)
    monkeypatch.setattr(ctrl, "_load_pyautogui", lambda: pytest.fail("Should not load when off"))
    ctrl.trigger_action("Swipe Right")

    fake_pg = FakePyAutoGUI()
    ctrl.enabled = True
    ctrl._pyautogui = fake_pg
    ctrl.trigger_action(">>> Swipe Right")
    assert fake_pg.pressed == ["right"]
