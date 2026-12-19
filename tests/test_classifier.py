"""Unit tests for CNNClassifierEngine availability, rejection, and prediction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from visio.engines.classifier import CNNClassifierEngine


def test_classifier_unavailable_when_files_missing(tmp_path: Path) -> None:
    engine = CNNClassifierEngine(tmp_path / "missing.onnx", tmp_path / "missing.json")
    assert engine.is_available() is False
    result = engine.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert result.status == "unavailable"
    assert result.top_label is None


def test_classifier_prediction_and_rejection(tmp_path: Path, monkeypatch) -> None:
    model_path, meta_path = tmp_path / "m.onnx", tmp_path / "m.json"
    model_path.write_bytes(b"stub")
    meta_path.write_text(json.dumps({"labels": ["cat", "dog"], "model_version": "0.1"}))

    class FakeSession:
        def __init__(self, logits: list[float]) -> None:
            self._logits = logits

        def get_inputs(self):
            return [type("Inp", (), {"name": "input"})()]

        def run(self, _out, feed: dict[str, np.ndarray]):
            assert feed["input"].shape == (1, 3, 224, 224)
            return [np.array([self._logits], dtype=np.float32)]

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr("onnxruntime.InferenceSession", lambda *a, **k: FakeSession([4.0, 0.5]))
    engine = CNNClassifierEngine(model_path, meta_path, confidence_threshold=0.7)
    res = engine.predict(img)
    assert res.status == "predicted" and res.top_label == "cat" and res.confidence > 0.9

    engine._session = FakeSession([0.1, 0.0])  # ~0.525 < 0.7 threshold
    rejected = engine.predict(img)
    assert rejected.status == "rejected" and rejected.top_label is None
