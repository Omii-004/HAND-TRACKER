"""ONNX Runtime CPU image classification engine."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from visio.preprocessing import preprocess_for_cnn
from visio.schemas import ClassificationItem, ClassificationResult

logger = logging.getLogger(__name__)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class CNNClassifierEngine:
    """Lazy-loaded ONNX image classifier using CPUExecutionProvider."""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path,
        input_size: int = 224,
        confidence_threshold: float = 0.50,
        top_k: int = 3,
    ) -> None:
        self.model_path = Path(model_path)
        self.meta_path = Path(meta_path)
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self._session: Any | None = None
        self._input_name: str = ""
        self._labels: list[str] = []
        self._model_version: str | None = None

    def is_available(self) -> bool:
        """Return True if ONNX weights and metadata files exist on disk."""
        return self.model_path.is_file() and self.meta_path.is_file()

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if not self.is_available():
            return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._labels = list(meta["labels"])
            self._model_version = str(meta.get("model_version", "unknown"))
            self.input_size = int(meta.get("input_size", self.input_size))
            self._session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            return True
        except Exception as exc:
            logger.error("Failed to load CNN ONNX model: %s", exc)
            self._session = None
            return False

    def predict(self, bgr_image: np.ndarray) -> ClassificationResult:
        """Classify a BGR image and expose confidence/rejection status."""
        if not self._ensure_loaded() or self._session is None:
            return ClassificationResult(
                status="unavailable", reason="CNN model or metadata not available."
            )
        tensor = preprocess_for_cnn(bgr_image, self.input_size)
        outputs = self._session.run(None, {self._input_name: tensor})
        logits = np.asarray(outputs[0], dtype=np.float32)
        valid_shape = logits.ndim == 2 and logits.shape[1] == len(self._labels)
        if not valid_shape or not np.isfinite(logits).all():
            return ClassificationResult(
                status="unavailable",
                model_version=self._model_version,
                reason="Invalid model output shape or non-finite logits.",
            )
        probs = _softmax(logits[0])
        top_indices = np.argsort(probs)[::-1][: self.top_k]
        top_k = [
            ClassificationItem(label=self._labels[i], confidence=float(probs[i]))
            for i in top_indices
        ]
        best = top_k[0]
        if best.confidence < self.confidence_threshold:
            return ClassificationResult(
                status="rejected",
                top_label=None,
                confidence=best.confidence,
                top_k=top_k,
                model_version=self._model_version,
                reason="Top confidence below threshold.",
            )
        return ClassificationResult(
            status="predicted",
            top_label=best.label,
            confidence=best.confidence,
            top_k=top_k,
            model_version=self._model_version,
        )
