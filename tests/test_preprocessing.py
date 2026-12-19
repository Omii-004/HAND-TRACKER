"""Unit tests for image decoding and CNN preprocessing."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from visio.preprocessing import decode_image_bytes, preprocess_for_cnn


def test_decode_and_preprocess_rectangular_image() -> None:
    bgr = np.zeros((120, 240, 3), dtype=np.uint8)
    bgr[:, :] = (0, 0, 255)  # Pure red in BGR -> (255, 0, 0) in RGB
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok

    decoded = decode_image_bytes(encoded.tobytes())
    assert decoded.shape == (120, 240, 3)

    tensor = preprocess_for_cnn(decoded, input_size=224)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    # Center pixel must reflect red channel > blue channel after BGR->RGB conversion
    assert tensor[0, 0, 112, 112] > tensor[0, 2, 112, 112]
    # Top padding row stays zero-padded (normalized black = -mean / std)
    assert tensor[0, 0, 0, 0] == pytest.approx(-0.485 / 0.229, abs=1e-4)


def test_rejects_corrupted_bytes_and_invalid_channels() -> None:
    with pytest.raises(ValueError, match="Empty image payload"):
        decode_image_bytes(b"")

    with pytest.raises(ValueError, match="Invalid or corrupted"):
        decode_image_bytes(b"not-an-image")

    gray = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected 3-channel"):
        preprocess_for_cnn(gray)
