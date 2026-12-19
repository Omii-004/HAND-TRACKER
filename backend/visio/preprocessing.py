"""Explicit, reproducible image decoding and CNN preprocessing."""

from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def validate_bgr_image(image: np.ndarray) -> None:
    """Validate that an array is a non-empty 3-channel BGR image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image array is empty or invalid.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel (H, W, 3) image, got shape {image.shape}.")


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into a validated 3-channel BGR numpy array."""
    if not raw_bytes:
        raise ValueError("Empty image payload.")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid or corrupted image file.")
    validate_bgr_image(image)
    return image


def letterbox_resize(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize preserving aspect ratio and zero-pad to a square (target_size, target_size)."""
    if target_size <= 0:
        raise ValueError("target_size must be positive.")
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((target_size, target_size, 3), dtype=resized.dtype)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def preprocess_for_cnn(bgr_image: np.ndarray, input_size: int = 224) -> np.ndarray:
    """Convert BGR image to normalized NCHW float32 tensor for CNN/ONNX inference."""
    validate_bgr_image(bgr_image)
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    squared = letterbox_resize(rgb, input_size)
    normalized = (squared.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
