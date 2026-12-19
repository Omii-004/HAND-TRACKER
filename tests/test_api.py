"""Integration tests for VISIO FastAPI REST and WebSocket endpoints."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from app import create_app
from fastapi.testclient import TestClient
from visio.config import Settings


def _make_client(tmp_path: Path, max_bytes: int = 10 * 1024 * 1024) -> TestClient:
    cfg = Settings(
        models_dir=tmp_path,
        cnn_model_path=tmp_path / "cnn.onnx",
        cnn_meta_path=tmp_path / "meta.json",
        hand_landmarker_path=tmp_path / "hand.task",
        pose_model_path=tmp_path / "pose.pkl",
        motion_model_path=tmp_path / "motion.pkl",
        max_upload_bytes=max_bytes,
    )
    return TestClient(create_app(cfg))


def _sample_png_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_and_analyze_image_validation(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["models"]["cnn_classifier"] is False

        ok_resp = client.post(
            "/api/analyze/image",
            files={"file": ("sample.png", _sample_png_bytes(), "image/png")},
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["width"] == 64 and body["height"] == 64
        assert body["classification"]["status"] == "unavailable"
        assert body["hands"] == []

        bad_type = client.post(
            "/api/analyze/image", files={"file": ("note.txt", b"hello", "text/plain")}
        )
        assert bad_type.status_code == 415

        bad_img = client.post(
            "/api/analyze/image", files={"file": ("bad.png", b"not-a-png", "image/png")}
        )
        assert bad_img.status_code == 400

    with _make_client(tmp_path, max_bytes=10) as small_client:
        too_big = small_client.post(
            "/api/analyze/image",
            files={"file": ("sample.png", _sample_png_bytes(), "image/png")},
        )
        assert too_big.status_code == 413


def test_live_websocket_lifecycle(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        with client.websocket_connect("/ws/live?classify=true&draw=true") as ws:
            ws.send_bytes(_sample_png_bytes())
            data = ws.receive_json()
            assert data["hands"] == []
            assert data["classification"]["status"] == "unavailable"
            assert "annotated_frame_b64" in data

            ws.send_bytes(b"corrupted")
            err = ws.receive_json()
            assert err == {"error": "Invalid frame payload."}
