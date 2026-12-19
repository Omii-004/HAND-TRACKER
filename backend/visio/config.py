"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for VISIO backend and inference engines."""

    model_config = SettingsConfigDict(env_prefix="VISIO_", env_file=".env", extra="ignore")

    app_name: str = "VISIO Visual Intelligence"
    log_level: str = "INFO"
    models_dir: Path = Path("models")
    cnn_model_path: Path = Path("models/visio_cnn.onnx")
    cnn_meta_path: Path = Path("models/visio_cnn_meta.json")
    cnn_input_size: int = 224
    cnn_confidence_threshold: float = 0.50
    hand_landmarker_path: Path = Path("models/hand_landmarker.task")
    pose_model_path: Path = Path("models/pose_model.pkl")
    motion_model_path: Path = Path("models/motion_model.pkl")
    max_upload_bytes: int = 10 * 1024 * 1024
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
