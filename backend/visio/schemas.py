"""Versioned shared schemas for VISIO inference engines and API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0.0"
PredictionStatus = Literal["predicted", "rejected", "unavailable"]


class ClassificationItem(BaseModel):
    """Single class prediction with calibrated or softmax confidence."""

    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class ClassificationResult(BaseModel):
    """Structured CNN classification output with explicit uncertainty state."""

    status: PredictionStatus
    top_label: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: list[ClassificationItem] = Field(default_factory=list)
    model_version: str | None = None
    reason: str | None = None


class HandResult(BaseModel):
    """Structured hand tracking, static pose, and dynamic motion output."""

    handedness: str
    pose: str
    fingers_up: list[int]
    motion: str | None = None


class ImageAnalysisResponse(BaseModel):
    """Response payload for static image analysis."""

    schema_version: str = SCHEMA_VERSION
    width: int
    height: int
    classification: ClassificationResult
    hands: list[HandResult] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service health and model availability report."""

    status: str
    schema_version: str = SCHEMA_VERSION
    models: dict[str, bool]
