"""FastAPI application entrypoint for VISIO REST and WebSocket endpoints."""

from __future__ import annotations

import base64
import logging
from contextlib import asynccontextmanager

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from visio.config import Settings, get_settings
from visio.engines.classifier import CNNClassifierEngine
from visio.hand_interaction.service import HandInteractionService
from visio.preprocessing import decode_image_bytes
from visio.schemas import SCHEMA_VERSION, HealthResponse, ImageAnalysisResponse

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
logger = logging.getLogger(__name__)


def _build_hand_service(cfg: Settings) -> HandInteractionService:
    return HandInteractionService(
        cfg.hand_landmarker_path, cfg.pose_model_path, cfg.motion_model_path
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the VISIO FastAPI application."""
    cfg = settings or get_settings()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))
    classifier = CNNClassifierEngine(
        cfg.cnn_model_path, cfg.cnn_meta_path, cfg.cnn_input_size, cfg.cnn_confidence_threshold
    )
    hand_service = _build_hand_service(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        hand_service.close()

    app = FastAPI(title=cfg.app_name, version=SCHEMA_VERSION, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            models={
                "cnn_classifier": classifier.is_available(),
                "hand_landmarker": hand_service.is_available(),
                "pose_model": cfg.pose_model_path.is_file(),
                "motion_model": cfg.motion_model_path.is_file(),
            },
        )

    @app.post("/api/analyze/image", response_model=ImageAnalysisResponse)
    async def analyze_image(file: UploadFile = File(...)) -> ImageAnalysisResponse:
        if file.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=415, detail="Unsupported image format.")
        raw = await file.read(cfg.max_upload_bytes + 1)
        if len(raw) > cfg.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds maximum upload size.")
        try:
            bgr = decode_image_bytes(raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        cls_res = await run_in_threadpool(classifier.predict, bgr)
        hands, _ = await run_in_threadpool(hand_service.process_frame, bgr, False, False)
        h, w, _ = bgr.shape
        return ImageAnalysisResponse(width=w, height=h, classification=cls_res, hands=hands)

    @app.websocket("/ws/live")
    async def live_vision(
        ws: WebSocket, track_motion: bool = True, classify: bool = False, draw: bool = True
    ) -> None:
        await ws.accept()
        ws_hands = _build_hand_service(cfg)
        try:
            while True:
                raw = await ws.receive_bytes()
                if len(raw) > cfg.max_upload_bytes:
                    await ws.send_json({"error": "Frame exceeds maximum allowed size."})
                    continue
                try:
                    bgr = decode_image_bytes(raw)
                except ValueError:
                    await ws.send_json({"error": "Invalid frame payload."})
                    continue
                hands, out_frame = await run_in_threadpool(
                    ws_hands.process_frame, bgr, track_motion, draw
                )
                payload: dict[str, object] = {
                    "schema_version": SCHEMA_VERSION,
                    "hands": [h.model_dump() for h in hands],
                }
                if classify:
                    cls_res = await run_in_threadpool(classifier.predict, bgr)
                    payload["classification"] = cls_res.model_dump()
                if draw:
                    ok, enc = cv2.imencode(".jpg", out_frame)
                    if ok:
                        payload["annotated_frame_b64"] = base64.b64encode(enc.tobytes()).decode()
                await ws.send_json(payload)
        except WebSocketDisconnect:
            logger.info("Live Vision WebSocket disconnected.")
        finally:
            ws_hands.close()

    return app


app = create_app()
