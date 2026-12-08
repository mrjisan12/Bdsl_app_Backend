from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .predictor import LiveFrameSession, VideoSwinPredictionService
from .schemas import PredictionResponse, TextLookupRequest, TextLookupResponse

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"
SIGN_VIDEO_DIR = STATIC_DIR / "sign_videos"

CHECKPOINT_PATH = ARTIFACTS_DIR / "best_model.pt"
SPLIT_PATH = ARTIFACTS_DIR / "bdslw102_raw_splits.json"

app = FastAPI(
    title="BDSL Video Swin Backend",
    description="FastAPI backend for Bengali Sign Language prediction and text-to-sign video lookup.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

service: VideoSwinPredictionService | None = None
_inference_lock = asyncio.Lock()


def get_service() -> VideoSwinPredictionService:
    global service
    if service is None:
        service = VideoSwinPredictionService(
            checkpoint_path=CHECKPOINT_PATH,
            split_path=SPLIT_PATH,
            sign_video_dir=SIGN_VIDEO_DIR,
            num_classes=102,
            num_frames=32,
            image_size=224,
        )
    return service


@app.on_event("startup")
def warm_model() -> None:
    get_service()


@app.get("/")
def root():
    return {
        "name": "BDSL Video Swin Backend",
        "model": "Video Swin Transformer",
        "accuracy_note": "Best saved validation Top-1: around 94.73%",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    predictor = get_service()
    return {
        "status": "ok",
        "device": predictor.device_name,
        "num_frames": predictor.num_frames,
        "image_size": predictor.image_size,
        "labels": len(predictor.label_to_class),
        "sign_videos": len(predictor.sign_videos),
    }


@app.get("/api/v1/labels")
def labels():
    predictor = get_service()
    return {
        "labels": [
            {"label": int(label), "class_name": name}
            for label, name in sorted(predictor.label_to_class.items(), key=lambda item: int(item[0]))
        ]
    }


@app.post("/api/v1/predict/video", response_model=PredictionResponse)
async def predict_video(
    file: UploadFile = File(...),
    top_k: int = Query(default=5, ge=1, le=10),
):
    predictor = get_service()
    try:
        frames = await asyncio.to_thread(
            _read_upload_frames,
            predictor,
            file,
        )
        async with _inference_lock:
            predictions, is_confident, motion_score, detail = await asyncio.to_thread(
                predictor.predict_frames_with_quality,
                frames,
                top_k=top_k,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "predictions": predictions,
        "top_prediction": predictions[0] if predictions else None,
        "num_frames": predictor.num_frames,
        "image_size": predictor.image_size,
        "device": predictor.device_name,
        "is_confident": is_confident,
        "motion_score": motion_score,
        "detail": detail,
    }


def _read_upload_frames(predictor: VideoSwinPredictionService, upload: UploadFile):
    import tempfile

    suffix = Path(upload.filename or "upload.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
        temporary.write(upload.file.read())
        temp_path = Path(temporary.name)
    try:
        return predictor.read_video_file(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/v1/predict/frames", response_model=PredictionResponse)
async def predict_frames(
    files: list[UploadFile] = File(...),
    top_k: int = Query(default=5, ge=1, le=10),
):
    predictor = get_service()
    try:
        raw_frames = [await frame.read() for frame in files]

        def _decode_and_sample():
            decoded = [predictor.decode_image_bytes(payload) for payload in raw_frames]
            return predictor.sample_live_frames(decoded)

        sampled = await asyncio.to_thread(_decode_and_sample)
        async with _inference_lock:
            predictions, is_confident, motion_score, detail = await asyncio.to_thread(
                predictor.predict_frames_with_quality,
                sampled,
                top_k=top_k,
            )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "predictions": predictions,
        "top_prediction": predictions[0] if predictions else None,
        "num_frames": predictor.num_frames,
        "image_size": predictor.image_size,
        "device": predictor.device_name,
        "is_confident": is_confident,
        "motion_score": motion_score,
        "detail": detail,
    }


@app.websocket("/api/v1/ws/live")
async def live_prediction_socket(
    websocket: WebSocket,
    top_k: int = 5,
    predict_every: int = 4,
):
    await websocket.accept()
    predictor = get_service()
    session = LiveFrameSession(predictor, max_frames=predictor.num_frames)
    await websocket.send_json(
        {
            "type": "ready",
            "message": "Send JPEG/PNG frame bytes. Prediction starts after 32 frames.",
            "num_frames": predictor.num_frames,
            "device": predictor.device_name,
        }
    )

    frame_event = asyncio.Event()
    send_lock = asyncio.Lock()
    predicting = False
    disconnect_error: Exception | None = None

    async def safe_send(data: dict) -> None:
        async with send_lock:
            await websocket.send_json(data)

    async def receive_frames() -> None:
        nonlocal disconnect_error
        try:
            while True:
                payload = await websocket.receive_bytes()
                buffered = session.add_frame(payload)
                if not predicting and buffered < predictor.num_frames:
                    await safe_send(
                        {
                            "type": "buffering",
                            "frames_buffered": buffered,
                            "frames_needed": predictor.num_frames,
                        }
                    )
                frame_event.set()
        except WebSocketDisconnect as exc:
            disconnect_error = exc
            frame_event.set()
        except Exception as exc:
            disconnect_error = exc
            frame_event.set()

    receiver_task = asyncio.create_task(receive_frames())
    try:
        while True:
            await frame_event.wait()
            frame_event.clear()

            if disconnect_error is not None:
                if isinstance(disconnect_error, WebSocketDisconnect):
                    return
                raise disconnect_error

            frames_copy, buffered = session.snapshot_for_prediction(predict_every)
            if frames_copy is None:
                continue

            predicting = True
            try:
                await safe_send(
                    {
                        "type": "predicting",
                        "frames_buffered": buffered,
                        "frames_needed": predictor.num_frames,
                    }
                )
                sampled = predictor.sample_live_frames(frames_copy)
                async with _inference_lock:
                    predictions, is_confident, motion_score, detail = await asyncio.to_thread(
                        predictor.predict_frames_with_quality,
                        sampled,
                        top_k=top_k,
                    )
                session.mark_prediction_finished()
            finally:
                predicting = False

            if disconnect_error is not None:
                if isinstance(disconnect_error, WebSocketDisconnect):
                    return
                raise disconnect_error

            await safe_send(
                {
                    "type": "prediction",
                    "predictions": predictions,
                    "top_prediction": predictions[0] if predictions else None,
                    "frames_buffered": buffered,
                    "is_confident": is_confident,
                    "motion_score": motion_score,
                    "detail": detail,
                }
            )
    except WebSocketDisconnect:
        return
    except Exception as exc:
        with contextlib.suppress(Exception):
            await safe_send({"type": "error", "detail": str(exc)})
            await websocket.close(code=1011)
    finally:
        receiver_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await receiver_task


@app.get("/api/v1/signs")
def list_signs():
    predictor = get_service()
    return {"items": predictor.list_sign_videos()}


@app.get("/api/v1/signs/search", response_model=TextLookupResponse)
def search_sign(q: str = Query(..., min_length=1)):
    predictor = get_service()
    match, suggestions = predictor.lookup_sign_video(q)
    return {
        "query": q,
        "found": match is not None,
        "match": match,
        "suggestions": suggestions,
    }


@app.post("/api/v1/signs/lookup", response_model=TextLookupResponse)
def lookup_sign(payload: TextLookupRequest):
    predictor = get_service()
    match, suggestions = predictor.lookup_sign_video(payload.text)
    return {
        "query": payload.text,
        "found": match is not None,
        "match": match,
        "suggestions": suggestions,
    }
