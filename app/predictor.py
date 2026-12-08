from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from collections import deque
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .modeling import VideoSwinClassifier
from .sign_matcher import find_best_sign_matches, normalize_word


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

MIN_MEAN_MOTION = 1.3
MIN_PEAK_MOTION = 2.2
MIN_CONFIDENCE_DIRECT = 0.45
MIN_CONFIDENCE_WITH_MARGIN = 0.35
MIN_TOP_MARGIN = 0.15


def compute_motion_metrics(frames: np.ndarray) -> tuple[float, float]:
    """Return (mean_frame_diff, p85_frame_diff) on a 0..255 pixel scale."""
    if len(frames) < 2:
        return 0.0, 0.0
    diffs = np.mean(np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)), axis=(1, 2, 3))
    return float(np.mean(diffs)), float(np.percentile(diffs, 85))


def trim_active_sign_window(frames: list[np.ndarray], target_frames: int) -> np.ndarray:
    """Focus uniform sampling on the active gesture span when leading/trailing frames are idle."""
    arr = np.stack(frames, axis=0).astype(np.float32)
    n = len(arr)
    if n < 2:
        return arr

    diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
    max_diff = float(np.max(diffs))
    if max_diff >= MIN_PEAK_MOTION:
        thresh = max(1.0, 0.22 * max_diff)
        active = np.where(diffs >= thresh)[0]
        if len(active) > 0:
            start = max(0, int(active[0]) - 2)
            end = min(n - 1, int(active[-1]) + 3)
            if (end - start + 1) >= max(12, int(n * 0.4)):
                arr = arr[start : end + 1]

    indices = np.linspace(0, len(arr) - 1, target_frames, dtype=int)
    return arr[indices].astype(np.float32)


def evaluate_prediction_quality(
    predictions: list[dict],
    motion_score: float,
    peak_motion: float,
) -> tuple[bool, str | None]:
    """Accept 60-70% matched gestures while rejecting idle walls and ambiguous noise."""
    if motion_score < MIN_MEAN_MOTION and peak_motion < MIN_PEAK_MOTION:
        return False, "No sign movement detected. Please perform the sign clearly."
    if not predictions:
        return False, "Could not recognize the sign. Please try again."

    top_conf = float(predictions[0].get("confidence", 0.0))
    second_conf = float(predictions[1].get("confidence", 0.0)) if len(predictions) > 1 else 0.0
    margin = top_conf - second_conf

    is_confident = (top_conf >= MIN_CONFIDENCE_DIRECT) or (
        top_conf >= MIN_CONFIDENCE_WITH_MARGIN and margin >= MIN_TOP_MARGIN
    )
    if not is_confident:
        return False, "Could not recognize the sign clearly. Please try again."
    return True, None


class VideoSwinPredictionService:
    """Loads the trained Video Swin model once and serves predictions."""

    def __init__(
        self,
        checkpoint_path: Path,
        split_path: Path,
        sign_video_dir: Path,
        num_classes: int = 102,
        num_frames: int = 32,
        image_size: int = 224,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.split_path = Path(split_path)
        self.sign_video_dir = Path(sign_video_dir)
        self.num_classes = int(num_classes)
        self.num_frames = int(num_frames)
        self.image_size = int(image_size)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.label_to_class = self._load_label_map()
        self.model = self._load_model()
        self.sign_videos = self._discover_sign_videos()
        self._lookup_cached = lru_cache(maxsize=512)(self._lookup_sign_video_uncached)

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"

    def _load_label_map(self) -> dict[str, str]:
        if not self.split_path.exists():
            raise FileNotFoundError(f"Split file not found: {self.split_path}")
        with self.split_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data.get("label_to_class", {})

    def _load_model(self) -> VideoSwinClassifier:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        if any(key.startswith("module.") for key in state_dict):
            state_dict = {key[7:]: value for key, value in state_dict.items()}

        model = VideoSwinClassifier(num_classes=self.num_classes, pretrained=False)
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()
        return model

    def _discover_sign_videos(self) -> dict[str, Path]:
        videos: dict[str, Path] = {}
        if not self.sign_video_dir.exists():
            return videos

        for video_path in sorted(self.sign_video_dir.iterdir()):
            if video_path.is_file() and video_path.suffix.lower() in VIDEO_EXTENSIONS:
                videos.setdefault(normalize_word(video_path.stem), video_path)

        for class_name in self.label_to_class.values():
            normalized = normalize_word(class_name)
            for video_path in sorted(self.sign_video_dir.glob(f"{class_name}.*")):
                if video_path.suffix.lower() in VIDEO_EXTENSIONS:
                    videos.setdefault(normalized, video_path)
        return videos

    def _resize_and_crop(self, frames: np.ndarray) -> np.ndarray:
        _, h, w, _ = frames.shape
        if h > w:
            # Preserve hand/body geometry for portrait phone cameras instead of squashing horizontally.
            out = np.zeros((frames.shape[0], self.image_size, self.image_size, 3), dtype=np.float32)
            scale = self.image_size / float(max(h, w))
            nh = max(1, int(round(h * scale)))
            nw = max(1, int(round(w * scale)))
            y0 = (self.image_size - nh) // 2
            x0 = (self.image_size - nw) // 2
            for index, frame in enumerate(frames):
                out[index, y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(
                    frame,
                    (nw, nh),
                    interpolation=cv2.INTER_LINEAR,
                )
            return out

        resize_size = int(self.image_size * 1.1)
        resized = np.empty((frames.shape[0], resize_size, resize_size, 3), dtype=np.float32)
        for index, frame in enumerate(frames):
            resized[index] = cv2.resize(frame, (resize_size, resize_size), interpolation=cv2.INTER_LINEAR)

        start = max(0, (resize_size - self.image_size) // 2)
        end = start + self.image_size
        return resized[:, start:end, start:end, :]

    def _prepare_tensor(self, frames: np.ndarray) -> torch.Tensor:
        frames = self._resize_and_crop(frames.astype(np.float32))
        frames = (frames / 127.5) - 1.0
        frames = frames.transpose(3, 0, 1, 2).copy()
        return torch.from_numpy(frames).float().unsqueeze(0).to(self.device)

    def read_video_file(self, video_path: Path) -> np.ndarray:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            capture.release()
            raise RuntimeError("The video contains no readable frames.")

        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        frames = []
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = capture.read()
            if success:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            elif frames:
                frame = frames[-1].copy()
            else:
                frame = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            frames.append(frame.astype(np.float32))

        capture.release()
        return np.stack(frames, axis=0)

    def decode_image_bytes(self, payload: bytes) -> np.ndarray:
        image = np.frombuffer(payload, dtype=np.uint8)
        frame = cv2.imdecode(image, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode frame bytes.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32)

    def sample_live_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        if len(frames) < self.num_frames:
            raise ValueError(f"Need at least {self.num_frames} frames, received {len(frames)}.")
        return trim_active_sign_window(frames, self.num_frames)

    def predict_frames(self, frames: np.ndarray, top_k: int = 5) -> list[dict]:
        inputs = self._prepare_tensor(frames)
        context = torch.autocast("cuda", dtype=torch.float16) if self.device.type == "cuda" else nullcontext()
        with torch.inference_mode(), context:
            logits = self.model(inputs)
            probabilities = F.softmax(logits, dim=1)[0]

        top_k = max(1, min(int(top_k), self.num_classes))
        values, indices = probabilities.topk(top_k)
        predictions = []
        for probability, index in zip(values.cpu().tolist(), indices.cpu().tolist()):
            predictions.append(
                {
                    "label": int(index),
                    "class_name": self.label_to_class.get(str(index), f"class_{index}"),
                    "confidence": float(probability),
                }
            )
        return predictions

    def predict_frames_with_quality(
        self,
        frames: np.ndarray,
        top_k: int = 5,
    ) -> tuple[list[dict], bool, float, str | None]:
        motion_score, peak_motion = compute_motion_metrics(frames)
        if motion_score < MIN_MEAN_MOTION and peak_motion < MIN_PEAK_MOTION:
            return [], False, motion_score, "No sign movement detected. Please perform the sign clearly."

        predictions = self.predict_frames(frames, top_k=top_k)
        is_confident, detail = evaluate_prediction_quality(
            predictions,
            motion_score=motion_score,
            peak_motion=peak_motion,
        )
        return predictions, is_confident, motion_score, detail

    def predict_video_path(self, video_path: Path, top_k: int = 5) -> list[dict]:
        frames = self.read_video_file(video_path)
        return self.predict_frames(frames, top_k=top_k)

    async def predict_upload(self, upload, top_k: int = 5) -> list[dict]:
        suffix = Path(upload.filename or "upload.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temporary:
            content = await upload.read()
            temporary.write(content)
            temp_path = Path(temporary.name)
        try:
            return await asyncio.to_thread(self.predict_video_path, temp_path, top_k=top_k)
        finally:
            temp_path.unlink(missing_ok=True)

    def list_sign_videos(self) -> list[dict]:
        rows = []
        for _, path in sorted(self.sign_videos.items()):
            rows.append(self._video_payload(path))
        return rows

    def _video_payload(self, path: Path) -> dict:
        word = path.stem
        filename = path.name
        return {
            "word": word,
            "filename": filename,
            "video_url": f"/static/sign_videos/{quote(filename)}",
        }

    def _lookup_sign_video_uncached(self, text: str) -> tuple[dict | None, list[dict]]:
        best_path, suggestion_paths, _ = find_best_sign_matches(
            text,
            self.sign_videos,
        )
        match = self._video_payload(best_path) if best_path is not None else None
        suggestions = [self._video_payload(path) for path in suggestion_paths]
        return match, suggestions

    def lookup_sign_video(self, text: str) -> tuple[dict | None, list[dict]]:
        return self._lookup_cached(text)


class LiveFrameSession:
    """Thread-safe rolling frame buffer for WebSocket live-camera prediction."""

    def __init__(self, service: VideoSwinPredictionService, max_frames: int | None = None):
        self.service = service
        max_frames = max_frames or service.num_frames
        self.frames: deque[np.ndarray] = deque(maxlen=max(max_frames, service.num_frames))
        self.received = 0
        self.last_prediction_at = 0
        self._lock = threading.Lock()

    def add_frame(self, payload: bytes) -> int:
        frame = self.service.decode_image_bytes(payload)
        with self._lock:
            self.frames.append(frame)
            self.received += 1
            return len(self.frames)

    def snapshot_for_prediction(self, predict_every: int) -> tuple[list[np.ndarray] | None, int]:
        with self._lock:
            buffered = len(self.frames)
            if buffered < self.service.num_frames:
                return None, buffered
            if self.received - self.last_prediction_at < max(1, predict_every):
                return None, buffered
            self.last_prediction_at = self.received
            return list(self.frames), buffered

    def mark_prediction_finished(self) -> None:
        with self._lock:
            self.last_prediction_at = self.received

    def ready(self, predict_every: int) -> bool:
        with self._lock:
            if len(self.frames) < self.service.num_frames:
                return False
            return self.received - self.last_prediction_at >= max(1, predict_every)

    def predict(self, top_k: int) -> list[dict]:
        with self._lock:
            frames_copy = list(self.frames)
        frames = self.service.sample_live_frames(frames_copy)
        predictions = self.service.predict_frames(frames, top_k=top_k)
        with self._lock:
            self.last_prediction_at = self.received
        return predictions
