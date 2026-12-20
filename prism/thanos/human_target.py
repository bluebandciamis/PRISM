"""Asynchronous human segmentation for THANOS MODE."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from prism.config import ThanosConfig

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "selfie_segmenter.tflite"


@dataclass(frozen=True)
class HumanTargetResult:
    mask: np.ndarray | None
    timestamp_s: float
    inference_ms: float
    reliable: bool
    status: str


def largest_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask >= 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=np.float32)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    output = (labels == largest).astype(np.float32)
    return cv2.GaussianBlur(output, (3, 3), sigmaX=0.7)


def postprocess_mask(
    mask: np.ndarray,
    threshold: float,
    area_min_ratio: float,
    area_max_ratio: float,
    previous: np.ndarray | None = None,
) -> tuple[np.ndarray | None, bool, str]:
    if mask.size == 0:
        return None, False, "No segmentation mask"
    processed = np.clip(mask, 0.0, 1.0)
    if previous is not None and previous.shape == processed.shape:
        processed = 0.65 * processed + 0.35 * previous
    processed = (processed >= threshold).astype(np.float32)
    processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    processed = largest_component(processed)
    area_ratio = float(np.mean(processed))
    if area_ratio < area_min_ratio:
        return None, False, "Person mask too small"
    if area_ratio > area_max_ratio:
        return None, False, "Person mask too broad"
    return processed, True, "Reliable person mask"


class HumanTargetWorker:
    def __init__(self, config: ThanosConfig | None = None, model_path: Path | None = None) -> None:
        self.config = config or ThanosConfig()
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.status = "Idle"
        self._segmenter = None
        self._lock = threading.Lock()
        self._pending: tuple[np.ndarray, float] | None = None
        self._latest = HumanTargetResult(None, 0.0, 0.0, False, "Segmenter idle")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._previous: np.ndarray | None = None
        self._init_attempted = False

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="prism-thanos-human", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._segmenter is not None:
            try:
                self._segmenter.close()
            except Exception:
                pass
        self._segmenter = None

    def submit(self, frame_bgr: np.ndarray, timestamp_s: float) -> None:
        if frame_bgr is None or frame_bgr.size == 0:
            return
        with self._lock:
            self._pending = (frame_bgr.copy(), timestamp_s)

    def get_latest(self) -> HumanTargetResult:
        with self._lock:
            return self._latest

    def _load(self) -> bool:
        if self._init_attempted:
            return self._segmenter is not None
        self._init_attempted = True
        if not self.model_path.exists():
            self.status = f"Model missing: {self.model_path.name}"
            return False
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
            options = mp_vision.ImageSegmenterOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                output_confidence_masks=True,
                output_category_mask=False,
            )
            self._segmenter = mp_vision.ImageSegmenter.create_from_options(options)
            self.status = f"ACTIVE ({mp.__version__})"
            return True
        except Exception as exc:
            self.status = f"Segmenter unavailable: {exc}"
            logger.warning("%s", self.status)
            return False

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = None
            with self._lock:
                if self._pending is not None:
                    item = self._pending
                    self._pending = None
            if item is None:
                time.sleep(0.004)
                continue

            frame_bgr, timestamp_s = item
            t0 = time.perf_counter()
            if not self._load():
                with self._lock:
                    self._latest = HumanTargetResult(None, timestamp_s, 0.0, False, self.status)
                time.sleep(self.config.segment_interval_s)
                continue

            try:
                import mediapipe as mp
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                result = self._segmenter.segment(mp_image)
                if result.confidence_masks:
                    raw = np.asarray(result.confidence_masks[0].numpy_view(), dtype=np.float32)
                    raw = cv2.resize(raw, (frame_bgr.shape[1], frame_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
                    mask, reliable, status = postprocess_mask(
                        raw,
                        self.config.segment_threshold,
                        self.config.segment_area_min_ratio,
                        self.config.segment_area_max_ratio,
                        self._previous,
                    )
                    if mask is not None:
                        self._previous = mask
                    else:
                        self._previous = None
                else:
                    mask = None
                    reliable = False
                    status = "No confidence mask"
            except Exception as exc:
                mask = None
                reliable = False
                status = f"Segmentation failed: {exc}"
                logger.warning("%s", status)

            inference_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._latest = HumanTargetResult(mask, timestamp_s, inference_ms, reliable, status)
