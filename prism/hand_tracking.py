"""MediaPipe hand tracking adapter supporting both Solutions and Tasks Vision APIs.

Always returns normalized landmarks in **preview coordinates** ``[0, 1]`` with
origin at top-left, paired with the input frame's timestamp.
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from prism.config import GestureConfig

logger = logging.getLogger(__name__)

# Official Google-hosted MediaPipe Hand Landmarker float16 task bundle.
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

# Standard 21-point MediaPipe hand skeleton connections.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky + palm
)


@dataclass(frozen=True)
class HandLandmark:
    """Single 3D landmark in normalized preview space."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class TrackedHand:
    """One detected hand with 21 landmarks in normalized preview space."""

    landmarks: tuple[HandLandmark, ...]
    handedness: str  # "Left" | "Right" | "Unknown"
    confidence: float


@dataclass(frozen=True)
class HandTrackingResult:
    """All hands detected for a single timestamped frame."""

    hands: tuple[TrackedHand, ...]
    timestamp_s: float
    inference_ms: float


def ensure_hand_landmarker_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path | None:
    """Download the official MediaPipe hand_landmarker.task bundle if missing."""
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    try:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading MediaPipe hand_landmarker.task to %s ...", model_path)
        urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
        if model_path.exists() and model_path.stat().st_size > 100_000:
            return model_path
    except Exception as exc:
        logger.warning("Failed to download hand_landmarker.task: %s", exc)
    return None


class HandTrackerAdapter:
    """Wraps MediaPipe hand tracking behind a clean, SDK-independent interface."""

    def __init__(self, config: GestureConfig | None = None, model_path: Path | None = None) -> None:
        self.config = config or GestureConfig()
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.backend_name = "UNAVAILABLE"
        self.status_message = "Initializing..."
        self._available = False

        self._mode: str | None = None  # "solutions" | "tasks"
        self._solutions_hands = None
        self._tasks_landmarker = None
        self._last_timestamp_ms = 0

        self._init_mediapipe()

    @property
    def is_available(self) -> bool:
        return self._available

    def _init_mediapipe(self) -> None:
        try:
            import mediapipe as mp
        except Exception as exc:
            self.status_message = f"MediaPipe import failed: {exc}"
            logger.error("%s", self.status_message)
            return

        # Prefer legacy solutions API when present (no external .task file needed).
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            try:
                self._solutions_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    model_complexity=1,
                    min_detection_confidence=self.config.min_detection_confidence,
                    min_tracking_confidence=self.config.min_tracking_confidence,
                )
                self._mode = "solutions"
                self._available = True
                self.backend_name = f"MediaPipe Solutions ({getattr(mp, '__version__', '?')})"
                self.status_message = "OK"
                return
            except Exception as exc:
                logger.warning("MediaPipe Solutions init failed, trying Tasks API: %s", exc)

        # Fallback: MediaPipe Tasks Vision HandLandmarker API (mediapipe >= 0.10.30).
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            resolved = ensure_hand_landmarker_model(self.model_path)
            if resolved is None:
                self.status_message = (
                    f"Missing MediaPipe model at {self.model_path}. "
                    "Connect to the internet once or download hand_landmarker.task manually."
                )
                logger.warning("%s", self.status_message)
                return

            base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
            options = mp_vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=self.config.min_detection_confidence,
                min_hand_presence_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
            self._tasks_landmarker = mp_vision.HandLandmarker.create_from_options(options)
            self._mp_image_cls = mp.Image
            self._mp_image_format = mp.ImageFormat.SRGB
            self._mode = "tasks"
            self._available = True
            self.backend_name = f"MediaPipe Tasks ({getattr(mp, '__version__', '?')})"
            self.status_message = "OK"
        except Exception as exc:
            self.status_message = f"MediaPipe Tasks init failed: {exc}"
            logger.error("%s", self.status_message)

    def detect(self, preview_bgr: np.ndarray, timestamp_s: float) -> HandTrackingResult:
        """Run hand landmark detection on a preview-oriented BGR frame."""
        import time

        t0 = time.perf_counter()
        if not self._available or preview_bgr is None or preview_bgr.size == 0:
            return HandTrackingResult(hands=(), timestamp_s=timestamp_s, inference_ms=0.0)

        # Downscale wide frames slightly before MediaPipe for lower latency on laptops.
        h, w = preview_bgr.shape[:2]
        if w > 640:
            scale = 640.0 / float(w)
            resized = cv2.resize(preview_bgr, (640, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            resized = preview_bgr
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)

        hands: list[TrackedHand] = []
        try:
            if self._mode == "solutions" and self._solutions_hands is not None:
                res = self._solutions_hands.process(rgb)
                if res.multi_hand_landmarks:
                    handed_list = res.multi_handedness or []
                    for idx, lm_set in enumerate(res.multi_hand_landmarks):
                        landmarks = tuple(HandLandmark(float(lm.x), float(lm.y), float(lm.z)) for lm in lm_set.landmark)
                        label = "Unknown"
                        conf = 1.0
                        if idx < len(handed_list) and handed_list[idx].classification:
                            cls = handed_list[idx].classification[0]
                            label = str(cls.label)
                            conf = float(cls.score)
                        hands.append(TrackedHand(landmarks=landmarks, handedness=label, confidence=conf))
            elif self._mode == "tasks" and self._tasks_landmarker is not None:
                ts_ms = int(round(timestamp_s * 1000.0))
                if ts_ms <= self._last_timestamp_ms:
                    ts_ms = self._last_timestamp_ms + 1
                self._last_timestamp_ms = ts_ms

                mp_image = self._mp_image_cls(image_format=self._mp_image_format, data=rgb)
                res = self._tasks_landmarker.detect_for_video(mp_image, ts_ms)
                for idx, lm_set in enumerate(res.hand_landmarks):
                    landmarks = tuple(HandLandmark(float(lm.x), float(lm.y), float(lm.z)) for lm in lm_set)
                    label = "Unknown"
                    conf = 1.0
                    if res.handedness and idx < len(res.handedness) and res.handedness[idx]:
                        cat = res.handedness[idx][0]
                        label = str(cat.category_name or "Unknown")
                        conf = float(cat.score)
                    hands.append(TrackedHand(landmarks=landmarks, handedness=label, confidence=conf))
        except Exception as exc:
            logger.warning("Hand detection error: %s", exc)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return HandTrackingResult(hands=tuple(hands), timestamp_s=timestamp_s, inference_ms=inference_ms)

    def close(self) -> None:
        """Release MediaPipe resources cleanly."""
        if self._solutions_hands is not None:
            try:
                self._solutions_hands.close()
            except Exception as exc:
                logger.debug("Error closing solutions hands: %s", exc)
            self._solutions_hands = None
        if self._tasks_landmarker is not None:
            try:
                self._tasks_landmarker.close()
            except Exception as exc:
                logger.debug("Error closing tasks hand landmarker: %s", exc)
            self._tasks_landmarker = None
        self._available = False
