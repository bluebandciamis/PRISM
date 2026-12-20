"""Threaded camera capture engine with latest-frame backpressure and safe shutdown."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from prism.config import CameraConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraFrame:
    """Timestamped frame in preview orientation (BGR uint8)."""

    image_bgr: np.ndarray
    raw_bgr: np.ndarray
    timestamp_s: float
    frame_index: int
    width: int
    height: int
    mirrored: bool


class CameraEngine:
    """Manages webcam lifecycle on a dedicated capture thread.

    Uses a single-slot latest-frame buffer so inference and rendering never
    accumulate an unbounded backlog of stale camera frames.
    """

    def __init__(self, config: CameraConfig | None = None, demo_mode: bool = False) -> None:
        self.config = config or CameraConfig()
        self.demo_mode = demo_mode
        self.mirror = self.config.mirror

        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._latest: CameraFrame | None = None
        self._last_error: str | None = None
        self._is_open = False
        self._frame_index = 0
        self._fps_ema = 0.0
        self._last_ts = 0.0
        self.backend_name = "NONE"

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def capture_fps(self) -> float:
        with self._lock:
            return self._fps_ema

    def set_mirror(self, mirror: bool) -> None:
        with self._lock:
            self.mirror = bool(mirror)

    def start(self) -> bool:
        """Open camera and begin background capture. Returns False on failure."""
        if self._is_open:
            return True

        self._stop_event.clear()
        with self._lock:
            self._last_error = None

        if self.demo_mode:
            self._is_open = True
            self.backend_name = "SYNTHETIC DEMO"
            self._thread = threading.Thread(target=self._demo_loop, name="prism-demo-cam", daemon=True)
            self._thread.start()
            return True

        cap, backend_name = self._open_video_capture()
        if cap is None:
            self._set_error(
                f"Unable to open camera index {self.config.index}. "
                "Check webcam connection and Windows privacy permissions."
            )
            return False

        self._cap = cap
        self.backend_name = backend_name
        self._is_open = True
        self._thread = threading.Thread(target=self._capture_loop, name="prism-camera", daemon=True)
        self._thread.start()
        return True

    def _open_video_capture(self) -> tuple[cv2.VideoCapture | None, str]:
        """Try DirectShow first on Windows for fast startup, then default backend."""
        candidates = [
            (cv2.CAP_DSHOW, "DSHOW"),
            (cv2.CAP_MSMF, "MSMF"),
            (cv2.CAP_ANY, "DEFAULT"),
        ]
        for api, name in candidates:
            cap: cv2.VideoCapture | None = None
            try:
                cap = cv2.VideoCapture(self.config.index, api)
                if not cap.isOpened():
                    cap.release()
                    continue
                # Prefer MJPG on Windows webcams so 1280x720 can run at 30 FPS
                # instead of falling back to uncompressed YUY2 (~8-10 FPS).
                cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
                cap.set(cv2.CAP_PROP_FPS, float(self.config.target_fps))
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, name
                cap.release()
            except Exception as exc:  # pragma: no cover - hardware specific
                logger.warning("Camera backend %s failed: %s", name, exc)
                if cap is not None:
                    cap.release()
        return None, "NONE"

    def _capture_loop(self) -> None:
        failures = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            ok, raw = cap.read()
            now = time.perf_counter()
            if not ok or raw is None or raw.size == 0:
                failures += 1
                if failures >= self.config.max_consecutive_failures:
                    self._set_error("Camera stream interrupted (repeated read failures).")
                    self._is_open = False
                    break
                time.sleep(0.01)
                continue

            failures = 0
            with self._lock:
                mirror = self.mirror
            preview = cv2.flip(raw, 1) if mirror else raw.copy()
            h, w = preview.shape[:2]

            self._frame_index += 1
            if self._last_ts > 0.0:
                dt = now - self._last_ts
                if dt > 1e-4:
                    inst_fps = 1.0 / dt
                    self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
            self._last_ts = now

            frame = CameraFrame(
                image_bgr=preview,
                raw_bgr=raw,
                timestamp_s=now,
                frame_index=self._frame_index,
                width=w,
                height=h,
                mirrored=mirror,
            )
            with self._lock:
                self._latest = frame

    def _demo_loop(self) -> None:
        """Generate an animated synthetic test scene (only when explicitly requested)."""
        w, h = self.config.width, self.config.height
        interval = 1.0 / max(self.config.target_fps, 1)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = xx / float(w)
        yn = yy / float(h)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
            wave = 0.5 + 0.5 * np.sin(xn * 9.0 + t0 * 1.4) * np.cos(yn * 7.0 - t0 * 0.9)
            canvas[:, :, 0] = np.clip(28 + 115 * wave + 60 * (1.0 - yn), 0, 255).astype(np.uint8)
            canvas[:, :, 1] = np.clip(22 + 90 * (1.0 - wave) + 45 * xn, 0, 255).astype(np.uint8)
            canvas[:, :, 2] = np.clip(40 + 135 * np.power(wave, 1.5), 0, 255).astype(np.uint8)

            # Subtle perspective grid lines for verifying rotation/distortion shaders.
            for gx in range(0, w, 80):
                cv2.line(canvas, (gx, 0), (gx, h), (55, 75, 95), 1)
            for gy in range(0, h, 80):
                cv2.line(canvas, (0, gy), (w, gy), (55, 75, 95), 1)

            # Moving geometric orbs so motion effects (glitch, liquid, blur) read clearly.
            cx1 = int(w * (0.5 + 0.26 * np.sin(t0 * 0.85)))
            cy1 = int(h * (0.5 + 0.20 * np.cos(t0 * 1.15)))
            cx2 = int(w * (0.5 - 0.22 * np.cos(t0 * 0.70)))
            cy2 = int(h * (0.5 + 0.24 * np.sin(t0 * 0.95)))
            cv2.circle(canvas, (cx1, cy1), 88, (255, 195, 40), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx1, cy1), 54, (255, 245, 210), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx2, cy2), 70, (190, 60, 255), -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                "DEMO FEED (NO WEBCAM)",
                (w // 2 - 190, h - 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (230, 245, 255),
                2,
                cv2.LINE_AA,
            )

            self._frame_index += 1
            if self._last_ts > 0.0:
                dt = t0 - self._last_ts
                if dt > 1e-4:
                    inst_fps = 1.0 / dt
                    self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst_fps)
            self._last_ts = t0

            with self._lock:
                self._latest = CameraFrame(
                    image_bgr=canvas,
                    raw_bgr=canvas,
                    timestamp_s=t0,
                    frame_index=self._frame_index,
                    width=w,
                    height=h,
                    mirrored=self.mirror,
                )
            elapsed = time.perf_counter() - t0
            sleep_for = interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)

    def get_latest(self) -> CameraFrame | None:
        """Return the most recent captured frame without blocking."""
        with self._lock:
            return self._latest

    def _set_error(self, message: str) -> None:
        logger.error("%s", message)
        with self._lock:
            self._last_error = message

    def stop(self) -> None:
        """Stop capture thread and release camera hardware cleanly."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:  # pragma: no cover - hardware specific
                logger.warning("Error releasing camera: %s", exc)
            self._cap = None
        self._is_open = False
