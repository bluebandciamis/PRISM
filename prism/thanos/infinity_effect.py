"""THANOS snapshot dissolve lifecycle and CPU fallback."""

from __future__ import annotations

import math

import cv2
import numpy as np

from prism.config import ThanosConfig


class InfinityEffect:
    def __init__(self, config: ThanosConfig | None = None) -> None:
        self.config = config or ThanosConfig()
        self.snapshot: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.background: np.ndarray | None = None
        self.clean_plate: np.ndarray | None = None
        self.phase = "IDLE"
        self.started_s = 0.0
        self.progress = 0.0
        self._rolling: np.ndarray | None = None
        self._particles: np.ndarray | None = None

    def reset(self) -> None:
        self.snapshot = None
        self.mask = None
        self.background = None
        self.phase = "IDLE"
        self.started_s = 0.0
        self.progress = 0.0
        self._particles = None

    def update_rolling_background(self, frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        dilated = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8), iterations=2)
        visible = dilated == 0
        if self._rolling is None or self._rolling.shape != frame_bgr.shape:
            self._rolling = frame_bgr.copy()
        else:
            blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
            rolling = self._rolling.astype(np.float32)
            rolling[visible] = (
                rolling[visible] * 0.88 + blurred[visible].astype(np.float32) * 0.12
            )
            self._rolling = np.clip(rolling, 0, 255).astype(np.uint8)
        return self._rolling

    def capture_clean_plate(self, frame_bgr: np.ndarray) -> None:
        self.clean_plate = frame_bgr.copy()

    def start(self, frame_bgr: np.ndarray, mask: np.ndarray, now_s: float) -> None:
        h, w = frame_bgr.shape[:2]
        resized_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        resized_mask = cv2.GaussianBlur(resized_mask, (5, 5), sigmaX=1.2)
        self.snapshot = frame_bgr.copy()
        self.mask = np.clip(resized_mask, 0.0, 1.0)
        background = (
            self.clean_plate.copy()
            if self.clean_plate is not None
            else self.update_rolling_background(frame_bgr, self.mask)
        )
        if self.clean_plate is None:
            dilated = cv2.dilate(
                (self.mask >= 0.5).astype(np.uint8),
                np.ones((17, 17), np.uint8),
                iterations=1,
            )
            small_w = max(64, w // 4)
            small_h = max(36, h // 4)
            small = cv2.resize(background, (small_w, small_h), interpolation=cv2.INTER_AREA)
            small_mask = cv2.resize(dilated, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
            small = cv2.inpaint(small, (small_mask * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
            background = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        self.background = background

        ys, xs = np.nonzero(self.mask >= 0.55)
        count = min(self.config.dissolve_particles, max(100, len(xs)))
        if len(xs) > 0:
            indices = np.linspace(0, len(xs) - 1, count, dtype=np.int32)
            rng = np.random.default_rng(2026)
            x = xs[indices].astype(np.float32)
            y = ys[indices].astype(np.float32)
            vx = rng.normal(0.0, 14.0, count).astype(np.float32)
            vy = rng.normal(-16.0, 18.0, count).astype(np.float32)
            self._particles = np.stack((x, y, vx, vy), axis=1)
        self.started_s = now_s
        self.phase = "CHARGE"
        self.progress = 0.0

    def update(self, now_s: float) -> tuple[str, float]:
        if self.snapshot is None:
            return "IDLE", 0.0
        elapsed = max(0.0, now_s - self.started_s)
        charge = self.config.charge_duration_s
        duration = self.config.dissolve_duration_s
        if elapsed < charge:
            self.phase = "CHARGE"
            self.progress = 0.0
        elif elapsed < charge + duration:
            self.phase = "DISSOLVE"
            self.progress = min(1.0, (elapsed - charge) / duration)
        elif elapsed < charge + duration + self.config.restore_duration_s:
            self.phase = "RESTORE"
            self.progress = 1.0
        else:
            self.phase = "COOLDOWN"
            self.progress = 1.0
        return self.phase, self.progress

    def render_cpu(self, live_bgr: np.ndarray, now_s: float) -> np.ndarray:
        phase, progress = self.update(now_s)
        if self.snapshot is None or self.mask is None or self.background is None:
            return live_bgr
        h, w = live_bgr.shape[:2]
        if phase == "CHARGE":
            pulse = 0.5 + 0.5 * math.sin((now_s - self.started_s) * 18.0)
            alpha = self.mask[:, :, None] * (0.08 + 0.12 * pulse)
            out = live_bgr.astype(np.float32)
            out = out * (1.0 - alpha) + np.array([55.0, 205.0, 255.0]) * alpha
            return np.clip(out, 0, 255).astype(np.uint8)
        if phase in ("RESTORE", "COOLDOWN"):
            return live_bgr

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rng = np.random.default_rng(2026)
        noise = rng.random((h, w)).astype(np.float32)
        low_freq = np.sin(xx * 0.018 + yy * 0.011 + now_s * 2.0)
        threshold = 0.08 + 0.84 * progress
        dissolve = ((noise + 0.10 * low_freq) < threshold) & (self.mask >= 0.50)
        out = live_bgr.astype(np.float32)
        out[dissolve] = self.background[dissolve].astype(np.float32)
        edge = np.clip(threshold - 0.08 - np.abs(noise - threshold), 0.0, 1.0)
        edge_mask = dissolve & (edge > 0.22)
        out[edge_mask] = np.array([55.0, 205.0, 255.0], dtype=np.float32)
        if self._particles is not None:
            for px, py, vx, vy in self._particles:
                cx = int(round(px + vx * progress * 4.0))
                cy = int(round(py + vy * progress * 4.0 + 28.0 * progress * progress))
                if 0 <= cx < w and 0 <= cy < h:
                    cv2.circle(out, (cx, cy), 2, (70, 210, 255), -1, cv2.LINE_AA)
        return np.clip(out, 0, 255).astype(np.uint8)
