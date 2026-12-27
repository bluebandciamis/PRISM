"""Timestamp-based THANOS snap detector."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

from prism.config import ThanosConfig
from prism.hand_tracking import TrackedHand
from prism.thanos.hand_pose import MIDDLE_MCP, MIDDLE_TIP, REQUIRED_LANDMARKS, THUMB_TIP, WRIST, compute_finger_curls


class SnapPhase(str, Enum):
    IDLE = "IDLE"
    APPROACH = "APPROACH"
    CONTACT = "CONTACT"
    RELEASE = "RELEASE"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class SnapDebug:
    distance: float
    velocity: float
    score: float
    phase: SnapPhase


class SnapDetector:
    def __init__(self, config: ThanosConfig | None = None) -> None:
        self.config = config or ThanosConfig()
        self.phase = SnapPhase.IDLE
        self.last_debug = SnapDebug(1.0, 0.0, 0.0, SnapPhase.IDLE)
        self._history: deque[tuple[float, float]] = deque(maxlen=30)
        self._contact_enter_s: float | None = None
        self._release_enter_s: float | None = None
        self._cooldown_until_s = 0.0
        self._approach_speed = 0.0

    def reset(self) -> None:
        self.phase = SnapPhase.IDLE
        self._history.clear()
        self._contact_enter_s = None
        self._release_enter_s = None

    def _distance(self, hand: TrackedHand) -> float:
        lm = hand.landmarks
        if len(lm) < REQUIRED_LANDMARKS:
            return 1.0
        thumb = lm[THUMB_TIP]
        middle = lm[MIDDLE_TIP]
        palm = math.hypot(
            lm[WRIST].x - lm[MIDDLE_MCP].x,
            lm[WRIST].y - lm[MIDDLE_MCP].y,
        )
        return math.hypot(thumb.x - middle.x, thumb.y - middle.y) / max(palm, 1e-4)

    def _velocity(self, timestamp_s: float, distance: float) -> float:
        if not self._history:
            self._history.append((timestamp_s, distance))
            return 0.0
        old_t, old_d = self._history[-1]
        dt = max(timestamp_s - old_t, 1e-4)
        closing = (old_d - distance) / dt
        release = (distance - old_d) / dt
        velocity = closing if closing >= 0 else release
        self._history.append((timestamp_s, distance))
        return velocity

    def update(
        self,
        hand: TrackedHand | None,
        timestamp_s: float,
        gated: bool,
    ) -> tuple[bool, SnapDebug]:
        if not gated or hand is None:
            self.reset()
            self.last_debug = SnapDebug(1.0, 0.0, 0.0, SnapPhase.IDLE)
            return False, self.last_debug
        if timestamp_s < self._cooldown_until_s:
            self.last_debug = SnapDebug(1.0, 0.0, 0.0, SnapPhase.COOLDOWN)
            return False, self.last_debug

        distance = self._distance(hand)
        velocity = self._velocity(timestamp_s, distance)
        fired = False

        if self.phase == SnapPhase.IDLE:
            if len(self._history) >= 2:
                old_d = self._history[-2][1]
                if distance < old_d:
                    self.phase = SnapPhase.APPROACH
                    self._approach_speed = max(0.0, (old_d - distance) / max(timestamp_s - self._history[-2][0], 1e-4))
        elif self.phase == SnapPhase.APPROACH:
            if distance < self._history[-2][1]:
                self._approach_speed = max(self._approach_speed, velocity)
            if distance <= self.config.contact_enter:
                self.phase = SnapPhase.CONTACT
                self._contact_enter_s = timestamp_s
        elif self.phase == SnapPhase.CONTACT:
            if self._contact_enter_s is not None:
                held_ms = (timestamp_s - self._contact_enter_s) * 1000.0
                if held_ms > self.config.max_contact_ms:
                    self.reset()
                elif held_ms >= self.config.min_contact_ms and distance > self.config.contact_exit:
                    release_velocity = (distance - self._history[-2][1]) / max(
                        timestamp_s - self._history[-2][0],
                        1e-4,
                    )
                    if release_velocity >= self.config.release_velocity_threshold:
                        approach_quality = min(1.0, self._approach_speed / 3.0)
                        contact_quality = 0.70
                        release_quality = min(1.0, release_velocity / max(self.config.release_velocity_threshold, 1e-4))
                        # Small posture bonus from 21-point ring/pinky curl during real snaps.
                        curls = compute_finger_curls(hand)
                        support_curl = 0.5 * (curls.get("ring", 0.0) + curls.get("pinky", 0.0))
                        posture_bonus = 0.04 if support_curl >= 0.35 else 0.0
                        score = min(1.0, 0.35 * approach_quality + 0.35 * contact_quality + 0.30 * release_quality + posture_bonus)
                        if score >= self.config.snap_confidence_threshold:
                            fired = True
                            self._cooldown_until_s = timestamp_s + self.config.cooldown_s
                            self.reset()
        elif self.phase == SnapPhase.RELEASE:
            if self._release_enter_s is not None:
                release_ms = (timestamp_s - self._release_enter_s) * 1000.0
                approach_quality = min(1.0, self._approach_speed / 3.0)
                contact_quality = 0.70
                release_quality = min(1.0, velocity / max(self.config.release_velocity_threshold, 1e-4))
                score = 0.35 * approach_quality + 0.35 * contact_quality + 0.30 * release_quality
                if release_ms <= self.config.release_window_ms and score >= self.config.snap_confidence_threshold:
                    fired = True
                    self._cooldown_until_s = timestamp_s + self.config.cooldown_s
                    self.reset()
                elif release_ms > self.config.release_window_ms:
                    self.reset()

        score = 0.0
        if fired:
            score = self.config.snap_confidence_threshold
        elif self.phase not in (SnapPhase.IDLE, SnapPhase.COOLDOWN):
            score = min(1.0, 0.35 * min(1.0, self._approach_speed / 3.0))
        self.last_debug = SnapDebug(distance, velocity, score, self.phase)
        return fired, self.last_debug
