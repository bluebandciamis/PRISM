"""Hand validation and locked-hand selection for THANOS MODE."""

from __future__ import annotations

import math

from pathlib import Path

from prism.config import ThanosConfig
from prism.hand_tracking import TrackedHand
from prism.thanos.hand_pose import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, REQUIRED_LANDMARKS, RING_MCP, WRIST
from prism.thanos.train_11k_hands import DEFAULT_OUTPUT_MODEL, predict_palmar_probability


def palm_facing_camera(
    hand: TrackedHand,
    config: ThanosConfig,
    mirrored: bool = True,
    aspect_model_path: Path | None = DEFAULT_OUTPUT_MODEL,
) -> bool:
    lm = hand.landmarks
    if len(lm) < REQUIRED_LANDMARKS:
        return False
    # Optional learned classifier trained locally on 11k Hands (if present).
    if aspect_model_path is not None and aspect_model_path.exists():
        prob = predict_palmar_probability(aspect_model_path, hand)
        if prob is not None:
            return prob >= 0.5
    wrist = lm[WRIST]
    index = lm[INDEX_MCP]
    pinky = lm[PINKY_MCP]
    ab = (index.x - wrist.x, index.y - wrist.y)
    ac = (pinky.x - wrist.x, pinky.y - wrist.y)
    cross = ab[0] * ac[1] - ab[1] * ac[0]
    expected = config.palm_cross_sign * (-1.0 if mirrored else 1.0)
    if hand.handedness.lower() == "left":
        expected *= -1.0
    return cross * expected > 0.0


def _palm_anchor_point(hand: TrackedHand) -> tuple[float, float]:
    """Stable palm center computed across the MCP arch + wrist."""
    lm = hand.landmarks
    indices = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
    cx = sum(lm[i].x for i in indices) / len(indices)
    cy = sum(lm[i].y for i in indices) / len(indices)
    return (cx, cy)


def landmark_jitter_ratio(history: list[tuple[float, tuple[float, float], float]]) -> float:
    if len(history) < 2:
        return 0.0
    points = [item[1] for item in history]
    cx = sum(point[0] for point in points) / len(points)
    cy = sum(point[1] for point in points) / len(points)
    rms = math.sqrt(
        sum((x - cx) ** 2 + (y - cy) ** 2 for x, y in points) / len(points)
    )
    return rms / max(history[-1][2], 1e-4)


class HandAuthenticator:
    def __init__(self, config: ThanosConfig | None = None) -> None:
        self.config = config or ThanosConfig()
        self.locked_handedness: str | None = None
        self.valid = False
        self.visible = False
        self._history: list[tuple[float, tuple[float, float], float]] = []
        self._stable_since: float | None = None
        self._lost_since: float | None = None

    def reset(self) -> None:
        self.locked_handedness = None
        self.valid = False
        self.visible = False
        self._history.clear()
        self._stable_since = None
        self._lost_since = None

    def update(
        self,
        hands: tuple[TrackedHand, ...],
        timestamp_s: float,
        mirrored: bool = True,
    ) -> tuple[TrackedHand | None, str]:
        candidates = [hand for hand in hands if len(hand.landmarks) >= REQUIRED_LANDMARKS]
        if not candidates:
            self.visible = False
            self.valid = False
            if self._lost_since is None:
                self._lost_since = timestamp_s
            elif timestamp_s - self._lost_since >= self.config.tracking_loss_s:
                self.locked_handedness = None
            return None, "No reliable hand tracking"

        self.visible = True
        self._lost_since = None
        if self.locked_handedness is not None:
            selected = next(
                (
                    hand
                    for hand in candidates
                    if hand.handedness.lower() == self.locked_handedness.lower()
                ),
                None,
            )
            if selected is None:
                self.valid = False
                return None, "Locked hand not visible"
        else:
            selected = max(candidates, key=lambda hand: hand.confidence)
            if self.locked_handedness is None:
                self.locked_handedness = selected.handedness

        if selected.confidence < self.config.min_detection_confidence:
            self.valid = False
            return selected, "Detection confidence too low"
        if not palm_facing_camera(selected, self.config, mirrored):
            self.valid = False
            return selected, "Show the palm toward the camera"

        lm = selected.landmarks
        palm_size = max(
            math.hypot(
                lm[WRIST].x - lm[MIDDLE_MCP].x,
                lm[WRIST].y - lm[MIDDLE_MCP].y,
            ),
            1e-4,
        )
        anchor = _palm_anchor_point(selected)
        self._history.append((timestamp_s, anchor, palm_size))
        cutoff = timestamp_s - self.config.validation_s
        self._history = [item for item in self._history if item[0] >= cutoff]
        jitter = landmark_jitter_ratio(self._history)
        if jitter > self.config.stability_ratio:
            self.valid = False
            self._stable_since = None
            return selected, "Hold palm steady"

        if self._stable_since is None:
            self._stable_since = timestamp_s
        held = timestamp_s - self._stable_since
        if held >= self.config.validation_s:
            self.valid = True
            return selected, "Locked hand equipped"
        self.valid = False
        return selected, "Validating hand"
