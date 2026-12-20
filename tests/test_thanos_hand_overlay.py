"""Synthetic tests for THANOS hand validation and gauntlet overlay."""

import numpy as np

from prism.coordinates import CoordinateMapper
from prism.hand_tracking import HandLandmark, TrackedHand
from prism.thanos.build_overlay import build
from prism.thanos.gauntlet_overlay import GauntletOverlay
from prism.thanos.hand_authentication import HandAuthenticator, palm_facing_camera


def _hand(confidence: float = 1.0, handedness: str = "Right") -> TrackedHand:
    lm = [HandLandmark(0.5, 0.5, 0.0) for _ in range(21)]
    lm[0] = HandLandmark(0.50, 0.50, 0.0)
    lm[5] = HandLandmark(0.43, 0.56, 0.0)
    lm[9] = HandLandmark(0.50, 0.38, 0.0)
    lm[13] = HandLandmark(0.57, 0.44, 0.0)
    lm[17] = HandLandmark(0.62, 0.50, 0.0)
    return TrackedHand(tuple(lm), handedness, confidence)


def test_palm_orientation_and_low_confidence() -> None:
    auth = HandAuthenticator()
    hand = _hand()
    assert palm_facing_camera(hand, auth.config, mirrored=True) is True
    selected, reason = auth.update((_hand(confidence=0.20),), 1.0, mirrored=True)
    assert selected is not None
    assert "confidence" in reason


def test_stability_locks_handedness() -> None:
    auth = HandAuthenticator()
    hand = _hand(handedness="Right")
    for timestamp in (0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3):
        selected, _ = auth.update((hand,), timestamp, mirrored=True)
    assert selected is not None
    assert auth.locked_handedness == "Right"
    selected, _ = auth.update((_hand(handedness="Left"),), 1.5, mirrored=True)
    assert selected is None


def test_tracking_loss_resets_valid_state() -> None:
    auth = HandAuthenticator()
    auth.update((), 5.0, mirrored=True)
    auth.update((), 5.6, mirrored=True)
    assert auth.visible is False
    assert auth.valid is False


def test_placeholder_overlay_render_and_metadata() -> None:
    real_asset, anchors = build()
    assert real_asset is False
    assert anchors["placeholder"] is True
    overlay = GauntletOverlay()
    rendered = overlay.render(
        np.zeros((720, 1280, 4), dtype=np.uint8),
        _hand(),
        CoordinateMapper(1280, 720, True),
        1.0,
        fade=1.0,
    )
    assert rendered.shape == (720, 1280, 4)
