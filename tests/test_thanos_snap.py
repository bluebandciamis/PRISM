"""Synthetic THANOS snap detector tests."""

from prism.hand_tracking import HandLandmark, TrackedHand
from prism.thanos.snap_detector import SnapDetector

WRIST = 0
THUMB = 4
MIDDLE_MCP = 9
MIDDLE_TIP = 12


def _hand(distance: float) -> TrackedHand:
    lm = [HandLandmark(0.5, 0.5, 0.0) for _ in range(21)]
    lm[WRIST] = HandLandmark(0.5, 0.7, 0.0)
    lm[MIDDLE_MCP] = HandLandmark(0.5, 0.5, 0.0)
    lm[THUMB] = HandLandmark(0.5 - distance * 0.2, 0.5, 0.0)
    lm[MIDDLE_TIP] = HandLandmark(0.5, 0.5, 0.0)
    return TrackedHand(tuple(lm), "Right", 1.0)


def test_fast_snap_fires() -> None:
    detector = SnapDetector()
    fired = False
    timestamp = 1.0
    for distance in (0.80, 0.68, 0.56, 0.44, 0.34, 0.30):
        timestamp += 0.020
        fired, _ = detector.update(_hand(distance), timestamp, gated=True)
    for _ in range(5):
        timestamp += 0.020
        detector.update(_hand(0.30), timestamp, gated=True)
    timestamp += 0.020
    fired, _ = detector.update(_hand(0.62), timestamp, gated=True)
    assert fired is True


def test_slow_pinch_never_fires() -> None:
    detector = SnapDetector()
    fired = False
    timestamp = 1.0
    for distance in (0.80, 0.78, 0.76, 0.74, 0.72, 0.70, 0.68, 0.66, 0.64, 0.62):
        timestamp += 0.050
        fired, _ = detector.update(_hand(distance), timestamp, gated=True)
    timestamp += 0.050
    fired, _ = detector.update(_hand(0.80), timestamp, gated=True)
    assert fired is False


def test_cooldown_rejects_immediate_snap() -> None:
    detector = SnapDetector()
    timestamp = 1.0
    for distance in (0.80, 0.68, 0.56, 0.44, 0.34, 0.30):
        timestamp += 0.020
        detector.update(_hand(distance), timestamp, gated=True)
    for _ in range(5):
        timestamp += 0.020
        detector.update(_hand(0.30), timestamp, gated=True)
    timestamp += 0.020
    fired, _ = detector.update(_hand(0.62), timestamp, gated=True)
    assert fired is True
    fired, _ = detector.update(_hand(0.62), timestamp + 0.020, gated=True)
    assert fired is False
