"""Synthetic THANOS dissolve lifecycle tests."""

import numpy as np

from prism.thanos.infinity_effect import InfinityEffect


def test_dissolve_lifecycle() -> None:
    effect = InfinityEffect()
    frame = np.full((90, 160, 3), 100, dtype=np.uint8)
    mask = np.zeros((90, 160), dtype=np.float32)
    mask[20:70, 50:110] = 1.0
    effect.start(frame, mask, 10.0)
    assert effect.phase == "CHARGE"
    assert effect.update(10.1)[0] == "CHARGE"
    assert effect.update(10.8)[0] == "DISSOLVE"
    assert effect.update(12.2)[0] == "COOLDOWN"


def test_clean_plate_overrides_background() -> None:
    effect = InfinityEffect()
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    mask = np.zeros((60, 80), dtype=np.float32)
    mask[:, 30:50] = 1.0
    clean = np.full_like(frame, 180)
    effect.capture_clean_plate(clean)
    effect.start(frame, mask, 1.0)
    assert np.mean(effect.background) > 100.0


def test_reset_releases_snapshot() -> None:
    effect = InfinityEffect()
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    mask = np.ones((40, 60), dtype=np.float32)
    effect.start(frame, mask, 1.0)
    effect.reset()
    assert effect.snapshot is None
    assert effect.mask is None
    assert effect.background is None
