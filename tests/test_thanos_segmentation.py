"""Synthetic segmentation fallback tests."""

import numpy as np

from prism.thanos.human_target import HumanTargetWorker, postprocess_mask


def test_no_mask_is_unreliable() -> None:
    worker = HumanTargetWorker(model_path=None)
    result = worker.get_latest()
    assert result.mask is None
    assert result.reliable is False


def test_empty_mask_is_rejected() -> None:
    mask, reliable, status = postprocess_mask(
        np.zeros((100, 100), dtype=np.float32),
        0.55,
        0.015,
        0.75,
    )
    assert mask is None
    assert reliable is False
    assert "too small" in status or "No" in status


def test_largest_component_is_reliable() -> None:
    mask = np.zeros((100, 100), dtype=np.float32)
    mask[20:80, 20:80] = 1.0
    result, reliable, status = postprocess_mask(mask, 0.55, 0.015, 0.75)
    assert reliable is True
    assert result is not None
    assert result.shape == mask.shape
