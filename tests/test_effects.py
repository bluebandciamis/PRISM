"""Unit tests for all 8 visual effects, frame mask containment, and mask policies."""

import numpy as np

from prism.config import EffectType, MaskMode
from prism.effects_cpu import apply_effect_cpu, composite_effect_cpu
from prism.frame import VirtualFrame


def _sample_image(w: int = 160, h: int = 120) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = (xx * 255 // w).astype(np.uint8)
    img[:, :, 1] = (yy * 255 // h).astype(np.uint8)
    img[:, :, 2] = 180
    return img


def test_all_eight_effects_run_and_preserve_shape():
    img = _sample_image()
    for eff in EffectType:
        out = apply_effect_cpu(img, eff, time_s=1.25, intensity=0.9)
        assert out.shape == img.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, img), f"{eff} did not modify pixels"


def test_inside_mask_leaves_outside_pixels_unchanged():
    img = _sample_image()
    vf = VirtualFrame(center_x=0.5, center_y=0.5, width=0.4, height=0.4, rotation_rad=0.45, is_visible=True, opacity=1.0)
    out = composite_effect_cpu(img, vf, EffectType.NEGATIVE, mask_mode=MaskMode.INSIDE, time_s=0.0, intensity=1.0)
    # Far top-left corner must stay identical to original camera pixel.
    assert np.array_equal(out[0, 0], img[0, 0])
    # Center pixel must be inverted.
    assert np.array_equal(out[60, 80], 255 - img[60, 80])


def test_outside_mask_inverts_region():
    img = _sample_image()
    vf = VirtualFrame(center_x=0.5, center_y=0.5, width=0.4, height=0.4, rotation_rad=0.0, is_visible=True, opacity=1.0)
    out = composite_effect_cpu(img, vf, EffectType.NEGATIVE, mask_mode=MaskMode.OUTSIDE, time_s=0.0, intensity=1.0)
    # Center stays original; corner gets inverted.
    assert np.array_equal(out[60, 80], img[60, 80])
    assert np.array_equal(out[0, 0], 255 - img[0, 0])
