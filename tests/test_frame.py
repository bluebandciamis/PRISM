"""Unit tests for VirtualFrame geometry, rotation, smoothing, and rasterized mask."""

import math

import numpy as np

from prism.config import FrameConfig
from prism.frame import (
    FrameController,
    VirtualFrame,
    compute_rotated_rect_mask,
    frame_from_two_points,
    lerp_angle,
    normalize_angle,
)


def test_frame_from_two_points_horizontal():
    cfg = FrameConfig()
    f = frame_from_two_points((0.3, 0.5), (0.7, 0.5), aspect_ratio=16.0 / 9.0, config=cfg)
    assert f.is_visible
    assert math.isclose(f.center_x, 0.5, abs_tol=1e-5)
    assert math.isclose(f.center_y, 0.5, abs_tol=1e-5)
    assert math.isclose(f.width, 0.4, abs_tol=1e-5)
    assert math.isclose(f.rotation_rad, 0.0, abs_tol=1e-5)


def test_frame_from_swapped_points_no_180_flip():
    cfg = FrameConfig()
    f1 = frame_from_two_points((0.25, 0.4), (0.75, 0.6), aspect_ratio=16.0 / 9.0, config=cfg)
    f2 = frame_from_two_points((0.75, 0.6), (0.25, 0.4), aspect_ratio=16.0 / 9.0, config=cfg)
    assert math.isclose(f1.rotation_rad, f2.rotation_rad, abs_tol=1e-6)
    assert math.isclose(f1.center_x, f2.center_x, abs_tol=1e-6)


def test_lerp_angle_wraps_shortest_path():
    a = math.radians(170.0)
    b = math.radians(-170.0)
    mid = lerp_angle(a, b, 0.5)
    assert abs(normalize_angle(mid - math.pi)) < 1e-4


def test_rotated_frame_contains_point():
    vf = VirtualFrame(center_x=0.5, center_y=0.5, width=0.4, height=0.15, rotation_rad=math.pi / 4, is_visible=True, opacity=1.0)
    assert vf.contains_point(0.5, 0.5, aspect_ratio=1.0)
    # Point far along unrotated X axis should fall outside the 45-degree rotated thin rectangle.
    assert not vf.contains_point(0.7, 0.5, aspect_ratio=1.0)
    # Point along rotated diagonal should fall inside.
    assert vf.contains_point(0.60, 0.60, aspect_ratio=1.0)


def test_rotated_rect_mask_respects_rotation():
    vf = VirtualFrame(center_x=0.5, center_y=0.5, width=0.45, height=0.12, rotation_rad=math.pi / 4, is_visible=True, opacity=1.0)
    mask = compute_rotated_rect_mask(vf, out_w=200, out_h=200, feather_px=1.0)
    assert mask[100, 100] > 0.99  # center inside
    assert mask[100, 145] < 0.05  # unrotated X wing outside rotated thin rect
    assert mask[128, 128] > 0.90  # along +45 deg diagonal inside
    assert mask[5, 5] == 0.0      # far corner untouched


def test_frame_controller_manual_controls_clamp():
    ctrl = FrameController()
    ctrl.show_default(16.0 / 9.0)
    ctrl.translate(10.0, -10.0)
    assert ctrl.frame.center_x <= 1.0 + ctrl.config.center_margin
    assert ctrl.frame.center_y >= -ctrl.config.center_margin
    ctrl.scale(100.0, 16.0 / 9.0)
    assert ctrl.frame.width <= ctrl.config.max_width
    ctrl.scale(0.001, 16.0 / 9.0)
    assert ctrl.frame.width >= ctrl.config.min_width


def test_frame_controller_aspect_ratio_presets():
    ctrl = FrameController()
    preview_aspect = 16.0 / 9.0
    ctrl.show_default(preview_aspect)
    w_before = ctrl.frame.width
    ctrl.set_aspect_ratio(1.0, preview_aspect)
    assert math.isclose(ctrl.frame.width, w_before, abs_tol=1e-6)
    expected_h = min(ctrl.config.max_height, w_before * preview_aspect)
    assert math.isclose(ctrl.frame.height, expected_h, abs_tol=1e-5)

    # New default frame honors active aspect ratio until reset.
    ctrl.dismiss()
    ctrl.set_aspect_ratio(4.0 / 3.0, preview_aspect)
    ctrl.show_default(preview_aspect)
    expected_43_h = (ctrl.frame.width * preview_aspect) / (4.0 / 3.0)
    assert math.isclose(ctrl.frame.height, expected_43_h, abs_tol=1e-5)

    ctrl.reset()
    assert math.isclose(ctrl.frame_aspect_ratio, ctrl.config.default_aspect_ratio, abs_tol=1e-6)
