"""Unit tests for CoordinateMapper mirroring, roundtrips, and aspect ratio."""

import math

from prism.coordinates import CoordinateMapper


def test_mirror_roundtrip():
    mapper = CoordinateMapper(frame_width=1280, frame_height=720, mirror=True)
    sx, sy = 0.25, 0.70
    px, py = mapper.sensor_norm_to_preview(sx, sy)
    assert math.isclose(px, 0.75, abs_tol=1e-6)
    assert math.isclose(py, 0.70, abs_tol=1e-6)

    rx, ry = mapper.preview_to_sensor_norm(px, py)
    assert math.isclose(rx, sx, abs_tol=1e-6)
    assert math.isclose(ry, sy, abs_tol=1e-6)


def test_unmirrored_identity():
    mapper = CoordinateMapper(frame_width=1920, frame_height=1080, mirror=False)
    assert mapper.sensor_norm_to_preview(0.3, 0.4) == (0.3, 0.4)
    assert math.isclose(mapper.aspect_ratio, 16.0 / 9.0, abs_tol=1e-6)


def test_gl_uv_flip_y():
    mapper = CoordinateMapper(frame_width=640, frame_height=480, mirror=True)
    u, v = mapper.preview_to_gl_uv(0.2, 0.25)
    assert math.isclose(u, 0.2, abs_tol=1e-6)
    assert math.isclose(v, 0.75, abs_tol=1e-6)


def test_sensor_box_mirror_preserves_ordering():
    mapper = CoordinateMapper(frame_width=1000, frame_height=500, mirror=True)
    x1, y1, x2, y2 = mapper.sensor_box_to_preview(100.0, 50.0, 300.0, 250.0)
    assert x1 < x2 and y1 < y2
    assert math.isclose(x1, 0.7, abs_tol=1e-6)
    assert math.isclose(x2, 0.9, abs_tol=1e-6)
    assert math.isclose(y1, 0.1, abs_tol=1e-6)
    assert math.isclose(y2, 0.5, abs_tol=1e-6)
