"""Virtual frame data model, pure geometry math, smoothing, and mask generation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from prism.config import FrameConfig


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle in radians into ``[-pi, pi]``."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def lerp(current: float, target: float, alpha: float) -> float:
    """Linearly interpolate between ``current`` and ``target``."""
    a = min(max(alpha, 0.0), 1.0)
    return current + (target - current) * a


def lerp_angle(current_rad: float, target_rad: float, alpha: float) -> float:
    """Interpolate along the shortest angular arc between two angles."""
    delta = normalize_angle(target_rad - current_rad)
    return normalize_angle(current_rad + delta * min(max(alpha, 0.0), 1.0))


@dataclass(frozen=True)
class VirtualFrame:
    """Immutable state of the user-manipulated virtual rectangular frame.

    All coordinates are in normalized preview space ``[0, 1]`` (top-left origin):
    - ``center_x``, ``center_y``: frame center.
    - ``width``, ``height``: frame extents expressed in normalized preview units.
      When converting to physical aspect-corrected geometry, use ``aspect_ratio``.
    - ``rotation_rad``: counter-clockwise rotation in screen-aspect-corrected space
      (matching standard ``atan2(dy * height, dx * width)`` visual angle).
    """

    center_x: float = 0.5
    center_y: float = 0.5
    width: float = 0.44
    height: float = 0.44 * (16.0 / 9.0) / (16.0 / 9.0)
    rotation_rad: float = 0.0
    is_visible: bool = False
    is_locked: bool = False
    opacity: float = 0.0

    def corners_normalized(self, aspect_ratio: float) -> list[tuple[float, float]]:
        """Return the 4 rotated corner points in normalized preview coords [TL, TR, BR, BL]."""
        aspect = aspect_ratio if aspect_ratio > 1e-6 else (16.0 / 9.0)
        # Work in isotropic space where X is scaled by aspect_ratio and Y is 1.0.
        hw = self.width * 0.5 * aspect
        hh = self.height * 0.5
        cos_a = math.cos(self.rotation_rad)
        sin_a = math.sin(self.rotation_rad)

        local = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        corners: list[tuple[float, float]] = []
        for lx, ly in local:
            rx = lx * cos_a - ly * sin_a
            ry = lx * sin_a + ly * cos_a
            corners.append((self.center_x + rx / aspect, self.center_y + ry))
        return corners

    def contains_point(self, x: float, y: float, aspect_ratio: float) -> bool:
        """Test whether a normalized preview point ``(x, y)`` lies inside the frame."""
        if not self.is_visible:
            return False
        aspect = aspect_ratio if aspect_ratio > 1e-6 else (16.0 / 9.0)
        dx = (x - self.center_x) * aspect
        dy = y - self.center_y
        cos_a = math.cos(-self.rotation_rad)
        sin_a = math.sin(-self.rotation_rad)
        lx = dx * cos_a - dy * sin_a
        ly = dx * sin_a + dy * cos_a
        return abs(lx) <= (self.width * 0.5 * aspect) and abs(ly) <= (self.height * 0.5)


def frame_from_two_points(
    p1: tuple[float, float],
    p2: tuple[float, float],
    aspect_ratio: float,
    config: FrameConfig,
    frame_aspect_ratio: float | None = None,
) -> VirtualFrame:
    """Compute a clamped ``VirtualFrame`` from two normalized pinch points.

    The line between ``p1`` and ``p2`` defines the frame's horizontal axis and
    width; height is derived from ``frame_aspect_ratio`` (default 16:9).
    Points are ordered left-to-right to avoid sudden 180-degree flips.
    """
    aspect = aspect_ratio if aspect_ratio > 1e-6 else (16.0 / 9.0)
    f_aspect = frame_aspect_ratio if frame_aspect_ratio is not None else config.default_aspect_ratio

    # Stabilize horizontal ordering by X (tie-break by Y).
    left, right = (p1, p2) if (p1[0], p1[1]) <= (p2[0], p2[1]) else (p2, p1)

    cx = (left[0] + right[0]) * 0.5
    cy = (left[1] + right[1]) * 0.5

    # Compute true isotropic distance & angle so rotated rectangles stay square visually.
    dx_iso = (right[0] - left[0]) * aspect
    dy_iso = right[1] - left[1]
    dist_iso = math.hypot(dx_iso, dy_iso)
    angle = math.atan2(dy_iso, dx_iso)

    # Convert isotropic width back to normalized preview width.
    width = max(config.min_width, min(config.max_width, dist_iso / aspect))
    # Height in preview-normalized Y units such that visual ratio matches f_aspect.
    height = (width * aspect) / max(f_aspect, 0.25)
    height = max(config.min_height, min(config.max_height, height))

    lo = -config.center_margin
    hi = 1.0 + config.center_margin
    cx = max(lo, min(hi, cx))
    cy = max(lo, min(hi, cy))

    return VirtualFrame(
        center_x=cx,
        center_y=cy,
        width=width,
        height=height,
        rotation_rad=normalize_angle(angle),
        is_visible=True,
        is_locked=False,
        opacity=1.0,
    )


def default_center_frame(
    aspect_ratio: float,
    config: FrameConfig,
    frame_aspect_ratio: float | None = None,
) -> VirtualFrame:
    """Create a balanced rectangular frame centered in the preview."""
    aspect = aspect_ratio if aspect_ratio > 1e-6 else (16.0 / 9.0)
    f_aspect = frame_aspect_ratio if frame_aspect_ratio is not None else config.default_aspect_ratio
    width = 0.46
    height = max(config.min_height, min(config.max_height, (width * aspect) / max(f_aspect, 0.25)))
    return VirtualFrame(
        center_x=0.5,
        center_y=0.5,
        width=width,
        height=height,
        rotation_rad=0.0,
        is_visible=True,
        is_locked=True,
        opacity=1.0,
    )


def compute_rotated_rect_mask(
    frame: VirtualFrame,
    out_w: int,
    out_h: int,
    feather_px: float = 1.5,
) -> np.ndarray:
    """Rasterize the frame into a smooth float32 mask in ``[0, 1]`` of shape ``(out_h, out_w)``.

    Uses exact rotated signed-distance math in isotropic pixel coordinates so
    effects never leak outside the rotated frame boundary.
    """
    if not frame.is_visible or frame.opacity <= 0.001 or out_w <= 0 or out_h <= 0:
        return np.zeros((max(out_h, 0), max(out_w, 0)), dtype=np.float32)

    aspect = float(out_w) / float(out_h)
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)
    dx = (xs[None, :] - np.float32(frame.center_x)) * np.float32(aspect)
    dy = ys[:, None] - np.float32(frame.center_y)

    cos_a = np.float32(math.cos(-frame.rotation_rad))
    sin_a = np.float32(math.sin(-frame.rotation_rad))
    lx = np.abs(dx * cos_a - dy * sin_a)
    ly = np.abs(dx * sin_a + dy * cos_a)

    hw = np.float32(frame.width * 0.5 * aspect)
    hh = np.float32(frame.height * 0.5)

    # Distance to nearest rectangle edge in isotropic units (negative = inside).
    sdf = np.maximum(lx - hw, ly - hh)
    feather = np.float32(max(feather_px, 0.25) / float(out_h))
    mask = np.clip(0.5 - sdf / (2.0 * feather), 0.0, 1.0)
    return (mask * np.float32(frame.opacity)).astype(np.float32, copy=False)


class FrameController:
    """Owns the active ``VirtualFrame``, temporal smoothing, and manual fallback controls."""

    def __init__(self, config: FrameConfig | None = None) -> None:
        self.config = config or FrameConfig()
        self.frame = VirtualFrame()
        self._has_smoothed = False
        self.frame_aspect_ratio = self.config.default_aspect_ratio

    def reset(self) -> None:
        """Dismiss the frame and clear smoothing state."""
        self.frame = VirtualFrame()
        self._has_smoothed = False
        self.frame_aspect_ratio = self.config.default_aspect_ratio

    def show_default(self, aspect_ratio: float) -> VirtualFrame:
        """Show a centered locked frame (for keyboard fallback)."""
        self.frame = default_center_frame(
            aspect_ratio, self.config, frame_aspect_ratio=self.frame_aspect_ratio
        )
        self._has_smoothed = True
        return self.frame

    def set_aspect_ratio(self, ratio: float, preview_aspect: float) -> VirtualFrame:
        """Update the target frame aspect ratio and adjust visible frame height."""
        self.frame_aspect_ratio = max(0.25, float(ratio))
        if not self.frame.is_visible:
            return self.frame
        aspect = preview_aspect if preview_aspect > 1e-6 else (16.0 / 9.0)
        new_h = (self.frame.width * aspect) / self.frame_aspect_ratio
        new_h = max(self.config.min_height, min(self.config.max_height, new_h))
        self.frame = replace(self.frame, height=new_h)
        return self.frame

    def update_from_pinches(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        aspect_ratio: float,
        dt_s: float = 1.0 / 30.0,
    ) -> VirtualFrame:
        """Smoothly update the frame from two active pinch points."""
        target = frame_from_two_points(
            p1, p2, aspect_ratio, self.config, frame_aspect_ratio=self.frame_aspect_ratio
        )
        if not self._has_smoothed or not self.frame.is_visible:
            self.frame = target
            self._has_smoothed = True
            return self.frame

        # Make EMA smoothing frame-rate independent around a 30 Hz reference.
        rate = max(0.05, min(4.0, dt_s * 30.0))
        a_pos = 1.0 - (1.0 - self.config.position_smoothing) ** rate
        a_size = 1.0 - (1.0 - self.config.size_smoothing) ** rate
        a_rot = 1.0 - (1.0 - self.config.rotation_smoothing) ** rate

        self.frame = VirtualFrame(
            center_x=lerp(self.frame.center_x, target.center_x, a_pos),
            center_y=lerp(self.frame.center_y, target.center_y, a_pos),
            width=lerp(self.frame.width, target.width, a_size),
            height=lerp(self.frame.height, target.height, a_size),
            rotation_rad=lerp_angle(self.frame.rotation_rad, target.rotation_rad, a_rot),
            is_visible=True,
            is_locked=False,
            opacity=min(1.0, self.frame.opacity + dt_s * 6.0),
        )
        return self.frame

    def lock(self) -> VirtualFrame:
        """Freeze the frame in place while keeping it visible."""
        if self.frame.is_visible:
            self.frame = replace(self.frame, is_locked=True)
        return self.frame

    def unlock(self) -> VirtualFrame:
        """Allow gesture manipulation again."""
        if self.frame.is_visible:
            self.frame = replace(self.frame, is_locked=False)
        return self.frame

    def dismiss(self) -> VirtualFrame:
        """Hide the frame cleanly."""
        self.frame = VirtualFrame(
            center_x=self.frame.center_x,
            center_y=self.frame.center_y,
            width=self.frame.width,
            height=self.frame.height,
            rotation_rad=self.frame.rotation_rad,
            is_visible=False,
            is_locked=False,
            opacity=0.0,
        )
        self._has_smoothed = False
        return self.frame

    def translate(self, dx: float, dy: float) -> VirtualFrame:
        """Manually move the frame by normalized delta (keyboard/mouse fallback)."""
        if not self.frame.is_visible:
            return self.frame
        lo = -self.config.center_margin
        hi = 1.0 + self.config.center_margin
        self.frame = replace(
            self.frame,
            center_x=max(lo, min(hi, self.frame.center_x + dx)),
            center_y=max(lo, min(hi, self.frame.center_y + dy)),
        )
        return self.frame

    def scale(self, factor: float, aspect_ratio: float) -> VirtualFrame:
        """Manually scale the frame uniformly by ``factor``."""
        if not self.frame.is_visible:
            return self.frame
        aspect = aspect_ratio if aspect_ratio > 1e-6 else (16.0 / 9.0)
        new_w = max(self.config.min_width, min(self.config.max_width, self.frame.width * factor))
        new_h = (new_w * aspect) / max(self.frame_aspect_ratio, 0.25)
        new_h = max(self.config.min_height, min(self.config.max_height, new_h))
        self.frame = replace(self.frame, width=new_w, height=new_h)
        return self.frame

    def rotate(self, delta_rad: float) -> VirtualFrame:
        """Manually rotate the frame by ``delta_rad`` radians."""
        if not self.frame.is_visible:
            return self.frame
        self.frame = replace(
            self.frame,
            rotation_rad=normalize_angle(self.frame.rotation_rad + delta_rad),
        )
        return self.frame

    def step_opacity(self, dt_s: float, visible: bool) -> None:
        """Smoothly animate frame visibility."""
        target = 1.0 if visible else 0.0
        speed = 7.0 if visible else 5.0
        new_op = lerp(self.frame.opacity, target, min(1.0, dt_s * speed))
        if not visible and new_op < 0.01:
            new_op = 0.0
        self.frame = replace(self.frame, is_visible=visible or new_op > 0.0, opacity=new_op)
