"""Centralized coordinate mapping between camera, preview, and frame spaces.

Coordinate spaces used in PRISM:
- ``sensor``: raw frame returned by OpenCV VideoCapture (top-left origin, pixels).
- ``preview``: horizontally mirrored (when mirror=True) normalized coordinates
  in ``[0.0, 1.0]`` with origin at the top-left corner of the displayed view.
- ``screen_px``: integer/float pixel coordinates in the rendered output surface.
- ``gl_uv``: OpenGL texture/screen UV coordinates in ``[0.0, 1.0]`` with origin
  at the bottom-left corner (Y flipped relative to ``preview``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CoordinateMapper:
    """Single source of truth for coordinate transforms across all modules."""

    frame_width: int
    frame_height: int
    mirror: bool = True

    @property
    def aspect_ratio(self) -> float:
        """Preview width divided by height (falls back to 16:9 if invalid)."""
        if self.frame_height <= 0 or self.frame_width <= 0:
            return 16.0 / 9.0
        return float(self.frame_width) / float(self.frame_height)

    def sensor_norm_to_preview(self, x: float, y: float) -> tuple[float, float]:
        """Convert unmirrored normalized camera coords to preview coords."""
        px = (1.0 - x) if self.mirror else x
        return (px, y)

    def preview_to_sensor_norm(self, x: float, y: float) -> tuple[float, float]:
        """Convert preview coords back to unmirrored normalized camera coords."""
        sx = (1.0 - x) if self.mirror else x
        return (sx, y)

    def preview_to_pixel(self, x: float, y: float) -> tuple[int, int]:
        """Convert normalized preview coords [0, 1] to pixel coords."""
        px = int(round(x * max(self.frame_width - 1, 1)))
        py = int(round(y * max(self.frame_height - 1, 1)))
        return (px, py)

    def pixel_to_preview(self, px: float, py: float) -> tuple[float, float]:
        """Convert pixel coords in the preview surface to normalized [0, 1]."""
        w = max(float(self.frame_width), 1.0)
        h = max(float(self.frame_height), 1.0)
        return (px / w, py / h)

    def sensor_px_to_preview(self, sx: float, sy: float) -> tuple[float, float]:
        """Convert raw (unmirrored) camera pixel coordinates to preview [0, 1]."""
        w = max(float(self.frame_width), 1.0)
        h = max(float(self.frame_height), 1.0)
        return self.sensor_norm_to_preview(sx / w, sy / h)

    def preview_to_gl_uv(self, x: float, y: float) -> tuple[float, float]:
        """Convert top-left preview coords to bottom-left OpenGL UV coords."""
        return (x, 1.0 - y)

    def sensor_box_to_preview(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> tuple[float, float, float, float]:
        """Convert raw camera pixel box (x1, y1, x2, y2) to normalized preview box.

        Preserves left < right after horizontal mirroring.
        """
        px1, py1 = self.sensor_px_to_preview(x1, y1)
        px2, py2 = self.sensor_px_to_preview(x2, y2)
        return (min(px1, px2), min(py1, py2), max(px1, px2), max(py1, py2))
