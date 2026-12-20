"""Pure NumPy / OpenCV effect implementations and software compositor.

Serves two roles:
1. Automatic fallback renderer if OpenGL / ModernGL context creation fails.
2. Deterministic reference implementation for unit testing mask containment
   and effect correctness without requiring a GPU window.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from prism.config import EffectType, MaskMode
from prism.frame import VirtualFrame, compute_rotated_rect_mask
from prism.object_detection import combine_masks


def apply_effect_cpu(
    frame_bgr: np.ndarray,
    effect: EffectType,
    time_s: float = 0.0,
    intensity: float = 1.0,
) -> np.ndarray:
    """Apply one of PRISM's 8 effects to a BGR uint8 image."""
    h, w = frame_bgr.shape[:2]
    amp = float(np.clip(intensity, 0.0, 1.0))
    if amp <= 0.001 or h == 0 or w == 0:
        return frame_bgr.copy()

    if effect == EffectType.NEGATIVE:
        out = 255 - frame_bgr
        return out

    if effect == EffectType.NIGHT_VISION:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # Slight contrast lift + subtle scanline shimmer.
        lum = np.clip(np.power(gray, 0.78) * 1.12, 0.0, 1.0)
        scan = 0.92 + 0.08 * np.sin((np.arange(h, dtype=np.float32)[:, None] * 1.2) + time_s * 12.0)
        lum = lum * scan
        out = np.zeros((h, w, 3), dtype=np.float32)
        out[:, :, 0] = lum * 0.14
        out[:, :, 1] = lum * 1.0
        out[:, :, 2] = lum * 0.24
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    if effect == EffectType.FROSTED_GLASS:
        small = cv2.resize(frame_bgr, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        k = int(round(9 + 18 * amp)) | 1
        blurred = cv2.GaussianBlur(small, (k, k), sigmaX=0)
        up = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        tint = np.array([245.0, 228.0, 200.0], dtype=np.float32)  # cool icy BGR tint
        frosted = up * 0.86 + tint * 0.14
        return np.clip(frosted, 0, 255).astype(np.uint8)

    if effect == EffectType.CYBER_GLITCH:
        shift = max(2, int(round(12 * amp)))
        b, g, r = cv2.split(frame_bgr)
        out = np.empty_like(frame_bgr)
        out[:, :, 0] = np.roll(b, -shift, axis=1)
        out[:, :, 1] = g
        out[:, :, 2] = np.roll(r, shift, axis=1)
        # Animated horizontal slice displacements.
        band_h = max(8, h // 22)
        for bi in range(0, h, band_h):
            phase = math.sin(bi * 0.13 + time_s * 9.5) * math.cos(bi * 0.07 - time_s * 4.3)
            if abs(phase) > 0.62:
                dx = int(round(phase * 28.0 * amp))
                out[bi : bi + band_h] = np.roll(out[bi : bi + band_h], dx, axis=1)
        # Subtle CRT scanlines.
        out[::3] = (out[::3].astype(np.float32) * 0.80).astype(np.uint8)
        return out

    if effect == EffectType.RGB_SPLIT:
        shift_x = max(2, int(round(16 * amp * (0.75 + 0.25 * math.sin(time_s * 2.5)))))
        shift_y = max(1, int(round(5 * amp * math.cos(time_s * 1.9))))
        b, g, r = cv2.split(frame_bgr)
        out = np.empty_like(frame_bgr)
        out[:, :, 0] = np.roll(np.roll(b, -shift_x, axis=1), shift_y, axis=0)
        out[:, :, 1] = g
        out[:, :, 2] = np.roll(np.roll(r, shift_x, axis=1), -shift_y, axis=0)
        return out

    if effect == EffectType.PIXELATE:
        block = max(4, int(round(6 + 18 * amp)))
        sw = max(1, w // block)
        sh = max(1, h // block)
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    if effect == EffectType.WIREFRAME:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.clip(np.hypot(gx, gy) / 140.0, 0.0, 1.0)
        mag = np.power(mag, 0.85)
        base = frame_bgr.astype(np.float32) * 0.14
        # Neon cyan + magenta edge highlight (BGR).
        base[:, :, 0] += mag * 255.0
        base[:, :, 1] += mag * 235.0
        base[:, :, 2] += mag * 90.0
        return np.clip(base, 0, 255).astype(np.uint8)

    if effect == EffectType.LIQUID:
        # Downsampled coordinate grid keeps CPU liquid warp fast.
        xs = np.arange(w, dtype=np.float32)
        ys = np.arange(h, dtype=np.float32)
        grid_x, grid_y = np.meshgrid(xs, ys)
        wave_amp = 14.0 * amp
        map_x = grid_x + wave_amp * np.sin(grid_y * 0.045 + time_s * 3.1)
        map_y = grid_y + wave_amp * np.cos(grid_x * 0.038 - time_s * 2.6)
        warped = cv2.remap(
            frame_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        # Subtle iridescent cyan-violet tint.
        tinted = warped.astype(np.float32)
        tinted[:, :, 0] *= 1.08
        tinted[:, :, 2] *= 1.05
        return np.clip(tinted, 0, 255).astype(np.uint8)

    return frame_bgr.copy()


def composite_effect_cpu(
    frame_bgr: np.ndarray,
    virtual_frame: VirtualFrame,
    effect: EffectType,
    mask_mode: MaskMode = MaskMode.INSIDE,
    object_mask: np.ndarray | None = None,
    has_objects_enabled: bool = False,
    time_s: float = 0.0,
    intensity: float = 1.0,
) -> np.ndarray:
    """Composite the selected effect using the rotated frame mask and optional object mask."""
    h, w = frame_bgr.shape[:2]
    frame_mask = compute_rotated_rect_mask(virtual_frame, w, h, feather_px=1.5)
    final_mask = combine_masks(frame_mask, object_mask, mask_mode, has_objects_enabled)
    alpha = np.clip(final_mask * float(np.clip(intensity, 0.0, 1.0)), 0.0, 1.0)
    if float(alpha.max()) <= 0.001:
        return frame_bgr.copy()

    effect_img = apply_effect_cpu(frame_bgr, effect, time_s=time_s, intensity=intensity)
    a3 = alpha[:, :, None]
    out = frame_bgr.astype(np.float32) * (1.0 - a3) + effect_img.astype(np.float32) * a3
    return np.clip(out, 0, 255).astype(np.uint8)
