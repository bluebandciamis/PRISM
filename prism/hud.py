"""Modern glassmorphic HUD overlay rendered to an RGBA layer for PRISM."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from prism.config import (
    EFFECT_COLORS_RGB,
    EFFECT_LABELS,
    EffectType,
    InteractionState,
    MaskMode,
)
from prism.gestures import GestureFrameAnalysis, InteractionOutput
from prism.hand_tracking import HAND_CONNECTIONS, HandTrackingResult
from prism.object_detection import DetectionResult

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_THANOS_GOLD = (255, 198, 72)

_STATE_DOT_RGB: dict[InteractionState, tuple[int, int, int]] = {
    InteractionState.IDLE: (148, 168, 192),
    InteractionState.CREATING: (0, 238, 255),
    InteractionState.MANIPULATING: (0, 238, 255),
    InteractionState.LOCKED: (72, 240, 168),
    InteractionState.EFFECT_PICKER: (255, 255, 255),
    InteractionState.TRACKING_LOST: (255, 178, 72),
}


@dataclass(frozen=True)
class HudSnapshot:
    """Immutable snapshot of telemetry and UI state for drawing one HUD frame."""

    fps: float
    cam_fps: float
    hand_ms: float
    yolo_ms: float
    renderer_name: str
    camera_backend: str
    effect: EffectType
    mask_mode: MaskMode
    intensity: float
    interaction: InteractionOutput
    tracking: HandTrackingResult
    gestures: GestureFrameAnalysis
    detections: DetectionResult
    yolo_enabled: bool
    yolo_status: str
    class_filter: str | None
    show_hud: bool
    show_landmarks: bool
    paused: bool
    hand_backend_status: str
    toast_text: str = ""
    thanos_state: str = "DISABLED"
    thanos_status: str = "THANOS MODE OFF"
    thanos_debug: str = ""
    aspect_label: str = "16:9"
    show_guide: bool = False


def _text_size(text: str, scale: float, thickness: int = 1) -> tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(text, _FONT, scale, thickness)
    return tw, th


def _ellipsize(text: str, max_px: int, scale: float, thickness: int = 1) -> str:
    if max_px <= 16:
        return ""
    if _text_size(text, scale, thickness)[0] <= max_px:
        return text
    ellipsis = "..."
    lo, hi = 0, len(text)
    best = ellipsis
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ellipsis
        if _text_size(cand, scale, thickness)[0] <= max_px:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _draw_text(
    canvas: np.ndarray,
    text: str,
    pos: tuple[int, int],
    scale: float,
    color_rgba: tuple[int, int, int, int],
    thickness: int = 1,
) -> None:
    """Alpha-blend anti-aliased text without OpenCV's RGBA hole artifact."""
    if not text:
        return
    h, w = canvas.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, _FONT, scale, thickness)
    pad = 2
    x0 = max(0, pos[0] - pad)
    y0 = max(0, pos[1] - th - pad)
    x1 = min(w, pos[0] + tw + pad)
    y1 = min(h, pos[1] + baseline + pad)
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.putText(mask, text, (pos[0] - x0, pos[1] - y0), _FONT, scale, 255, thickness, cv2.LINE_AA)
    src_a = (mask.astype(np.float32) * (color_rgba[3] / (255.0 * 255.0)))[:, :, None]
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    dst_a = roi[:, :, 3:4] / 255.0
    out_a = src_a + dst_a * (1.0 - src_a)
    src_rgb = np.array(color_rgba[:3], dtype=np.float32)
    safe_a = np.maximum(out_a, 1e-5)
    out_rgb = (src_rgb * src_a + roi[:, :, :3] * dst_a * (1.0 - src_a)) / safe_a
    roi[:, :, :3] = np.where(out_a > 0.0, out_rgb, roi[:, :, :3])
    roi[:, :, 3:4] = out_a * 255.0
    canvas[y0:y1, x0:x1] = np.clip(roi, 0.0, 255.0).astype(np.uint8)


def _draw_rounded_rect(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    fill_rgba: tuple[int, int, int, int] | None = None,
    border_rgba: tuple[int, int, int, int] | None = None,
    thickness: int = 1,
    sheen: bool = False,
) -> None:
    """Draw a true anti-aliased rounded rectangle with optional top glass sheen."""
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if fill_rgba is not None:
        if r == 0:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), fill_rgba, thickness=-1)
        else:
            cv2.rectangle(canvas, (x1 + r, y1), (x2 - r, y2), fill_rgba, thickness=-1)
            cv2.rectangle(canvas, (x1, y1 + r), (x2, y2 - r), fill_rgba, thickness=-1)
            cv2.circle(canvas, (x1 + r, y1 + r), r, fill_rgba, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (x2 - r, y1 + r), r, fill_rgba, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (x1 + r, y2 - r), r, fill_rgba, thickness=-1, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (x2 - r, y2 - r), r, fill_rgba, thickness=-1, lineType=cv2.LINE_AA)

    if sheen and (x2 - x1) > 2 * r + 12:
        cv2.line(canvas, (x1 + r + 4, y1 + 1), (x2 - r - 4, y1 + 1), (255, 255, 255, 44), 1, cv2.LINE_AA)

    if border_rgba is not None and thickness > 0:
        if r == 0:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), border_rgba, thickness=thickness, lineType=cv2.LINE_AA)
        else:
            cv2.line(canvas, (x1 + r, y1), (x2 - r, y1), border_rgba, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x1 + r, y2), (x2 - r, y2), border_rgba, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x1, y1 + r), (x1, y2 - r), border_rgba, thickness, cv2.LINE_AA)
            cv2.line(canvas, (x2, y1 + r), (x2, y2 - r), border_rgba, thickness, cv2.LINE_AA)
            cv2.ellipse(canvas, (x1 + r, y1 + r), (r, r), 180, 0, 90, border_rgba, thickness, cv2.LINE_AA)
            cv2.ellipse(canvas, (x2 - r, y1 + r), (r, r), 270, 0, 90, border_rgba, thickness, cv2.LINE_AA)
            cv2.ellipse(canvas, (x2 - r, y2 - r), (r, r), 0, 0, 90, border_rgba, thickness, cv2.LINE_AA)
            cv2.ellipse(canvas, (x1 + r, y2 - r), (r, r), 90, 0, 90, border_rgba, thickness, cv2.LINE_AA)


def _draw_corner_brackets(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    length: int,
    color_rgba: tuple[int, int, int, int],
    thickness: int = 1,
) -> None:
    l = max(4, min(length, (x2 - x1) // 3, (y2 - y1) // 3))
    # Top-left
    cv2.line(canvas, (x1, y1), (x1 + l, y1), color_rgba, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + l), color_rgba, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(canvas, (x2, y1), (x2 - l, y1), color_rgba, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + l), color_rgba, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(canvas, (x1, y2), (x1 + l, y2), color_rgba, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - l), color_rgba, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(canvas, (x2, y2), (x2 - l, y2), color_rgba, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - l), color_rgba, thickness, cv2.LINE_AA)


def _draw_dashed_line(
    canvas: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color_rgba: tuple[int, int, int, int],
    dash_px: int = 8,
    gap_px: int = 6,
    thickness: int = 1,
) -> None:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = float(np.hypot(dx, dy))
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    step = dash_px + gap_px
    while pos < dist:
        end = min(pos + dash_px, dist)
        sx = int(round(p1[0] + ux * pos))
        sy = int(round(p1[1] + uy * pos))
        ex = int(round(p1[0] + ux * end))
        ey = int(round(p1[1] + uy * end))
        cv2.line(canvas, (sx, sy), (ex, ey), color_rgba, thickness, cv2.LINE_AA)
        pos += step


def effect_picker_rects(width: int, height: int) -> list[tuple[EffectType, tuple[int, int, int, int]]]:
    """Compute horizontal effect picker slot rectangles centered near bottom of screen."""
    effects = list(EffectType)
    count = len(effects)
    gap = 10
    total_w = min(max(320, width - 48), 1080)
    card_w = max(56, (total_w - gap * (count - 1)) // count)
    card_h = 62
    actual_w = card_w * count + gap * (count - 1)
    start_x = (width - actual_w) // 2
    y1 = max(84, height - 128)
    rects: list[tuple[EffectType, tuple[int, int, int, int]]] = []
    for i, eff in enumerate(effects):
        x1 = start_x + i * (card_w + gap)
        rects.append((eff, (x1, y1, x1 + card_w, y1 + card_h)))
    return rects


def hit_test_effect_picker(px: float, py: float, width: int, height: int) -> EffectType | None:
    """Return the EffectType hovered by normalized preview point ``(px, py)``."""
    x = int(round(px * width))
    y = int(round(py * height))
    for eff, (x1, y1, x2, y2) in effect_picker_rects(width, height):
        if x1 <= x <= x2 and y1 <= y <= y2:
            return eff
    return None


def _draw_yolo_overlays(canvas: np.ndarray, width: int, height: int, snap: HudSnapshot) -> None:
    if not (snap.yolo_enabled and snap.detections.objects):
        return
    target = snap.class_filter.lower() if snap.class_filter else None
    for obj in snap.detections.objects:
        is_match = target is None or obj.label.lower() == target
        bx1 = int(round(obj.x1 * width))
        by1 = int(round(obj.y1 * height))
        bx2 = int(round(obj.x2 * width))
        by2 = int(round(obj.y2 * height))
        col = (0, 240, 255, 225) if is_match else (130, 148, 170, 105)
        frame_dim = (0, 240, 255, 90) if is_match else (120, 138, 160, 55)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), frame_dim, 1, cv2.LINE_AA)
        _draw_corner_brackets(canvas, bx1, by1, bx2, by2, 14, col, 2 if is_match else 1)
        label = f"{obj.label.upper()}  {int(round(obj.confidence * 100))}%"
        tw, th = _text_size(label, 0.36, 1)
        chip_w = tw + 14
        chip_y2 = max(20, by1 - 2)
        chip_y1 = max(0, chip_y2 - (th + 10))
        _draw_rounded_rect(canvas, bx1, chip_y1, bx1 + chip_w, chip_y2, 5, (8, 14, 24, 198), col, 1)
        _draw_text(canvas, label, (bx1 + 7, chip_y2 - 5), 0.36, col, 1)


def _draw_landmarks(
    canvas: np.ndarray,
    width: int,
    height: int,
    snap: HudSnapshot,
    accent_rgb: tuple[int, int, int],
) -> None:
    if not (snap.show_landmarks and snap.tracking.hands):
        return
    ar, ag, ab = accent_rgb
    bone_glow = (ar, ag, ab, 52)
    bone_core = (ar, ag, ab, 175)
    accent_rgba = (ar, ag, ab, 240)

    is_thanos = snap.thanos_state != "DISABLED"
    for hand in snap.tracking.hands:
        pts = [(int(round(lm.x * width)), int(round(lm.y * height))) for lm in hand.landmarks]
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(canvas, pts[a], pts[b], bone_glow, 4, cv2.LINE_AA)
        for a, b in HAND_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(canvas, pts[a], pts[b], bone_core, 1, cv2.LINE_AA)
        for idx, (px, py) in enumerate(pts):
            if is_thanos and idx in (5, 9, 13, 17):
                # Highlight knuckle anchors for the 21-point Infinity Stone gauntlet mount.
                cv2.circle(canvas, (px, py), 6, (_THANOS_GOLD[0], _THANOS_GOLD[1], _THANOS_GOLD[2], 140), 1, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 3, (255, 240, 170, 240), -1, cv2.LINE_AA)
            elif is_thanos and idx in (4, 12):
                # Highlight thumb/middle snap pair.
                cv2.circle(canvas, (px, py), 8, (_THANOS_GOLD[0], _THANOS_GOLD[1], _THANOS_GOLD[2], 130), 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 4, (255, 255, 255, 245), -1, cv2.LINE_AA)
            elif idx in (4, 8):
                cv2.circle(canvas, (px, py), 9, (ar, ag, ab, 95), 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 5, (255, 255, 255, 245), -1, cv2.LINE_AA)
            elif idx in (12, 16, 20):
                cv2.circle(canvas, (px, py), 3, (220, 245, 255, 215), -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (px, py), 2, (190, 232, 255, 175), -1, cv2.LINE_AA)

    for hg in snap.gestures.hands:
        px = int(round(hg.pinch_point[0] * width))
        py = int(round(hg.pinch_point[1] * height))
        if hg.is_pinching:
            cv2.circle(canvas, (px, py), 20, (ar, ag, ab, 80), 2, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 14, accent_rgba, 2, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 4, (255, 255, 255, 255), -1, cv2.LINE_AA)

        label = hg.pose.value
        tw, th = _text_size(label, 0.33, 1)
        cx = int(round(hg.center[0] * width))
        cy = int(round(hg.center[1] * height))
        lx1 = max(6, min(width - tw - 18, cx - (tw + 12) // 2))
        ly2 = max(th + 10, cy - 16)
        ly1 = ly2 - (th + 8)
        _draw_rounded_rect(canvas, lx1, ly1, lx1 + tw + 12, ly2, 5, (8, 12, 22, 178), (ar, ag, ab, 115), 1)
        _draw_text(canvas, label, (lx1 + 6, ly2 - 4), 0.33, (225, 245, 255, 230), 1)

    if snap.gestures.pinch_pair is not None:
        p1, p2 = snap.gestures.pinch_pair
        x1, y1 = int(round(p1[0] * width)), int(round(p1[1] * height))
        x2, y2 = int(round(p2[0] * width)), int(round(p2[1] * height))
        _draw_dashed_line(canvas, (x1, y1), (x2, y2), (ar, ag, ab, 165), dash_px=10, gap_px=6, thickness=1)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(canvas, (mx, my), 4, (255, 255, 255, 210), -1, cv2.LINE_AA)


def _draw_top_bar(
    canvas: np.ndarray,
    width: int,
    snap: HudSnapshot,
    accent_rgb: tuple[int, int, int],
) -> None:
    ar, ag, ab = accent_rgb
    accent_rgba = (ar, ag, ab, 240)
    border_dim = (ar, ag, ab, 115)
    pad = 16 if width >= 760 else 10
    top_y = 14
    card_h = 56
    glass_bg = (8, 13, 24, 186)

    # --- Top-Left: Brand + active effect/mask/ratio + intensity mini bar ---
    eff_label = EFFECT_LABELS.get(snap.effect, str(snap.effect.name))
    meta = f"{eff_label}  |  {snap.mask_mode.value}  |  {snap.aspect_label}"
    meta_w, _ = _text_size(meta, 0.36, 1)
    min_left_w = 296 if width >= 760 else 236
    left_w = max(min_left_w, min(width // 2 - pad, meta_w + 46))
    lx1, lx2 = pad, pad + left_w
    _draw_rounded_rect(canvas, lx1, top_y, lx2, top_y + card_h, 11, glass_bg, border_dim, 1, sheen=True)
    # Left accent bar
    _draw_rounded_rect(canvas, lx1 + 6, top_y + 10, lx1 + 10, top_y + card_h - 10, 2, accent_rgba)

    _draw_text(canvas, "PRISM", (lx1 + 19, top_y + 24), 0.62, (244, 249, 255, 248), 2)
    badge_txt = "THANOS" if snap.thanos_state != "DISABLED" else "LAB"
    btw, _ = _text_size(badge_txt, 0.30, 1)
    bx1 = lx1 + 92
    _draw_rounded_rect(canvas, bx1, top_y + 9, bx1 + btw + 12, top_y + 26, 5, (ar // 5, ag // 5, ab // 5, 220), (ar, ag, ab, 150), 1)
    _draw_text(canvas, badge_txt, (bx1 + 6, top_y + 21), 0.30, accent_rgba, 1)

    # Mini intensity bar right-aligned on brand row if wide enough.
    pct_txt = f"{int(round(snap.intensity * 100))}%"
    if left_w >= 260:
        bar_w = 54
        pct_w, _ = _text_size(pct_txt, 0.32, 1)
        px_right = lx2 - 12
        _draw_text(canvas, pct_txt, (px_right - pct_w, top_y + 21), 0.32, (195, 218, 236, 225), 1)
        bar_x2 = px_right - pct_w - 7
        bar_x1 = bar_x2 - bar_w
        if bar_x1 > bx1 + btw + 20:
            by = top_y + 15
            _draw_rounded_rect(canvas, bar_x1, by, bar_x2, by + 5, 2, (36, 50, 72, 200))
            fill_w = max(4, int(round(bar_w * max(0.0, min(1.0, snap.intensity)))))
            _draw_rounded_rect(canvas, bar_x1, by, bar_x1 + fill_w, by + 5, 2, accent_rgba)

    clipped_meta = _ellipsize(meta, left_w - 30, 0.36, 1)
    _draw_text(canvas, clipped_meta, (lx1 + 19, top_y + 44), 0.36, (196, 218, 235, 228), 1)

    # --- Top-Right: Telemetry Pill ---
    fps_txt = f"{snap.fps:4.1f}"
    hand_txt = f"{snap.hand_ms:4.1f}ms"
    yolo_state = f"YOLO {len(snap.detections.objects)}" if snap.yolo_enabled else "YOLO OFF"
    if snap.yolo_enabled and snap.class_filter:
        yolo_state = f"{yolo_state}:{snap.class_filter.upper()}"
    right_w = 248 if width >= 760 else 210
    rx2 = width - pad
    rx1 = max(lx2 + 10, rx2 - right_w)
    _draw_rounded_rect(canvas, rx1, top_y, rx2, top_y + card_h, 11, glass_bg, (110, 140, 175, 115), 1, sheen=True)

    # FPS status dot (green/amber/red)
    if snap.fps >= 24.0:
        fps_col = (72, 248, 168, 245)
    elif snap.fps >= 12.0:
        fps_col = (255, 198, 72, 245)
    else:
        fps_col = (255, 108, 126, 245)
    cv2.circle(canvas, (rx1 + 15, top_y + 19), 4, fps_col, -1, cv2.LINE_AA)
    _draw_text(canvas, f"FPS {fps_txt}", (rx1 + 25, top_y + 23), 0.40, (236, 246, 255, 240), 1)

    hand_w, _ = _text_size(f"HAND {hand_txt}", 0.35, 1)
    _draw_text(canvas, f"HAND {hand_txt}", (rx2 - hand_w - 12, top_y + 23), 0.35, (186, 222, 248, 225), 1)

    cv2.line(canvas, (rx1 + 12, top_y + 32), (rx2 - 12, top_y + 32), (110, 140, 175, 58), 1)
    row2_left = f"H:{len(snap.tracking.hands)}  |  {yolo_state}"
    row2_clipped = _ellipsize(row2_left, (rx2 - rx1) - 82, 0.33, 1)
    _draw_text(canvas, row2_clipped, (rx1 + 12, top_y + 46), 0.33, (176, 200, 220, 218), 1)

    backend_short = _ellipsize(snap.camera_backend.upper(), 62, 0.28, 1)
    bw, _ = _text_size(backend_short, 0.28, 1)
    _draw_text(canvas, backend_short, (rx2 - bw - 12, top_y + 46), 0.28, (132, 162, 190, 185), 1)

    # --- Top-Center: Interaction State Pill (never collides with L/R cards) ---
    if snap.thanos_state != "DISABLED":
        state_label = f"THANOS {snap.thanos_state}"
        hint = snap.thanos_status
        if snap.thanos_debug:
            hint = f"{hint}  |  {snap.thanos_debug}"
        dot_rgb = _THANOS_GOLD
    elif snap.paused:
        state_label = "PAUSED"
        hint = "Tracking paused (preview active)"
        dot_rgb = (255, 132, 120)
    else:
        state_label = snap.interaction.state.value
        hint = snap.interaction.status_hint
        dot_rgb = _STATE_DOT_RGB.get(snap.interaction.state, accent_rgb)
    if snap.hand_backend_status != "OK":
        hint = f"Hands unavailable ({snap.hand_backend_status[:28]})"

    full_status = f"{state_label}  |  {hint}" if hint else state_label
    avail_mid = (rx1 - lx2) - 20
    if avail_mid >= 220:
        tw, _ = _text_size(full_status, 0.36, 1)
        pill_w = min(avail_mid, max(200, tw + 42))
        px1 = lx2 + (rx1 - lx2 - pill_w) // 2
        px2 = px1 + pill_w
        py1 = top_y + 10
        py2 = top_y + 46
    else:
        # Stack cleanly below top bar on narrow windows.
        pill_w = min(width - 2 * pad, max(220, _text_size(full_status, 0.36, 1)[0] + 42))
        px1 = (width - pill_w) // 2
        px2 = px1 + pill_w
        py1 = top_y + card_h + 8
        py2 = py1 + 34

    _draw_rounded_rect(canvas, px1, py1, px2, py2, 17, glass_bg, border_dim, 1, sheen=True)
    cy = (py1 + py2) // 2
    cv2.circle(canvas, (px1 + 15, cy), 4, (*dot_rgb, 245), -1, cv2.LINE_AA)
    clipped_status = _ellipsize(full_status, (px2 - px1) - 34, 0.36, 1)
    _draw_text(canvas, clipped_status, (px1 + 26, cy + 4), 0.36, (238, 246, 255, 240), 1)

    if snap.interaction.dwell_progress > 0.01:
        prog = min(1.0, snap.interaction.dwell_progress)
        bar_x1 = px1 + 12
        bar_x2 = px2 - 12
        fill_x2 = bar_x1 + int(round((bar_x2 - bar_x1) * prog))
        _draw_rounded_rect(canvas, bar_x1, py2 - 4, bar_x2, py2 - 1, 2, (40, 56, 78, 175))
        _draw_rounded_rect(canvas, bar_x1, py2 - 4, max(bar_x1 + 4, fill_x2), py2 - 1, 2, accent_rgba)


def _draw_effect_picker(canvas: np.ndarray, width: int, height: int, snap: HudSnapshot) -> None:
    if snap.interaction.state != InteractionState.EFFECT_PICKER:
        return
    hovered = None
    if snap.interaction.pointer is not None:
        hovered = hit_test_effect_picker(snap.interaction.pointer[0], snap.interaction.pointer[1], width, height)

    rects = effect_picker_rects(width, height)
    if rects:
        bx1 = rects[0][1][0] - 10
        by1 = rects[0][1][1] - 28
        bx2 = rects[-1][1][2] + 10
        by2 = rects[-1][1][3] + 10
        _draw_rounded_rect(canvas, bx1, by1, bx2, by2, 14, (6, 10, 20, 172), (110, 145, 180, 95), 1, sheen=True)
        _draw_text(canvas, "SELECT EFFECT  (PINCH OR CLICK)", (bx1 + 14, by1 + 18), 0.32, (195, 220, 240, 220), 1)

    for idx, (eff, (x1, y1, x2, y2)) in enumerate(rects, start=1):
        er, eg, eb = EFFECT_COLORS_RGB.get(eff, (0, 245, 255))
        is_sel = eff == snap.effect
        is_hov = eff == hovered
        fill = (min(255, er // 4 + 14), min(255, eg // 4 + 14), min(255, eb // 4 + 20), 225) if (is_sel or is_hov) else (12, 17, 29, 200)
        border = (255, 255, 255, 248) if is_hov else ((er, eg, eb, 245) if is_sel else (er, eg, eb, 100))
        _draw_rounded_rect(canvas, x1, y1, x2, y2, 10, fill, border, 2 if (is_sel or is_hov) else 1, sheen=is_sel or is_hov)
        # Top effect color indicator bar
        _draw_rounded_rect(canvas, x1 + 10, y1 + 5, x2 - 10, y1 + 8, 2, (er, eg, eb, 245 if is_sel or is_hov else 175))
        # Key number badge
        _draw_rounded_rect(canvas, x1 + 7, y1 + 14, x1 + 23, y1 + 30, 4, (24, 34, 52, 220), (er, eg, eb, 150), 1)
        _draw_text(canvas, str(idx), (x1 + 12, y1 + 26), 0.32, (er, eg, eb, 250), 1)
        if is_sel:
            cv2.circle(canvas, (x2 - 12, y1 + 21), 4, (er, eg, eb, 255), -1, cv2.LINE_AA)

        parts = EFFECT_LABELS[eff].split()
        card_w = x2 - x1
        if len(parts) == 1 or card_w < 86:
            lbl = _ellipsize(parts[0], card_w - 14, 0.35, 1)
            tw, _ = _text_size(lbl, 0.35, 1)
            _draw_text(canvas, lbl, (x1 + (card_w - tw) // 2, y1 + 48), 0.35, (244, 249, 255, 248), 1)
        else:
            l1 = _ellipsize(parts[0], card_w - 14, 0.34, 1)
            l2 = _ellipsize(" ".join(parts[1:]), card_w - 14, 0.29, 1)
            tw1, _ = _text_size(l1, 0.34, 1)
            tw2, _ = _text_size(l2, 0.29, 1)
            _draw_text(canvas, l1, (x1 + (card_w - tw1) // 2, y1 + 43), 0.34, (244, 249, 255, 248), 1)
            _draw_text(canvas, l2, (x1 + (card_w - tw2) // 2, y1 + 56), 0.29, (195, 218, 236, 220), 1)

    if snap.interaction.pointer is not None:
        cx = int(round(snap.interaction.pointer[0] * width))
        cy = int(round(snap.interaction.pointer[1] * height))
        cv2.circle(canvas, (cx, cy), 14, (255, 255, 255, 235), 2, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 3, (255, 255, 255, 255), -1, cv2.LINE_AA)
        for dx, dy in ((18, 0), (-18, 0), (0, 18), (0, -18)):
            sx = cx + (10 if dx > 0 else (-10 if dx < 0 else 0))
            sy = cy + (10 if dy > 0 else (-10 if dy < 0 else 0))
            cv2.line(canvas, (sx, sy), (cx + dx, cy + dy), (255, 255, 255, 210), 1, cv2.LINE_AA)


def _draw_guide_overlay(
    canvas: np.ndarray,
    width: int,
    height: int,
    accent_rgb: tuple[int, int, int],
) -> None:
    ar, ag, ab = accent_rgb
    accent_rgba = (ar, ag, ab, 240)
    gw = min(width - 48, 564)
    gh = min(height - 116, 386)
    gx1 = (width - gw) // 2
    gy1 = (height - gh) // 2
    gx2 = gx1 + gw
    gy2 = gy1 + gh

    _draw_rounded_rect(canvas, gx1, gy1, gx2, gy2, 16, (6, 10, 20, 240), (ar, ag, ab, 185), 1, sheen=True)
    _draw_text(canvas, "PRISM  //  GESTURE & CONTROLS GUIDE", (gx1 + 22, gy1 + 30), 0.48, accent_rgba, 1)
    cv2.line(canvas, (gx1 + 22, gy1 + 42), (gx2 - 22, gy1 + 42), (ar, ag, ab, 95), 1, cv2.LINE_AA)

    sections = (
        ("HAND GESTURES", (
            ("2-HAND PINCH", "Create, move, resize & rotate frame"),
            ("RELEASE", "Lock frame in place"),
            ("OPEN PALM", "Open effect picker (dwell & pinch)"),
            ("CLOSED FIST", "Dismiss active frame"),
        )),
        ("KEYBOARD & MOUSE", (
            ("SPACE / C", "Toggle / dismiss frame"),
            ("1-8 / [ ]", "Select or cycle visual effect"),
            ("M / V", "Cycle mask mode / aspect ratio"),
            ("WASD / Q E", "Move / rotate  (+/- size, ,/. intensity)"),
            ("ENTER / F12", "Save explicit PNG snapshot to captures/"),
            ("Y / O / L", "Toggle YOLO / class filter / landmarks"),
            ("T / H / R", "Thanos mode / hide HUD / reset all"),
            ("DRAG / SCROLL", "Move (L)  Rotate (R)  Resize (Wheel)"),
        )),
    )

    ly = gy1 + 64
    key_col_w = 132
    for title, rows in sections:
        _draw_text(canvas, title, (gx1 + 22, ly), 0.34, (150, 185, 215, 215), 1)
        ly += 10
        for key_txt, desc_txt in rows:
            if ly + 16 > gy2 - 24:
                break
            ktw, _ = _text_size(key_txt, 0.30, 1)
            kw = min(key_col_w, ktw + 14)
            _draw_rounded_rect(canvas, gx1 + 22, ly - 1, gx1 + 22 + kw, ly + 15, 4, (22, 32, 50, 225), (ar, ag, ab, 120), 1)
            _draw_text(canvas, key_txt, (gx1 + 29, ly + 11), 0.30, accent_rgba, 1)
            desc = _ellipsize(desc_txt, gw - key_col_w - 58, 0.34, 1)
            _draw_text(canvas, desc, (gx1 + 22 + key_col_w + 14, ly + 11), 0.34, (226, 238, 248, 235), 1)
            ly += 20
        ly += 10

    hint_txt = "Press G or / to close"
    htw, _ = _text_size(hint_txt, 0.31, 1)
    _draw_text(canvas, hint_txt, (gx2 - htw - 22, gy2 - 14), 0.31, (148, 178, 206, 205), 1)


def _draw_bottom_dock(
    canvas: np.ndarray,
    width: int,
    height: int,
    snap: HudSnapshot,
    accent_rgb: tuple[int, int, int],
) -> None:
    ar, ag, ab = accent_rgb
    items: list[tuple[str, str]] = [
        ("SPACE", "Frame"),
        ("1-8", "FX"),
        ("M", "Mask"),
        ("V", "Ratio"),
        ("WASD", "Move"),
        ("Q/E", "Rot"),
        ("ENTER", "Snap"),
        ("Y", "YOLO"),
        ("T", "Thanos"),
        ("G", "Guide"),
        ("H", "HUD"),
        ("R", "Reset"),
        ("ESC", "Quit"),
    ]
    if snap.thanos_state != "DISABLED":
        items = [
            ("T", "Exit Thanos"),
            ("SPACE", "Test Snap"),
            ("K", "Clean Plate"),
            ("ESC", "Restore"),
        ]

    # Measure items and keep only as many as fit comfortably inside the window.
    measured: list[tuple[str, str, int, int]] = []
    max_dock_w = max(240, width - 36)
    gap = 12
    used = 24
    for key, label in items:
        kw = _text_size(key, 0.28, 1)[0] + 10
        lw = _text_size(label, 0.31, 1)[0]
        chip_w = kw + 5 + lw
        extra = chip_w if not measured else (gap + chip_w)
        if used + extra > max_dock_w and measured:
            break
        measured.append((key, label, kw, chip_w))
        used += extra

    dock_w = used
    dx1 = (width - dock_w) // 2
    dx2 = dx1 + dock_w
    dy2 = height - 14
    dy1 = dy2 - 30
    _draw_rounded_rect(canvas, dx1, dy1, dx2, dy2, 12, (6, 10, 20, 178), (105, 138, 172, 100), 1, sheen=True)

    cx = dx1 + 12
    for key, label, kw, chip_w in measured:
        _draw_rounded_rect(canvas, cx, dy1 + 7, cx + kw, dy2 - 7, 4, (28, 40, 62, 225), (ar, ag, ab, 105), 1)
        _draw_text(canvas, key, (cx + 5, dy2 - 11), 0.28, (232, 244, 255, 240), 1)
        _draw_text(canvas, label, (cx + kw + 5, dy2 - 11), 0.31, (186, 208, 228, 220), 1)
        cx += chip_w + gap


def _draw_toast(
    canvas: np.ndarray,
    width: int,
    height: int,
    snap: HudSnapshot,
    accent_rgb: tuple[int, int, int],
) -> None:
    if not snap.toast_text:
        return
    ar, ag, ab = accent_rgb
    txt = _ellipsize(snap.toast_text, width - 80, 0.38, 1)
    tw, _ = _text_size(txt, 0.38, 1)
    pill_w = max(160, tw + 42)
    tx1 = (width - pill_w) // 2
    tx2 = tx1 + pill_w
    # Float above the effect picker bar when it's open so they never overlap.
    ty2 = (height - 166) if snap.interaction.state == InteractionState.EFFECT_PICKER else (height - 56)
    ty1 = ty2 - 32
    _draw_rounded_rect(canvas, tx1, ty1, tx2, ty2, 16, (8, 14, 26, 218), (ar, ag, ab, 215), 1, sheen=True)
    cv2.circle(canvas, (tx1 + 15, (ty1 + ty2) // 2), 4, (ar, ag, ab, 255), -1, cv2.LINE_AA)
    _draw_text(canvas, txt, (tx1 + 26, ty2 - 11), 0.38, (244, 249, 255, 250), 1)


def render_hud_rgba(width: int, height: int, snap: HudSnapshot) -> np.ndarray:
    """Draw PRISM's glassmorphic overlay into an RGBA uint8 buffer."""
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    accent_rgb = _THANOS_GOLD if snap.thanos_state != "DISABLED" else EFFECT_COLORS_RGB.get(snap.effect, (0, 245, 255))

    # 1. Optional YOLO detections & 21-point hand landmarks.
    _draw_yolo_overlays(canvas, width, height, snap)
    _draw_landmarks(canvas, width, height, snap, accent_rgb)

    if not snap.show_hud:
        # Subtle live corner dot when HUD is hidden.
        cv2.circle(canvas, (width - 18, 18), 5, (*accent_rgb, 215), -1, cv2.LINE_AA)
        return canvas

    # 2. Delicate viewfinder corner ticks framing the live viewport.
    _draw_corner_brackets(canvas, 10, 10, width - 10, height - 10, 18, (*accent_rgb, 58), 1)

    # 3. Top bar pills (brand/FX, live state/dwell, telemetry).
    _draw_top_bar(canvas, width, snap, accent_rgb)

    # 4. Gesture effect picker bar (when active).
    _draw_effect_picker(canvas, width, height, snap)

    # 5. Guide modal overlay (when toggled with G or /).
    if snap.show_guide:
        _draw_guide_overlay(canvas, width, height, accent_rgb)

    # 6. Toast notification (auto-positioned above picker when open).
    _draw_toast(canvas, width, height, snap, accent_rgb)

    # 7. Bottom keycap shortcut dock.
    _draw_bottom_dock(canvas, width, height, snap, accent_rgb)
    return canvas
