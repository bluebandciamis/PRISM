"""Minimalist cyberpunk-inspired translucent HUD overlay rendered to an RGBA layer."""

from __future__ import annotations

import math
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


def _draw_rounded_pill(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    fill_rgba: tuple[int, int, int, int],
    border_rgba: tuple[int, int, int, int] | None = None,
    thickness: int = 1,
) -> None:
    cv2.rectangle(canvas, (x1, y1), (x2, y2), fill_rgba, thickness=-1, lineType=cv2.LINE_AA)
    if border_rgba is not None:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border_rgba, thickness=thickness, lineType=cv2.LINE_AA)


def _draw_text(
    canvas: np.ndarray,
    text: str,
    pos: tuple[int, int],
    scale: float,
    color_rgba: tuple[int, int, int, int],
    thickness: int = 1,
) -> None:
    cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color_rgba, thickness, cv2.LINE_AA)


def effect_picker_rects(width: int, height: int) -> list[tuple[EffectType, tuple[int, int, int, int]]]:
    """Compute horizontal effect picker slot rectangles centered near bottom of screen."""
    effects = list(EffectType)
    count = len(effects)
    gap = 8
    total_w = min(width - 48, 1080)
    card_w = max(84, (total_w - gap * (count - 1)) // count)
    card_h = 54
    actual_w = card_w * count + gap * (count - 1)
    start_x = (width - actual_w) // 2
    y1 = height - 118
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


def render_hud_rgba(width: int, height: int, snap: HudSnapshot) -> np.ndarray:
    """Draw PRISM's minimal translucent overlay into an RGBA uint8 buffer."""
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    accent_r, accent_g, accent_b = EFFECT_COLORS_RGB.get(snap.effect, (0, 245, 255))
    accent_rgba = (accent_r, accent_g, accent_b, 235)
    accent_dim = (accent_r, accent_g, accent_b, 115)

    # 1. Optional YOLO object bounding boxes + labels (always shown when YOLO enabled).
    if snap.yolo_enabled and snap.detections.objects:
        target = snap.class_filter.lower() if snap.class_filter else None
        for obj in snap.detections.objects:
            is_match = target is None or obj.label.lower() == target
            bx1 = int(round(obj.x1 * width))
            by1 = int(round(obj.y1 * height))
            bx2 = int(round(obj.x2 * width))
            by2 = int(round(obj.y2 * height))
            col = (0, 245, 255, 210) if is_match else (130, 145, 165, 95)
            cv2.rectangle(canvas, (bx1, by1), (bx2, by2), col, 1, cv2.LINE_AA)
            label = f"{obj.label.upper()} {obj.confidence:.2f}"
            _draw_rounded_pill(canvas, bx1, max(0, by1 - 20), bx1 + len(label) * 7 + 10, max(18, by1), (8, 12, 20, 175), col)
            _draw_text(canvas, label, (bx1 + 5, max(13, by1 - 6)), 0.38, col, 1)

    # 2. Optional 21-point hand landmark debug overlay + pinch reticles.
    if snap.show_landmarks and snap.tracking.hands:
        for hand in snap.tracking.hands:
            pts = [(int(round(lm.x * width)), int(round(lm.y * height))) for lm in hand.landmarks]
            for a, b in HAND_CONNECTIONS:
                if a < len(pts) and b < len(pts):
                    cv2.line(canvas, pts[a], pts[b], (accent_r, accent_g, accent_b, 130), 1, cv2.LINE_AA)
            for idx, (px, py) in enumerate(pts):
                if idx in (4, 8):
                    cv2.circle(canvas, (px, py), 5, (255, 255, 255, 235), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 8, accent_rgba, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (px, py), 2, (200, 240, 255, 190), -1, cv2.LINE_AA)

        for hg in snap.gestures.hands:
            px = int(round(hg.pinch_point[0] * width))
            py = int(round(hg.pinch_point[1] * height))
            if hg.is_pinching:
                cv2.circle(canvas, (px, py), 15, accent_rgba, 2, cv2.LINE_AA)
                cv2.circle(canvas, (px, py), 4, (255, 255, 255, 255), -1, cv2.LINE_AA)
            # Small pose tag near wrist/center.
            cx = int(round(hg.center[0] * width))
            cy = int(round(hg.center[1] * height))
            _draw_text(canvas, hg.pose.value, (cx - 24, max(16, cy - 16)), 0.36, (220, 245, 255, 185), 1)

        if snap.gestures.pinch_pair is not None:
            p1, p2 = snap.gestures.pinch_pair
            x1, y1 = int(round(p1[0] * width)), int(round(p1[1] * height))
            x2, y2 = int(round(p2[0] * width)), int(round(p2[1] * height))
            cv2.line(canvas, (x1, y1), (x2, y2), accent_dim, 1, cv2.LINE_AA)

    if not snap.show_hud:
        # Minimal discreet corner dot when HUD is hidden.
        cv2.circle(canvas, (width - 18, 18), 4, accent_rgba, -1, cv2.LINE_AA)
        return canvas

    # 3. Top-left sleek brand + active mode pill.
    _draw_rounded_pill(canvas, 18, 16, 268, 66, (8, 12, 22, 168), accent_dim, 1)
    _draw_text(canvas, "PRISM", (32, 41), 0.68, (240, 248, 255, 245), 2)
    _draw_text(canvas, "// DESKTOP LAB", (102, 40), 0.38, accent_rgba, 1)
    eff_label = EFFECT_LABELS.get(snap.effect, str(snap.effect.name))
    meta = f"{eff_label}  |  {snap.mask_mode.value}  |  {int(round(snap.intensity * 100))}%"
    _draw_text(canvas, meta, (32, 58), 0.36, (195, 215, 232, 220), 1)

    # 4. Top-right compact telemetry pill.
    rx2 = width - 18
    rx1 = rx2 - 246
    _draw_rounded_pill(canvas, rx1, 16, rx2, 66, (8, 12, 22, 168), (95, 130, 165, 110), 1)
    _draw_text(canvas, f"FPS {snap.fps:4.1f}", (rx1 + 12, 36), 0.44, (120, 255, 195, 235), 1)
    _draw_text(canvas, f"HAND {snap.hand_ms:4.1f}ms", (rx1 + 114, 36), 0.39, (190, 225, 255, 220), 1)
    hands_n = len(snap.tracking.hands)
    yolo_tag = f"YOLO {len(snap.detections.objects)}" if snap.yolo_enabled else "YOLO OFF"
    if snap.yolo_enabled and snap.class_filter:
        yolo_tag += f":{snap.class_filter.upper()}"
    state_tag = f"H:{hands_n}  |  {yolo_tag}"
    _draw_text(canvas, state_tag, (rx1 + 12, 56), 0.36, (175, 198, 218, 215), 1)

    # 5. Top-center interaction status pill + dwell progress bar.
    hint = "PAUSED" if snap.paused else snap.interaction.status_hint
    if snap.thanos_state != "DISABLED":
        hint = f"THANOS {snap.thanos_state}  |  {snap.thanos_status}"
        if snap.thanos_debug:
            hint = f"{hint}  |  {snap.thanos_debug}"
    if snap.hand_backend_status != "OK":
        hint = f"HANDS UNAVAILABLE ({snap.hand_backend_status[:34]})"
    pill_w = max(250, min(560, len(hint) * 8 + 38))
    px1 = (width - pill_w) // 2
    px2 = px1 + pill_w
    _draw_rounded_pill(canvas, px1, 16, px2, 46, (8, 12, 22, 160), accent_dim, 1)
    _draw_text(canvas, f"{snap.interaction.state.value}  |  {hint}", (px1 + 14, 35), 0.38, (235, 246, 255, 235), 1)
    if snap.interaction.dwell_progress > 0.01:
        bar_w = int(round((pill_w - 4) * min(1.0, snap.interaction.dwell_progress)))
        cv2.rectangle(canvas, (px1 + 2, 43), (px1 + 2 + bar_w, 46), accent_rgba, -1)

    # 6. Gesture-triggered or active effect picker bar.
    if snap.interaction.state == InteractionState.EFFECT_PICKER:
        hovered = None
        if snap.interaction.pointer is not None:
            hovered = hit_test_effect_picker(snap.interaction.pointer[0], snap.interaction.pointer[1], width, height)
        for idx, (eff, (x1, y1, x2, y2)) in enumerate(effect_picker_rects(width, height), start=1):
            er, eg, eb = EFFECT_COLORS_RGB.get(eff, (0, 245, 255))
            is_sel = eff == snap.effect
            is_hov = eff == hovered
            fill = (er // 4, eg // 4, eb // 4, 215) if (is_sel or is_hov) else (10, 14, 24, 185)
            border = (255, 255, 255, 245) if is_hov else ((er, eg, eb, 235) if is_sel else (er, eg, eb, 110))
            _draw_rounded_pill(canvas, x1, y1, x2, y2, fill, border, 2 if (is_sel or is_hov) else 1)
            _draw_text(canvas, f"{idx}", (x1 + 8, y1 + 16), 0.36, (er, eg, eb, 240), 1)
            short = EFFECT_LABELS[eff].split()[0]
            _draw_text(canvas, short, (x1 + 8, y1 + 38), 0.38, (240, 248, 255, 240), 1)

        if snap.interaction.pointer is not None:
            cx = int(round(snap.interaction.pointer[0] * width))
            cy = int(round(snap.interaction.pointer[1] * height))
            cv2.circle(canvas, (cx, cy), 12, (255, 255, 255, 235), 2, cv2.LINE_AA)

    # 7. Toast notification (e.g., YOLO status or mode switch).
    if snap.toast_text:
        tw = max(180, len(snap.toast_text) * 7 + 28)
        tx1 = (width - tw) // 2
        ty1 = height - 88
        _draw_rounded_pill(canvas, tx1, ty1, tx1 + tw, ty1 + 28, (10, 16, 28, 195), accent_rgba, 1)
        _draw_text(canvas, snap.toast_text, (tx1 + 14, ty1 + 18), 0.39, (240, 248, 255, 245), 1)

    # 8. Bottom compact keyboard legend.
    legend = (
        "SPACE:Frame  1-8:FX  [ ]:Cycle  M:Mask  Q/E:Rot  WASD:Move  +/-:Size  "
        ",/.:Int  L:Hands  Y:YOLO  O:Class  F:Flip  H:HUD  R:Reset  ESC:Quit"
    )
    lx1 = 18
    lx2 = width - 18
    _draw_rounded_pill(canvas, lx1, height - 42, lx2, height - 14, (6, 10, 18, 155), (85, 115, 145, 90), 1)
    _draw_text(canvas, legend, (lx1 + 14, height - 24), 0.36, (190, 210, 228, 215), 1)

    # Slight animated corner scanline tick marks to give futuristic polish.
    _draw_text(canvas, snap.camera_backend, (18, 84), 0.31, (140, 170, 195, 145), 1)
    return canvas
