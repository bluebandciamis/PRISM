"""Configuration, enums, and tunable thresholds for the PRISM desktop prototype."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum


class EffectType(IntEnum):
    """Real-time visual effects supported by both GPU and CPU renderers."""

    NEGATIVE = 0
    NIGHT_VISION = 1
    FROSTED_GLASS = 2
    CYBER_GLITCH = 3
    RGB_SPLIT = 4
    PIXELATE = 5
    WIREFRAME = 6
    LIQUID = 7


EFFECT_LABELS: dict[EffectType, str] = {
    EffectType.NEGATIVE: "NEGATIVE",
    EffectType.NIGHT_VISION: "NIGHT VISION",
    EffectType.FROSTED_GLASS: "FROSTED GLASS",
    EffectType.CYBER_GLITCH: "CYBER GLITCH",
    EffectType.RGB_SPLIT: "RGB SPLIT",
    EffectType.PIXELATE: "PIXELATE",
    EffectType.WIREFRAME: "WIREFRAME",
    EffectType.LIQUID: "LIQUID",
}

EFFECT_COLORS_RGB: dict[EffectType, tuple[int, int, int]] = {
    EffectType.NEGATIVE: (235, 240, 255),
    EffectType.NIGHT_VISION: (56, 255, 136),
    EffectType.FROSTED_GLASS: (140, 225, 255),
    EffectType.CYBER_GLITCH: (255, 62, 165),
    EffectType.RGB_SPLIT: (120, 255, 240),
    EffectType.PIXELATE: (255, 210, 76),
    EffectType.WIREFRAME: (0, 245, 255),
    EffectType.LIQUID: (168, 120, 255),
}


class MaskMode(Enum):
    """Controls where the active visual effect is applied."""

    INSIDE = "INSIDE"
    OUTSIDE = "OUTSIDE"
    OBJECT_INSIDE = "OBJ+FRAME"
    OBJECT_ONLY = "OBJ ONLY"
    OBJECT_EXCLUDE = "BG ONLY"


MASK_MODE_ORDER: tuple[MaskMode, ...] = (
    MaskMode.INSIDE,
    MaskMode.OUTSIDE,
    MaskMode.OBJECT_INSIDE,
    MaskMode.OBJECT_ONLY,
    MaskMode.OBJECT_EXCLUDE,
)

FRAME_ASPECT_PRESETS: tuple[tuple[str, float], ...] = (
    ("16:9", 16.0 / 9.0),
    ("4:3", 4.0 / 3.0),
    ("1:1", 1.0),
    ("9:16", 9.0 / 16.0),
    ("21:9", 21.0 / 9.0),
)


class InteractionState(Enum):
    """Explicit gesture-driven interaction states."""

    IDLE = "IDLE"
    CREATING = "CREATING"
    MANIPULATING = "MANIPULATING"
    LOCKED = "LOCKED"
    EFFECT_PICKER = "EFFECT_PICKER"
    TRACKING_LOST = "TRACKING_LOST"


@dataclass(frozen=True)
class CameraConfig:
    """Camera capture settings."""

    index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 30
    mirror: bool = True
    read_timeout_s: float = 2.0
    max_consecutive_failures: int = 30


@dataclass(frozen=True)
class GestureConfig:
    """Thresholds for pinch, palm, and fist detection.

    Distances are normalized relative to palm span (wrist to middle MCP) so
    thresholds stay scale-invariant across hand sizes and camera distances.
    """

    # Hysteresis: pinch turns on tighter than it turns off to prevent flicker.
    pinch_on_ratio: float = 0.42
    pinch_off_ratio: float = 0.58

    # Minimum finger extension ratios (tip-to-wrist / mcp-to-wrist).
    finger_extended_ratio: float = 1.55
    finger_curled_ratio: float = 1.25

    # Temporal confirmation (seconds) to avoid single-frame noise triggers.
    create_dwell_s: float = 0.14
    effect_picker_dwell_s: float = 0.45
    dismiss_dwell_s: float = 0.60
    picker_timeout_s: float = 5.0
    tracking_loss_grace_s: float = 0.45

    # Hand detection confidence.
    min_detection_confidence: float = 0.55
    min_tracking_confidence: float = 0.50

    # Ignore spurious pinches that are practically on top of each other.
    min_pinch_separation: float = 0.06


@dataclass(frozen=True)
class FrameConfig:
    """Geometry limits and smoothing parameters for the virtual frame."""

    default_aspect_ratio: float = 16.0 / 9.0
    min_width: float = 0.12
    max_width: float = 1.15
    min_height: float = 0.08
    max_height: float = 1.15
    # Exponential moving average alpha per update at ~30 Hz (0..1; higher = snappier).
    position_smoothing: float = 0.42
    size_smoothing: float = 0.36
    rotation_smoothing: float = 0.35
    # Clamp center inside [-margin, 1 + margin] so the frame stays reachable.
    center_margin: float = 0.05


@dataclass(frozen=True)
class YoloConfig:
    """Optional YOLO object detection settings."""

    model_name: str = "yolov8n.pt"
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    max_detections: int = 12
    input_size: int = 416
    target_interval_s: float = 0.08  # ~12 Hz async detection to keep preview smooth.


@dataclass(frozen=True)
class ThanosConfig:
    """Tunable thresholds for isolated THANOS MODE."""

    arming_s: float = 0.35
    validation_s: float = 0.80
    stability_ratio: float = 0.025
    min_detection_confidence: float = 0.55
    palm_cross_sign: float = 1.0
    tracking_loss_s: float = 0.45
    overlay_smoothing_alpha: float = 0.35
    contact_enter: float = 0.42
    contact_exit: float = 0.50
    min_contact_ms: float = 90.0
    max_contact_ms: float = 650.0
    release_window_ms: float = 180.0
    release_velocity_threshold: float = 1.8
    snap_confidence_threshold: float = 0.72
    cooldown_s: float = 2.5
    segment_interval_s: float = 0.12
    segment_threshold: float = 0.55
    segment_area_min_ratio: float = 0.015
    segment_area_max_ratio: float = 0.75
    segment_stability_s: float = 0.25
    dissolve_duration_s: float = 1.35
    charge_duration_s: float = 0.35
    dissolve_particles: int = 3000
    restore_duration_s: float = 0.25


@dataclass(frozen=True)
class AppConfig:
    """Top-level PRISM prototype configuration."""

    window_title: str = "PRISM // Desktop Prototype"
    window_width: int = 1280
    window_height: int = 720
    camera: CameraConfig = CameraConfig()
    gesture: GestureConfig = GestureConfig()
    frame: FrameConfig = FrameConfig()
    yolo: YoloConfig = YoloConfig()
    thanos: ThanosConfig = ThanosConfig()
    default_effect: EffectType = EffectType.CYBER_GLITCH
    default_intensity: float = 0.90
    default_mask_mode: MaskMode = MaskMode.INSIDE
    prefer_gpu_renderer: bool = True
    show_hud: bool = True
    show_landmarks: bool = True
