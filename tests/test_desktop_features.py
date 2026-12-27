"""Unit tests for PRISM desktop snapshot export, aspect ratio cycling, and guide HUD."""

from __future__ import annotations

import cv2
import numpy as np

from prism.app import AppOptions, PrismApp, save_snapshot_bgr
from prism.config import EffectType, InteractionState, MaskMode
from prism.gestures import GestureFrameAnalysis, InteractionEventType, InteractionOutput
from prism.hand_tracking import HandTrackingResult
from prism.hud import HudSnapshot, render_hud_rgba
from prism.object_detection import DetectionResult


def test_save_snapshot_bgr_writes_png(tmp_path):
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[:, :] = (12, 120, 240)
    out = save_snapshot_bgr(img, output_dir=tmp_path)
    assert out.exists()
    assert out.suffix == ".png"
    loaded = cv2.imread(str(out))
    assert loaded is not None
    assert loaded.shape == img.shape
    assert np.array_equal(loaded, img)


def test_render_hud_guide_and_aspect_label():
    snap = HudSnapshot(
        fps=30.0,
        cam_fps=30.0,
        hand_ms=10.0,
        yolo_ms=0.0,
        renderer_name="Test",
        camera_backend="DEMO",
        effect=EffectType.CYBER_GLITCH,
        mask_mode=MaskMode.INSIDE,
        intensity=0.9,
        interaction=InteractionOutput(
            InteractionState.IDLE, InteractionEventType.NONE, None, None, 0.0, "Ready"
        ),
        tracking=HandTrackingResult(hands=(), timestamp_s=0.0, inference_ms=0.0),
        gestures=GestureFrameAnalysis((), None, False, False, False, None),
        detections=DetectionResult((), 0.0, 0.0),
        yolo_enabled=False,
        yolo_status="OFF",
        class_filter=None,
        show_hud=True,
        show_landmarks=False,
        paused=False,
        hand_backend_status="OK",
        aspect_label="4:3",
        show_guide=True,
    )
    hud_no_guide = render_hud_rgba(
        1280, 720, HudSnapshot(**{**snap.__dict__, "show_guide": False})
    )
    hud_guide = render_hud_rgba(1280, 720, snap)
    assert hud_guide.shape == (720, 1280, 4)
    # Center panel should be drawn when show_guide is enabled.
    assert hud_guide[360, 640, 3] > hud_no_guide[360, 640, 3]


def test_app_keys_aspect_guide_snapshot_and_reset():
    app = PrismApp(options=AppOptions(demo_mode=True, force_cpu=True))
    app._handle_action_key("space")
    assert app.frame_ctrl.frame.is_visible

    app._handle_action_key("v")
    assert app._aspect_preset_idx == 1

    app._handle_action_key("g")
    assert app.show_guide is True
    app._handle_action_key("/")
    assert app.show_guide is False

    app._handle_action_key("enter")
    assert app._snapshot_requested is True

    app._handle_action_key("r")
    assert app._aspect_preset_idx == 0
    assert app.show_guide is False
    assert not app.frame_ctrl.frame.is_visible
