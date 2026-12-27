"""Main PRISM desktop prototype application loop (ModernGL primary, OpenCV fallback)."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from prism.camera import CameraEngine
from prism.config import (
    EFFECT_LABELS,
    FRAME_ASPECT_PRESETS,
    MASK_MODE_ORDER,
    AppConfig,
    CameraConfig,
    EffectType,
    InteractionState,
    MaskMode,
)
from prism.coordinates import CoordinateMapper
from prism.frame import FrameController
from prism.gestures import (
    GestureFrameAnalysis,
    GestureInterpreter,
    InteractionEventType,
    InteractionOutput,
    InteractionStateMachine,
)
from prism.hand_tracking import HandTrackerAdapter, HandTrackingResult
from prism.hud import HudSnapshot, hit_test_effect_picker, render_hud_rgba
from prism.object_detection import DetectionResult, YoloDetectorAdapter, rasterize_object_mask
from prism.renderer import ModernGLRenderer, OpenCvFallbackRenderer
from prism.thanos.mode_controller import ThanosModeController
from prism.thanos.hand_authentication import HandAuthenticator
from prism.thanos.hand_pose import HandPose3D, HandPoseSmoother, estimate_hand_pose_3d
from prism.thanos.gauntlet_overlay import GauntletOverlay
from prism.thanos.snap_detector import SnapDetector
from prism.thanos.state import ThanosState
from prism.thanos.human_target import HumanTargetWorker
from prism.thanos.infinity_effect import InfinityEffect

logger = logging.getLogger(__name__)


def save_snapshot_bgr(image_bgr: np.ndarray, output_dir: Path | str = "captures") -> Path:
    """Explicitly save a composited BGR frame as a timestamped PNG file."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = target_dir / f"prism_{stamp}.png"
    ok = cv2.imwrite(str(out_path), image_bgr)
    if not ok:
        raise OSError(f"Failed to write snapshot to {out_path}")
    return out_path


@dataclass
class AppOptions:
    """Runtime CLI flags for the desktop prototype."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    force_cpu: bool = False
    demo_mode: bool = False
    enable_yolo: bool = False
    max_frames: int = 0  # 0 = run until user closes


class _AsyncHandWorker:
    """Single-slot background worker so MediaPipe never blocks rendering."""

    def __init__(self, adapter: HandTrackerAdapter) -> None:
        self.adapter = adapter
        self._lock = threading.Lock()
        self._pending: tuple[np.ndarray, float] | None = None
        self._latest = HandTrackingResult(hands=(), timestamp_s=0.0, inference_ms=0.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.adapter.is_available:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="prism-hands", daemon=True)
        self._thread.start()

    def submit(self, preview_bgr: np.ndarray, timestamp_s: float) -> None:
        if not self.adapter.is_available:
            return
        with self._lock:
            # Always keep only the newest frame (drop stale frames).
            self._pending = (preview_bgr, timestamp_s)

    def get_latest(self) -> HandTrackingResult:
        with self._lock:
            return self._latest

    def _loop(self) -> None:
        while not self._stop.is_set():
            item = None
            with self._lock:
                if self._pending is not None:
                    item = self._pending
                    self._pending = None
            if item is None:
                time.sleep(0.004)
                continue
            frame_bgr, ts = item
            result = self.adapter.detect(frame_bgr, ts)
            with self._lock:
                self._latest = result

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self.adapter.close()


class PrismApp:
    """Coordinates camera, hand tracking, gestures, frame state, YOLO, rendering, and input."""

    def __init__(self, options: AppOptions | None = None, config: AppConfig | None = None) -> None:
        self.options = options or AppOptions()
        base_cfg = config or AppConfig()
        cam_cfg = CameraConfig(
            index=self.options.camera_index,
            width=self.options.width,
            height=self.options.height,
            target_fps=base_cfg.camera.target_fps,
            mirror=base_cfg.camera.mirror,
        )
        self.config = AppConfig(
            window_title=base_cfg.window_title,
            window_width=self.options.width,
            window_height=self.options.height,
            camera=cam_cfg,
            gesture=base_cfg.gesture,
            frame=base_cfg.frame,
            yolo=base_cfg.yolo,
            thanos=base_cfg.thanos,
            default_effect=base_cfg.default_effect,
            default_intensity=base_cfg.default_intensity,
            default_mask_mode=base_cfg.default_mask_mode,
            prefer_gpu_renderer=not self.options.force_cpu,
            show_hud=base_cfg.show_hud,
            show_landmarks=base_cfg.show_landmarks,
        )

        self.camera = CameraEngine(self.config.camera, demo_mode=self.options.demo_mode)
        self.hand_adapter = HandTrackerAdapter(self.config.gesture)
        self.hand_worker = _AsyncHandWorker(self.hand_adapter)
        self.interpreter = GestureInterpreter(self.config.gesture)
        self.state_machine = InteractionStateMachine(self.config.gesture)
        self.frame_ctrl = FrameController(self.config.frame)
        self.yolo = YoloDetectorAdapter(self.config.yolo)
        self.thanos = ThanosModeController(self.config.thanos)
        self.thanos_auth = HandAuthenticator(self.config.thanos)
        self.thanos_pose_smoother = HandPoseSmoother(self.config.thanos.overlay_smoothing_alpha)
        self.thanos_overlay = GauntletOverlay()
        self._thanos_pose: HandPose3D | None = None
        self._thanos_opacity: float = 0.0
        self._thanos_charge: float = 0.0
        self._use_3d_gauntlet: bool = False
        self.thanos_snap = SnapDetector(self.config.thanos)
        self.thanos_human = HumanTargetWorker(self.config.thanos)
        self.thanos_effect = InfinityEffect(self.config.thanos)
        self._clean_plate_frames: list[np.ndarray] = []
        self._capturing_clean_plate = False

        self.effect: EffectType = self.config.default_effect
        self.mask_mode: MaskMode = self.config.default_mask_mode
        self.intensity: float = self.config.default_intensity
        self.show_hud: bool = self.config.show_hud
        self.show_landmarks: bool = self.config.show_landmarks
        self.show_guide: bool = False
        self.paused: bool = False
        self.class_filter: str | None = None
        self._aspect_preset_idx: int = 0
        self._snapshot_requested: bool = False

        self._toast_text = ""
        self._toast_until = 0.0
        self._fps_ema = 0.0
        self._last_hand_ts = -1.0
        self._last_cam_idx = -1
        self._start_time = time.perf_counter()
        self._last_tick = self._start_time
        self._running = False
        self._window_w = self.config.window_width
        self._window_h = self.config.window_height

        self._mouse_dragging = False
        self._mouse_rotating = False
        self._mouse_last: tuple[float, float] | None = None

    def _toast(self, message: str, duration_s: float = 2.0) -> None:
        self._toast_text = message
        self._toast_until = time.perf_counter() + duration_s

    def _active_toast(self, now: float) -> str:
        return self._toast_text if now < self._toast_until else ""

    def _aspect(self) -> float:
        return float(self._window_w) / max(float(self._window_h), 1.0)

    def _cycle_effect(self, delta: int) -> None:
        effects = list(EffectType)
        idx = (effects.index(self.effect) + delta) % len(effects)
        self.effect = effects[idx]
        self._toast(f"FX: {EFFECT_LABELS[self.effect]}")

    def _set_effect(self, eff: EffectType) -> None:
        self.effect = eff
        self._toast(f"FX: {EFFECT_LABELS[self.effect]}")

    def _cycle_mask_mode(self) -> None:
        idx = (MASK_MODE_ORDER.index(self.mask_mode) + 1) % len(MASK_MODE_ORDER)
        self.mask_mode = MASK_MODE_ORDER[idx]
        if self.mask_mode in (MaskMode.OBJECT_INSIDE, MaskMode.OBJECT_ONLY, MaskMode.OBJECT_EXCLUDE):
            if not self.yolo.is_enabled:
                self._toast(f"MASK: {self.mask_mode.value} (press Y to enable YOLO)")
                return
        self._toast(f"MASK: {self.mask_mode.value}")

    def _toggle_yolo(self) -> None:
        enabled = self.yolo.toggle()
        if enabled:
            self._toast(f"YOLO ON ({self.config.yolo.model_name})")
        else:
            self._toast(self.yolo.status, duration_s=3.0)

    def _cycle_class_filter(self) -> None:
        dets = self.yolo.get_latest().objects
        labels = sorted({d.label for d in dets})
        if not labels:
            self.class_filter = None
            self._toast("CLASS FILTER: ALL")
            return
        options: list[str | None] = [None, *labels]
        cur_idx = options.index(self.class_filter) if self.class_filter in options else 0
        self.class_filter = options[(cur_idx + 1) % len(options)]
        self._toast(f"CLASS FILTER: {self.class_filter.upper() if self.class_filter else 'ALL'}")

    def _toggle_frame(self) -> None:
        if not self.frame_ctrl.frame.is_visible:
            self.frame_ctrl.show_default(self._aspect())
            self.state_machine.force_locked()
            self._toast("FRAME CREATED (LOCKED)")
        else:
            self.frame_ctrl.dismiss()
            self.state_machine.force_idle()
            self._toast("FRAME DISMISSED")

    def _cycle_aspect_ratio(self) -> None:
        self._aspect_preset_idx = (self._aspect_preset_idx + 1) % len(FRAME_ASPECT_PRESETS)
        label, ratio = FRAME_ASPECT_PRESETS[self._aspect_preset_idx]
        self.frame_ctrl.set_aspect_ratio(ratio, self._aspect())
        self._toast(f"RATIO: {label}")

    def _capture_snapshot(self, image_bgr: np.ndarray) -> None:
        try:
            out_path = save_snapshot_bgr(image_bgr)
            logger.info("Saved snapshot to %s", out_path)
            self._toast(f"SAVED: {out_path.name}", duration_s=2.4)
        except OSError as exc:
            logger.warning("Snapshot export failed: %s", exc)
            self._toast("SNAPSHOT FAILED", duration_s=2.4)

    def _reset_all(self) -> None:
        self.frame_ctrl.reset()
        self.interpreter.reset()
        self.state_machine.reset()
        self.effect = self.config.default_effect
        self.mask_mode = self.config.default_mask_mode
        self.intensity = self.config.default_intensity
        self.class_filter = None
        self.paused = False
        self.show_guide = False
        self._aspect_preset_idx = 0
        self._toast("RESET COMPLETE")

    def _handle_action_key(self, key_name: str) -> None:
        """Unified single-press keyboard action handler shared by Pygame & OpenCV."""
        if key_name == "t":
            self.thanos.toggle()
            if self.thanos.active:
                self.interpreter.reset()
                self.state_machine.reset()
                self.frame_ctrl.dismiss()
                self.thanos_auth.reset()
                self.thanos_pose_smoother.reset()
                self._thanos_pose = None
                self._thanos_opacity = 0.0
                self._thanos_charge = 0.0
                self.thanos_snap.reset()
                self.thanos_effect.reset()
                self._toast("THANOS MODE ON")
            else:
                self.interpreter.reset()
                self.state_machine.reset()
                self.thanos_auth.reset()
                self.thanos_pose_smoother.reset()
                self._thanos_pose = None
                self._thanos_opacity = 0.0
                self._thanos_charge = 0.0
                self.thanos_snap.reset()
                self.thanos_effect.reset()
                self._toast("THANOS MODE OFF")
            return
        if self.thanos.active:
            if key_name == "escape":
                self.thanos.disable()
                self.interpreter.reset()
                self.state_machine.reset()
                self.thanos_auth.reset()
                self.thanos_pose_smoother.reset()
                self._thanos_pose = None
                self._thanos_opacity = 0.0
                self._thanos_charge = 0.0
                self._toast("THANOS MODE OFF")
                return
            if key_name == "space":
                if not self.thanos.test_snap():
                    self._toast("SNAP TEST: EQUIPPED ONLY")
                return
            if key_name == "k":
                self._clean_plate_frames = []
                self._capturing_clean_plate = True
                self._toast("CLEAN PLATE: collect 12 frames")
                return
            return
        if key_name == "escape" or key_name == "x":
            self._running = False
        elif key_name == "space":
            self._toggle_frame()
        elif key_name in ("backspace", "delete", "c"):
            self.frame_ctrl.dismiss()
            self.state_machine.force_idle()
            self._toast("FRAME DISMISSED")
        elif key_name in ("1", "2", "3", "4", "5", "6", "7", "8"):
            self._set_effect(EffectType(int(key_name) - 1))
        elif key_name == "[":
            self._cycle_effect(-1)
        elif key_name == "]":
            self._cycle_effect(1)
        elif key_name == "m":
            self._cycle_mask_mode()
        elif key_name == "v":
            self._cycle_aspect_ratio()
        elif key_name in ("g", "/"):
            self.show_guide = not self.show_guide
            self._toast(f"GUIDE: {'ON' if self.show_guide else 'OFF'}")
        elif key_name in ("enter", "f12"):
            self._snapshot_requested = True
        elif key_name == "l":
            self.show_landmarks = not self.show_landmarks
            self._toast(f"LANDMARKS: {'ON' if self.show_landmarks else 'OFF'}")
        elif key_name == "h":
            self.show_hud = not self.show_hud
        elif key_name == "f":
            new_m = not self.camera.mirror
            self.camera.set_mirror(new_m)
            self._toast(f"MIRROR: {'ON' if new_m else 'OFF'}")
        elif key_name == "y":
            self._toggle_yolo()
        elif key_name == "o":
            self._cycle_class_filter()
        elif key_name == "p":
            self.paused = not self.paused
            self._toast("PAUSED" if self.paused else "RESUMED")
        elif key_name == "r":
            self._reset_all()
        elif key_name == ",":
            self.intensity = max(0.1, round(self.intensity - 0.1, 2))
            self._toast(f"INTENSITY: {int(self.intensity * 100)}%")
        elif key_name == ".":
            self.intensity = min(1.0, round(self.intensity + 0.1, 2))
            self._toast(f"INTENSITY: {int(self.intensity * 100)}%")

    def _apply_continuous_keys(self, held: set[str], dt_s: float) -> None:
        if not held:
            return
        if self.thanos.active:
            return
        if not self.frame_ctrl.frame.is_visible and any(
            k in held for k in ("w", "a", "s", "d", "up", "down", "left", "right", "q", "e", "=", "+")
        ):
            self.frame_ctrl.show_default(self._aspect())
            self.state_machine.force_locked()

        move_speed = 0.55 * dt_s
        if "a" in held or "left" in held:
            self.frame_ctrl.translate(-move_speed, 0.0)
        if "d" in held or "right" in held:
            self.frame_ctrl.translate(move_speed, 0.0)
        if "w" in held or "up" in held:
            self.frame_ctrl.translate(0.0, -move_speed)
        if "s" in held or "down" in held:
            self.frame_ctrl.translate(0.0, move_speed)
        if "q" in held:
            self.frame_ctrl.rotate(-1.8 * dt_s)
        if "e" in held:
            self.frame_ctrl.rotate(1.8 * dt_s)
        if "=" in held or "+" in held:
            self.frame_ctrl.scale(1.0 + 1.1 * dt_s, self._aspect())
        if "-" in held:
            self.frame_ctrl.scale(max(0.5, 1.0 - 1.1 * dt_s), self._aspect())

    def _make_error_frame(self, width: int, height: int, message: str) -> np.ndarray:
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        # Subtle dark slate radial-like gradient backdrop.
        canvas[:] = (16, 12, 10)
        card_w = min(width - 64, 640)
        card_h = 190
        x1 = (width - card_w) // 2
        y1 = (height - card_h) // 2
        x2 = x1 + card_w
        y2 = y1 + card_h
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (28, 20, 18), thickness=-1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 92, 235), thickness=1, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (x1, y1), (x1 + 5, y2), (110, 92, 255), thickness=-1)
        cv2.putText(canvas, "PRISM  //  CAMERA UNAVAILABLE", (x1 + 28, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (130, 118, 255), 2, cv2.LINE_AA)
        cv2.line(canvas, (x1 + 28, y1 + 68), (x2 - 28, y1 + 68), (75, 65, 95), 1, cv2.LINE_AA)
        cv2.putText(canvas, message[:66], (x1 + 28, y1 + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 236, 245), 1, cv2.LINE_AA)
        cv2.putText(canvas, "ESC  Exit    |    Run with --demo to preview shaders without a webcam", (x1 + 28, y1 + 150), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 198, 224), 1, cv2.LINE_AA)
        return canvas

    def _step_pipeline(self, now: float, dt_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, HudSnapshot]:
        self.thanos.update()
        thanos_debug = ""
        cam_frame = self.camera.get_latest()
        if cam_frame is None:
            err = self.camera.last_error or "Waiting for camera stream..."
            frame_bgr = self._make_error_frame(self._window_w, self._window_h, err)
            hud_rgba = np.zeros((self._window_h, self._window_w, 4), dtype=np.uint8)
            empty_track = HandTrackingResult(hands=(), timestamp_s=now, inference_ms=0.0)
            empty_gest = self.interpreter.interpret(())
            empty_int = InteractionOutput(InteractionState.IDLE, InteractionEventType.NONE, None, None, 0.0, err)
            snap = HudSnapshot(
                fps=self._fps_ema,
                cam_fps=0.0,
                hand_ms=0.0,
                yolo_ms=0.0,
                renderer_name="",
                camera_backend=self.camera.backend_name,
                effect=self.effect,
                mask_mode=self.mask_mode,
                intensity=self.intensity,
                interaction=empty_int,
                tracking=empty_track,
                gestures=empty_gest,
                detections=DetectionResult((), now, 0.0),
                yolo_enabled=self.yolo.is_enabled,
                yolo_status=self.yolo.status,
                class_filter=self.class_filter,
                show_hud=self.show_hud,
                show_landmarks=self.show_landmarks,
                paused=self.paused,
                hand_backend_status=self.hand_adapter.status_message,
                toast_text=self._active_toast(now),
                thanos_state=self.thanos.state.value,
                thanos_status=self.thanos.status_reason,
                thanos_debug=thanos_debug,
                aspect_label=FRAME_ASPECT_PRESETS[self._aspect_preset_idx][0],
                show_guide=self.show_guide,
            )
            return frame_bgr, hud_rgba, None, snap

        frame_bgr = cam_frame.image_bgr
        h, w = frame_bgr.shape[:2]

        # Feed newest camera frame to async hand & YOLO workers without blocking.
        if not self.paused and cam_frame.frame_index != self._last_cam_idx:
            self._last_cam_idx = cam_frame.frame_index
            self.hand_worker.submit(frame_bgr, cam_frame.timestamp_s)
            if self.yolo.is_enabled:
                self.yolo.submit_frame(frame_bgr, cam_frame.timestamp_s)
            if self.thanos.active:
                self.thanos_human.start()
                self.thanos_human.submit(frame_bgr, cam_frame.timestamp_s)
                if self._capturing_clean_plate:
                    self._clean_plate_frames.append(frame_bgr.copy())
                    if len(self._clean_plate_frames) >= 12:
                        median = np.median(np.stack(self._clean_plate_frames, axis=0), axis=0)
                        self.thanos_effect.clean_plate = np.clip(median, 0, 255).astype(np.uint8)
                        self._clean_plate_frames = []
                        self._capturing_clean_plate = False
                        self._toast("CLEAN PLATE READY")

        tracking = self.hand_worker.get_latest()
        # Discard stale landmarks older than 0.6s so old hands don't yank the frame.
        if tracking.timestamp_s > 0.0 and (now - tracking.timestamp_s) > 0.6:
            tracking = HandTrackingResult(hands=(), timestamp_s=tracking.timestamp_s, inference_ms=tracking.inference_ms)

        thanos_hand = None
        thanos_reason = "THANOS MODE OFF"
        thanos_debug = ""
        self._thanos_charge = 0.0
        if self.thanos.active:
            thanos_hand, thanos_reason = self.thanos_auth.update(
                tracking.hands,
                tracking.timestamp_s if tracking.timestamp_s > 0.0 else now,
                mirrored=self.camera.mirror,
            )
            if self.thanos_auth.valid:
                self.thanos.hand_validated()
            elif thanos_hand is None:
                self.thanos.tracking_lost()
            self.thanos.status_reason = thanos_reason

            raw_pose = (
                estimate_hand_pose_3d(thanos_hand, aspect=float(w) / max(float(h), 1.0), scale_multiplier=1.08)
                if thanos_hand is not None
                else None
            )
            self._thanos_pose = self.thanos_pose_smoother.update(raw_pose, scale_multiplier=1.08)
            target_opacity = 1.0 if (thanos_hand is not None and self.thanos_auth.valid) else (0.45 if thanos_hand is not None else 0.0)
            fade_rate = min(1.0, dt_s * 8.0)
            self._thanos_opacity += (target_opacity - self._thanos_opacity) * fade_rate
            if self.thanos_effect.phase == "CHARGE":
                self._thanos_charge = 1.0
            elif self.thanos_effect.phase == "DISSOLVE":
                self._thanos_charge = max(0.0, 1.0 - self.thanos_effect.progress)
        else:
            self._thanos_pose = None
            self._thanos_opacity = 0.0
            self.thanos_pose_smoother.reset()

        if self.thanos.active:
            snap_fired, snap_debug = self.thanos_snap.update(
                thanos_hand,
                tracking.timestamp_s if tracking.timestamp_s > 0.0 else now,
                gated=self.thanos.state == ThanosState.EQUIPPED
                and self.thanos_auth.valid,
            )
            if snap_fired:
                human = self.thanos_human.get_latest()
                if human.reliable:
                    self.thanos.detect_snap()
                    if human.mask is not None:
                        self.thanos_effect.start(frame_bgr, human.mask, now)
                        self.thanos.begin_dissolve()
                    self._toast("SNAP DETECTED")
                else:
                    self.thanos.status_reason = human.status
            thanos_debug = (
                f"d={snap_debug.distance:.2f} v={snap_debug.velocity:.2f} "
                f"score={snap_debug.score:.2f} {snap_debug.phase.value}"
            )
        if self.thanos.active and self.thanos_effect.phase != "IDLE":
            effect_phase, _ = self.thanos_effect.update(now)
            if effect_phase == "RESTORE" and self.thanos.state == ThanosState.DISSOLVING:
                self.thanos.begin_restore()
            if effect_phase == "COOLDOWN" and self.thanos.state in (
                ThanosState.DISSOLVING,
                ThanosState.RESTORING,
            ):
                self.thanos.enter_cooldown()

        # Only re-evaluate gesture state machine when a fresh tracking result arrives
        # or smoothly advance dwell timers if tracking is live.
        if self.thanos.active:
            analysis = GestureFrameAnalysis((), None, False, False, False, None)
        else:
            analysis = self.interpreter.interpret(tracking.hands) if not self.paused else GestureFrameAnalysis((), None, False, False, False, None)
        if not self.paused and not self.thanos.active:
            interaction = self.state_machine.update(analysis, dt_s)
            self._apply_interaction(interaction, w, h, dt_s)
        else:
            interaction = InteractionOutput(
                state=self.state_machine.state,
                event=InteractionEventType.NONE,
                pinch_pair=None,
                pointer=None,
                status_hint="PAUSED",
            )

        detections = self.yolo.get_latest()
        obj_mask: np.ndarray | None = None
        if self.yolo.is_enabled and detections.objects:
            # Rasterize at quarter resolution for fast mask upload & soft feathering.
            obj_mask = rasterize_object_mask(
                detections.objects,
                out_w=max(64, w // 2),
                out_h=max(36, h // 2),
                class_filter=self.class_filter,
                feather_px=4.0,
            )

        snap = HudSnapshot(
            fps=self._fps_ema,
            cam_fps=self.camera.capture_fps,
            hand_ms=tracking.inference_ms,
            yolo_ms=detections.inference_ms,
            renderer_name="",
            camera_backend=self.camera.backend_name,
            effect=self.effect,
            mask_mode=self.mask_mode,
            intensity=self.intensity,
            interaction=interaction,
            tracking=tracking,
            gestures=analysis,
            detections=detections,
            yolo_enabled=self.yolo.is_enabled,
            yolo_status=self.yolo.status,
            class_filter=self.class_filter,
            show_hud=self.show_hud,
            show_landmarks=self.show_landmarks,
            paused=self.paused,
            hand_backend_status=self.hand_adapter.status_message,
            toast_text=self._active_toast(now),
            thanos_state=self.thanos.state.value,
            thanos_status=self.thanos.status_reason,
            thanos_debug=thanos_debug,
            aspect_label=FRAME_ASPECT_PRESETS[self._aspect_preset_idx][0],
            show_guide=self.show_guide,
        )
        hud_rgba = render_hud_rgba(w, h, snap)
        if self.thanos.active and not self._use_3d_gauntlet:
            mapper = CoordinateMapper(w, h, mirror=self.camera.mirror)
            fade = 1.0 if thanos_hand is not None and self.thanos_auth.valid else 0.0
            hud_rgba = self.thanos_overlay.render(
                hud_rgba,
                thanos_hand,
                mapper,
                now - self._start_time,
                fade=fade,
            )
        return frame_bgr, hud_rgba, obj_mask, snap

    def _apply_interaction(self, interaction: InteractionOutput, w: int, h: int, dt_s: float) -> None:
        aspect = float(w) / max(float(h), 1.0)
        if interaction.event == InteractionEventType.FRAME_CREATE and interaction.pinch_pair is not None:
            self.frame_ctrl.update_from_pinches(interaction.pinch_pair[0], interaction.pinch_pair[1], aspect, dt_s)
            self._toast("FRAME CREATED")
        elif interaction.event == InteractionEventType.FRAME_UPDATE and interaction.pinch_pair is not None:
            self.frame_ctrl.update_from_pinches(interaction.pinch_pair[0], interaction.pinch_pair[1], aspect, dt_s)
        elif interaction.event == InteractionEventType.TRACKING_RECOVERED and interaction.pinch_pair is not None:
            self.frame_ctrl.update_from_pinches(interaction.pinch_pair[0], interaction.pinch_pair[1], aspect, dt_s)
        elif interaction.event == InteractionEventType.FRAME_COMMIT:
            self.frame_ctrl.lock()
            self._toast("FRAME LOCKED", 1.2)
        elif interaction.event == InteractionEventType.FRAME_DISMISS:
            self.frame_ctrl.dismiss()
            self._toast("FRAME DISMISSED", 1.2)
        elif interaction.event == InteractionEventType.PICKER_SELECT_EFFECT and interaction.pointer is not None:
            picked = hit_test_effect_picker(interaction.pointer[0], interaction.pointer[1], w, h)
            if picked is not None:
                self._set_effect(picked)
            else:
                self._cycle_effect(1)

    def run(self) -> int:
        """Start camera, hand worker, renderer, and run the main event loop safely."""
        cam_ok = self.camera.start()
        if not cam_ok:
            logger.warning("Camera did not open: %s", self.camera.last_error)

        self.hand_worker.start()
        if self.options.enable_yolo:
            self.yolo.enable()

        self._running = True
        try:
            if self.config.prefer_gpu_renderer:
                try:
                    return self._run_pygame_gl()
                except Exception as exc:
                    logger.warning("ModernGL/Pygame renderer unavailable (%s). Falling back to OpenCV CPU.", exc)
            return self._run_opencv_fallback()
        finally:
            self.shutdown()

    def _run_pygame_gl(self) -> int:
        import pygame

        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        pygame.display.set_caption(self.config.window_title)

        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        pygame.display.set_mode((self._window_w, self._window_h), flags)

        renderer = ModernGLRenderer(self._window_w, self._window_h)
        self._use_3d_gauntlet = renderer.has_3d_gauntlet
        logger.info("Using renderer: %s (3D gauntlet=%s)", renderer.name, self._use_3d_gauntlet)
        clock = pygame.time.Clock()
        rendered_frames = 0

        key_map = {
            pygame.K_ESCAPE: "escape",
            pygame.K_x: "x",
            pygame.K_SPACE: "space",
            pygame.K_BACKSPACE: "backspace",
            pygame.K_DELETE: "delete",
            pygame.K_c: "c",
            pygame.K_1: "1",
            pygame.K_2: "2",
            pygame.K_3: "3",
            pygame.K_4: "4",
            pygame.K_5: "5",
            pygame.K_6: "6",
            pygame.K_7: "7",
            pygame.K_8: "8",
            pygame.K_LEFTBRACKET: "[",
            pygame.K_RIGHTBRACKET: "]",
            pygame.K_m: "m",
            pygame.K_v: "v",
            pygame.K_g: "g",
            pygame.K_SLASH: "/",
            pygame.K_RETURN: "enter",
            pygame.K_KP_ENTER: "enter",
            pygame.K_F12: "f12",
            pygame.K_l: "l",
            pygame.K_h: "h",
            pygame.K_f: "f",
            pygame.K_y: "y",
            pygame.K_o: "o",
            pygame.K_p: "p",
            pygame.K_r: "r",
            pygame.K_COMMA: ",",
            pygame.K_PERIOD: ".",
            pygame.K_t: "t",
            pygame.K_k: "k",
        }
        held_map = {
            pygame.K_w: "w",
            pygame.K_a: "a",
            pygame.K_s: "s",
            pygame.K_d: "d",
            pygame.K_UP: "up",
            pygame.K_DOWN: "down",
            pygame.K_LEFT: "left",
            pygame.K_RIGHT: "right",
            pygame.K_q: "q",
            pygame.K_e: "e",
            pygame.K_EQUALS: "=",
            pygame.K_PLUS: "+",
            pygame.K_KP_PLUS: "+",
            pygame.K_MINUS: "-",
            pygame.K_KP_MINUS: "-",
        }

        try:
            while self._running:
                now = time.perf_counter()
                dt_s = max(1e-4, min(0.1, now - self._last_tick))
                self._last_tick = now
                inst_fps = 1.0 / dt_s
                self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.90 * self._fps_ema + 0.10 * inst_fps)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self._running = False
                    elif event.type == pygame.VIDEORESIZE:
                        self._window_w = max(320, event.w)
                        self._window_h = max(240, event.h)
                        renderer.resize(self._window_w, self._window_h)
                    elif event.type == pygame.KEYDOWN:
                        action = key_map.get(event.key)
                        if action:
                            self._handle_action_key(action)
                    elif event.type == pygame.MOUSEBUTTONDOWN:
                        if self.thanos.active:
                            continue
                        mx, my = event.pos
                        nx, ny = mx / max(self._window_w, 1), my / max(self._window_h, 1)
                        if event.button == 1:
                            if self.state_machine.state == InteractionState.EFFECT_PICKER:
                                picked = hit_test_effect_picker(nx, ny, self._window_w, self._window_h)
                                if picked is not None:
                                    self._set_effect(picked)
                                    self.state_machine.force_locked()
                                    continue
                            if not self.frame_ctrl.frame.is_visible:
                                self.frame_ctrl.show_default(self._aspect())
                                self.state_machine.force_locked()
                            self._mouse_dragging = True
                            self._mouse_last = (nx, ny)
                        elif event.button == 3:
                            self._mouse_rotating = True
                            self._mouse_last = (nx, ny)
                        elif event.button == 4:
                            self.frame_ctrl.scale(1.08, self._aspect())
                        elif event.button == 5:
                            self.frame_ctrl.scale(0.92, self._aspect())
                    elif event.type == pygame.MOUSEBUTTONUP:
                        if event.button == 1:
                            self._mouse_dragging = False
                        elif event.button == 3:
                            self._mouse_rotating = False
                    elif event.type == pygame.MOUSEMOTION and self._mouse_last is not None:
                        mx, my = event.pos
                        nx, ny = mx / max(self._window_w, 1), my / max(self._window_h, 1)
                        dx = nx - self._mouse_last[0]
                        dy = ny - self._mouse_last[1]
                        if self._mouse_dragging:
                            self.frame_ctrl.translate(dx, dy)
                        elif self._mouse_rotating:
                            self.frame_ctrl.rotate(dx * math.pi * 1.4)
                        self._mouse_last = (nx, ny)

                keys = pygame.key.get_pressed()
                held = {name for code, name in held_map.items() if keys[code]}
                self._apply_continuous_keys(held, dt_s)

                frame_bgr, hud_rgba, obj_mask, _ = self._step_pipeline(now, dt_s)
                renderer.render(
                    frame_bgr=frame_bgr,
                    hud_rgba=hud_rgba,
                    virtual_frame=self.frame_ctrl.frame,
                    effect=self.effect,
                    mask_mode=self.mask_mode,
                    object_mask=obj_mask,
                    has_objects_enabled=self.yolo.is_enabled,
                    time_s=now - self._start_time,
                    intensity=self.intensity,
                    dissolve_snapshot=self.thanos_effect.snapshot,
                    dissolve_mask=self.thanos_effect.mask,
                    dissolve_background=self.thanos_effect.background,
                    dissolve_progress=(
                        self.thanos_effect.progress
                        if self.thanos.active
                        and self.thanos_effect.phase in ("CHARGE", "DISSOLVE", "RESTORE")
                        else None
                    ),
                    thanos_pose=self._thanos_pose if self.thanos.active else None,
                    thanos_opacity=self._thanos_opacity if self.thanos.active else 0.0,
                    thanos_charge=self._thanos_charge if self.thanos.active else 0.0,
                )
                if self._snapshot_requested:
                    self._snapshot_requested = False
                    self._capture_snapshot(renderer.read_bgr())
                pygame.display.flip()
                clock.tick(60)
                rendered_frames += 1
                if self.options.max_frames > 0 and rendered_frames >= self.options.max_frames:
                    break
        finally:
            renderer.close()
            pygame.quit()
        return 0

    def _run_opencv_fallback(self) -> int:
        renderer = OpenCvFallbackRenderer()
        self._use_3d_gauntlet = False
        logger.info("Using renderer: %s", renderer.name)
        cv2.namedWindow(self.config.window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.config.window_title, self._window_w, self._window_h)
        rendered_frames = 0

        try:
            while self._running:
                now = time.perf_counter()
                dt_s = max(1e-4, min(0.1, now - self._last_tick))
                self._last_tick = now
                inst_fps = 1.0 / dt_s
                self._fps_ema = inst_fps if self._fps_ema == 0.0 else (0.90 * self._fps_ema + 0.10 * inst_fps)

                frame_bgr, hud_rgba, obj_mask, _ = self._step_pipeline(now, dt_s)
                if self.thanos.active and self.thanos_effect.phase != "IDLE":
                    frame_bgr = self.thanos_effect.render_cpu(frame_bgr, now)
                out_bgr = renderer.render_bgr(
                    frame_bgr=frame_bgr,
                    hud_rgba=hud_rgba,
                    virtual_frame=self.frame_ctrl.frame,
                    effect=self.effect,
                    mask_mode=self.mask_mode,
                    object_mask=obj_mask,
                    has_objects_enabled=self.yolo.is_enabled,
                    time_s=now - self._start_time,
                    intensity=self.intensity,
                )
                if self._snapshot_requested:
                    self._snapshot_requested = False
                    self._capture_snapshot(out_bgr)
                cv2.imshow(self.config.window_title, out_bgr)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    self._handle_action_key("escape")
                elif key == 32:
                    self._handle_action_key("space")
                elif key in (10, 13):
                    self._handle_action_key("enter")
                elif key in (8, 127):
                    self._handle_action_key("backspace")
                elif 0 < key < 128:
                    ch = chr(key).lower()
                    if ch in ("w", "a", "s", "d", "q", "e", "=", "+", "-"):
                        self._apply_continuous_keys({ch}, max(dt_s, 0.04))
                    else:
                        self._handle_action_key(ch)

                if cv2.getWindowProperty(self.config.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                rendered_frames += 1
                if self.options.max_frames > 0 and rendered_frames >= self.options.max_frames:
                    break
        finally:
            cv2.destroyAllWindows()
        return 0

    def shutdown(self) -> None:
        """Safely release camera, MediaPipe worker, and YOLO worker."""
        self.yolo.close()
        self.thanos_human.close()
        self.hand_worker.close()
        self.camera.stop()
