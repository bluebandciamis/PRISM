"""Modular YOLO object detection adapter for optional object-aware effects.

Design goals:
- Strictly optional: if ``ultralytics`` or model weights are unavailable, PRISM
  continues running all core camera, hand-tracking, frame, and shader features.
- Asynchronous worker thread so inference latency never blocks rendering.
- Outputs normalized preview-space bounding boxes (and optional segmentation
  polygons/masks when a ``*-seg`` model is used).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from prism.config import MaskMode, YoloConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectedObject:
    """One detected object in normalized preview coordinates ``[0, 1]``."""

    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    mask_polygon: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class DetectionResult:
    """Timestamped object detections for a preview frame."""

    objects: tuple[DetectedObject, ...]
    timestamp_s: float
    inference_ms: float


def rasterize_object_mask(
    objects: tuple[DetectedObject, ...],
    out_w: int,
    out_h: int,
    class_filter: str | None = None,
    feather_px: float = 3.0,
) -> np.ndarray:
    """Convert detected objects into a soft float32 mask in ``[0, 1]`` of shape ``(out_h, out_w)``."""
    mask = np.zeros((max(out_h, 0), max(out_w, 0)), dtype=np.float32)
    if not objects or out_w <= 0 or out_h <= 0:
        return mask

    target = class_filter.lower() if class_filter else None
    for obj in objects:
        if target is not None and obj.label.lower() != target:
            continue
        if obj.mask_polygon and len(obj.mask_polygon) >= 3:
            pts = np.array(
                [[int(round(px * out_w)), int(round(py * out_h))] for px, py in obj.mask_polygon],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts], 1.0)
        else:
            ix1 = max(0, min(out_w - 1, int(round(obj.x1 * out_w))))
            iy1 = max(0, min(out_h - 1, int(round(obj.y1 * out_h))))
            ix2 = max(0, min(out_w, int(round(obj.x2 * out_w))))
            iy2 = max(0, min(out_h, int(round(obj.y2 * out_h))))
            if ix2 > ix1 and iy2 > iy1:
                cv2.rectangle(mask, (ix1, iy1), (ix2, iy2), 1.0, thickness=-1)

    if feather_px > 0.5 and mask.max() > 0.0:
        k = int(round(feather_px * 2.0)) | 1
        k = max(3, min(k, 21))
        mask = cv2.GaussianBlur(mask, (k, k), sigmaX=feather_px * 0.5)
    return np.clip(mask, 0.0, 1.0)


def combine_masks(
    frame_mask: np.ndarray,
    object_mask: np.ndarray | None,
    mode: MaskMode,
    has_objects_enabled: bool,
) -> np.ndarray:
    """Apply the active ``MaskMode`` policy to combine frame and object masks."""
    if mode == MaskMode.INSIDE:
        return frame_mask
    if mode == MaskMode.OUTSIDE:
        return np.clip(1.0 - frame_mask, 0.0, 1.0)

    obj = object_mask if (object_mask is not None and has_objects_enabled) else None
    if obj is None:
        # Graceful fallback if YOLO is disabled/unavailable so preview stays sane.
        return frame_mask if mode == MaskMode.OBJECT_INSIDE else np.zeros_like(frame_mask)

    if mode == MaskMode.OBJECT_INSIDE:
        return np.clip(frame_mask * obj, 0.0, 1.0)
    if mode == MaskMode.OBJECT_ONLY:
        return np.clip(obj, 0.0, 1.0)
    if mode == MaskMode.OBJECT_EXCLUDE:
        return np.clip(1.0 - obj, 0.0, 1.0)
    return frame_mask


class YoloDetectorAdapter:
    """Optional background YOLO detector (Ultralytics backend when installed)."""

    def __init__(self, config: YoloConfig | None = None) -> None:
        self.config = config or YoloConfig()
        self._model = None
        self._available = False
        self._enabled = False
        self._status = "Disabled (press Y to enable)"

        self._lock = threading.Lock()
        self._pending_frame: tuple[np.ndarray, float] | None = None
        self._latest = DetectionResult(objects=(), timestamp_s=0.0, inference_ms=0.0)
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._init_attempted = False

    @property
    def is_available(self) -> bool:
        return self._available

    @property
    def is_enabled(self) -> bool:
        return self._enabled and self._available

    @property
    def status(self) -> str:
        return self._status

    def get_latest(self) -> DetectionResult:
        with self._lock:
            return self._latest

    def enable(self) -> bool:
        """Lazily load YOLO and start the background detection thread."""
        if self._enabled and self._available:
            return True

        if not self._init_attempted:
            self._init_attempted = True
            self._load_model()

        if not self._available:
            self._enabled = False
            return False

        self._stop_event.clear()
        self._enabled = True
        self._status = f"ACTIVE ({self.config.model_name})"
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_loop, name="prism-yolo", daemon=True)
            self._worker.start()
        return True

    def disable(self) -> None:
        """Stop background inference without unloading the model."""
        self._enabled = False
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.0)
        self._worker = None
        with self._lock:
            self._pending_frame = None
            self._latest = DetectionResult(objects=(), timestamp_s=0.0, inference_ms=0.0)
        self._status = "Disabled (press Y to enable)" if self._available else self._status

    def toggle(self) -> bool:
        """Toggle YOLO on/off. Returns the new enabled state."""
        if self.is_enabled:
            self.disable()
            return False
        return self.enable()

    def submit_frame(self, preview_bgr: np.ndarray, timestamp_s: float) -> None:
        """Submit the newest preview frame (latest-frame overwrite; never blocks)."""
        if not self.is_enabled or preview_bgr is None or preview_bgr.size == 0:
            return
        with self._lock:
            self._pending_frame = (preview_bgr.copy(), timestamp_s)

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
        except Exception:
            self._available = False
            self._status = "Optional: install 'ultralytics' to enable YOLO"
            logger.info("%s", self._status)
            return

        try:
            self._model = YOLO(self.config.model_name)
            self._available = True
            self._status = f"Loaded {self.config.model_name}"
        except Exception as exc:
            self._available = False
            self._status = f"YOLO load failed: {exc}"
            logger.warning("%s", self._status)

    def _worker_loop(self) -> None:
        last_run = 0.0
        while not self._stop_event.is_set():
            now = time.perf_counter()
            if now - last_run < self.config.target_interval_s:
                time.sleep(0.01)
                continue

            item = None
            with self._lock:
                if self._pending_frame is not None:
                    item = self._pending_frame
                    self._pending_frame = None

            if item is None:
                time.sleep(0.01)
                continue

            frame_bgr, ts = item
            last_run = now
            try:
                t0 = time.perf_counter()
                h, w = frame_bgr.shape[:2]
                results = self._model.predict(
                    source=frame_bgr,
                    imgsz=self.config.input_size,
                    conf=self.config.confidence_threshold,
                    iou=self.config.iou_threshold,
                    max_det=self.config.max_detections,
                    verbose=False,
                )
                detections: list[DetectedObject] = []
                if results:
                    r0 = results[0]
                    names = getattr(r0, "names", {}) or {}
                    boxes = getattr(r0, "boxes", None)
                    masks = getattr(r0, "masks", None)
                    polys = masks.xyn if (masks is not None and getattr(masks, "xyn", None) is not None) else None

                    if boxes is not None and len(boxes) > 0:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        clss = boxes.cls.cpu().numpy().astype(int)
                        for i in range(len(xyxy)):
                            bx1, by1, bx2, by2 = xyxy[i]
                            cid = int(clss[i])
                            label = str(names.get(cid, cid))
                            poly_norm = None
                            if polys is not None and i < len(polys) and len(polys[i]) >= 3:
                                poly_norm = tuple((float(p[0]), float(p[1])) for p in polys[i])
                            detections.append(
                                DetectedObject(
                                    class_id=cid,
                                    label=label,
                                    confidence=float(confs[i]),
                                    x1=max(0.0, min(1.0, float(bx1) / float(w))),
                                    y1=max(0.0, min(1.0, float(by1) / float(h))),
                                    x2=max(0.0, min(1.0, float(bx2) / float(w))),
                                    y2=max(0.0, min(1.0, float(by2) / float(h))),
                                    mask_polygon=poly_norm,
                                )
                            )
                inf_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._latest = DetectionResult(objects=tuple(detections), timestamp_s=ts, inference_ms=inf_ms)
            except Exception as exc:
                logger.warning("YOLO inference error (core pipeline unaffected): %s", exc)
                self._status = f"YOLO error: {exc}"
                time.sleep(0.25)

    def close(self) -> None:
        self.disable()
