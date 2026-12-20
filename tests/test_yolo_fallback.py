"""Unit tests for modular YOLO adapter fallback and object-aware mask policies."""

import numpy as np

from prism.config import MaskMode
from prism.object_detection import (
    DetectedObject,
    YoloDetectorAdapter,
    combine_masks,
    rasterize_object_mask,
)


def test_rasterize_object_mask_filters_by_class():
    objs = (
        DetectedObject(0, "person", 0.9, 0.1, 0.1, 0.4, 0.8),
        DetectedObject(67, "cell phone", 0.85, 0.6, 0.2, 0.9, 0.6),
    )
    m_all = rasterize_object_mask(objs, 100, 100, class_filter=None, feather_px=0.0)
    assert m_all[50, 25] > 0.9
    assert m_all[40, 75] > 0.9

    m_person = rasterize_object_mask(objs, 100, 100, class_filter="person", feather_px=0.0)
    assert m_person[50, 25] > 0.9
    assert m_person[40, 75] == 0.0


def test_combine_masks_modes():
    frame = np.zeros((10, 10), dtype=np.float32)
    frame[2:8, 2:8] = 1.0
    obj = np.zeros((10, 10), dtype=np.float32)
    obj[4:10, 4:10] = 1.0

    # OBJECT_INSIDE = intersection
    m_int = combine_masks(frame, obj, MaskMode.OBJECT_INSIDE, has_objects_enabled=True)
    assert m_int[5, 5] == 1.0
    assert m_int[2, 2] == 0.0
    assert m_int[9, 9] == 0.0

    # OBJECT_ONLY
    m_only = combine_masks(frame, obj, MaskMode.OBJECT_ONLY, has_objects_enabled=True)
    assert m_only[9, 9] == 1.0
    assert m_only[0, 0] == 0.0

    # OBJECT_EXCLUDE
    m_exc = combine_masks(frame, obj, MaskMode.OBJECT_EXCLUDE, has_objects_enabled=True)
    assert m_exc[9, 9] == 0.0
    assert m_exc[0, 0] == 1.0

    # When YOLO is disabled, OBJECT_INSIDE gracefully falls back to frame mask.
    m_fb = combine_masks(frame, None, MaskMode.OBJECT_INSIDE, has_objects_enabled=False)
    assert np.array_equal(m_fb, frame)


def test_yolo_adapter_safe_when_disabled():
    adapter = YoloDetectorAdapter()
    assert not adapter.is_enabled
    # Submitting frames while disabled is a safe no-op.
    adapter.submit_frame(np.zeros((64, 64, 3), dtype=np.uint8), 1.0)
    assert adapter.get_latest().objects == ()
    adapter.close()
