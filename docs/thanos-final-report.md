# THANOS MODE Final Report

## Files added

- `prism/thanos/__init__.py`
- `prism/thanos/state.py`
- `prism/thanos/mode_controller.py`
- `prism/thanos/hand_authentication.py`
- `prism/thanos/gauntlet_overlay.py`
- `prism/thanos/build_overlay.py`
- `prism/thanos/snap_detector.py`
- `prism/thanos/human_target.py`
- `prism/thanos/infinity_effect.py`
- `assets/thanos/gauntlet_overlay.png`
- `assets/thanos/gauntlet_anchors.json`
- `tests/test_thanos_state.py`
- `tests/test_thanos_hand_overlay.py`
- `tests/test_thanos_snap.py`
- `tests/test_thanos_segmentation.py`
- `tests/test_thanos_dissolve.py`
- `docs/thanos-decisions.md`
- `docs/thanos-integration-plan.md`

## Files modified

- `prism/config.py` — added `ThanosConfig` and top-level configuration.
- `prism/app.py` — THANOS input, one gesture gate, workers, snapshot, and renderer integration.
- `prism/hud.py` — THANOS state/status/debug fields.
- `prism/shaders.py` — dissolve GLSL shader.
- `prism/renderer.py` — ModernGL dissolve textures/post-process pass.
- `README.md` and `ARCHITECTURE.md` — activation, keys, and limits.

## Existing behavior preserved

THANOS disabled uses the original camera, gestures, frame, HUD, and renderer behavior.
No global keyboard hooks were added.

## Activation and keys

- `T`: toggle THANOS MODE.
- `Esc`: restore normal camera view immediately.
- `Space`: test snap only in `EQUIPPED`.
- `K`: collect a 12-frame median clean plate.

## Overlay limitations

The gauntlet is a 2D homography/affine overlay mapped to wrist/index/middle/ring/pinky
MCP landmarks. It is not 3D finger articulation. The real reference image was missing,
so the delivered overlay is procedural placeholder artwork.

## Snap detection

Snap detection uses normalized thumb-tip/middle-tip distance over wrist/middle-MCP
palm size, real timestamps, hysteresis, cooldown, and a confidence score. Synthetic
tests cover fast snap, slow pinch rejection, and immediate cooldown rejection.
Live webcam snap recognition remains inherently unreliable.

## Segmentation

MediaPipe Image Segmenter is used with:

- `models/selfie_segmenter.tflite`
- Official URL: `https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite`
- SHA-256: `191AC9529AE506EE0BEEFA6B2C945A172DAB9D07D1E802A290A4E4038226658B`

The worker uses latest-frame backpressure and mask cleanup. Ultralytics was not
installed, and no bounding-box fallback is used. Missing or unreliable masks leave
the live frame untouched.

## Dissolve and background

The effect freezes the person frame and mask at snap time. Background fill prefers
a 12-frame median clean plate, otherwise uses a rolling buffer and one-time
downscaled OpenCV inpaint. The timeline is charge, dissolve, restore, and cooldown.
ModernGL uses a dissolve post-process shader; CPU fallback uses NumPy/OpenCV.

## Verification

- Full suite: 37 passed.
- CPU demo smoke: 30 synthetic demo frames launched successfully.
- Synthetic performance:
  - Off: 1408.7 FPS, 0.71 ms/frame.
  - Idle: 581.6 FPS, 1.72 ms/frame.
  - Equipped: 810.8 FPS, 1.23 ms/frame.
  - Dissolving: 10.4 FPS, 95.90 ms/frame.

No live webcam or GPU benchmark was claimed.

## Not implemented or not verified

- Live webcam snap tuning.
- Real-gauntlet reference asset.
- Live GPU measurement.
- Live segmentation quality on a webcam.
- GPU particle point sprites; particles use the CPU fallback in this implementation.

## Decisions

See `docs/thanos-decisions.md`.
