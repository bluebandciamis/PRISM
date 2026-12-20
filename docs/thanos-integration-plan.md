# PRISM THANOS MODE Integration Plan

Stage 0 baseline: 20 existing tests pass in the PRISM virtual environment.

- Window input: Pygame and OpenCV focused-window event loops in `prism/app.py`.
- Camera: `CameraEngine.get_latest()` returns timestamped preview-oriented BGR frames.
- Hands: reuse `_AsyncHandWorker` and `HandTrackerAdapter`; no second landmarker.
- Gesture gate: `_step_pipeline()` and `_apply_interaction()` are the single dispatch point.
- Rendering: preserve the existing ModernGL/composite pass; add THANOS pass later.
- Coordinates: reuse `CoordinateMapper`.
- HUD: extend `HudSnapshot` and `render_hud_rgba()`.
- Segmentation: add an independent MediaPipe worker in Stage 4.
- Status: Stage 1 complete; Stage 2 complete; Stage 3 complete; Stage 4 complete; Stage 5 in progress.
