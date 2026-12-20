# PRISM Project Docs

This bundle contains the initial planning and architecture documents for
PRISM.

-   `PLAN.md` --- product scope, gesture interaction, technology stack,
    milestones, project tree, and acceptance criteria.
-   `AGENTS.md` --- repository instructions for coding agents and
    contributors.
-   `ARCHITECTURE.md` --- system components, data flow, state machine,
    coordinate model, rendering, and future YOLO extension.

Recommended first build: native Android MVP using Kotlin, Jetpack
Compose, CameraX, MediaPipe Hand Landmarker, and GPU shaders. YOLO is
deliberately deferred until gesture-controlled frame manipulation works
reliably.

## THANOS MODE

Press `T` in the focused PRISM window to enter THANOS MODE. `T` toggles it, `Esc`
restores the normal view, `Space` triggers a test snap only in `EQUIPPED`, and `K`
captures a 12-frame median clean plate. Webcam snap recognition is unreliable;
the Space fallback is deterministic.

The gauntlet is currently a 2D procedural placeholder because
`assets/thanos/gauntlet_reference.jpg` is absent. Segmentation uses
`models/selfie_segmenter.tflite`; missing or unreliable masks leave the frame
untouched.

