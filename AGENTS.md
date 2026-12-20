# AGENTS.md --- PRISM Repository Instructions

This file defines the working rules for AI coding agents and
contributors working in this repository.

## 1. Project summary

PRISM is an Android-first, on-device computer-vision camera experiment.
Users create and manipulate a virtual frame with two-hand gestures and
apply real-time visual effects inside that frame.

The initial stack is:

-   Kotlin
-   Jetpack Compose
-   CameraX
-   MediaPipe Tasks Vision --- Hand Landmarker
-   OpenGL ES 3.0 / Android GPU shader rendering
-   Optional OpenCV utilities
-   Future extension: Ultralytics YOLO detection and segmentation

Read `PLAN.md` for scope, milestones, gesture mapping, and acceptance
criteria. Read `ARCHITECTURE.md` for module boundaries and data flow.

## 2. Non-negotiable product constraints

-   The MVP is Android-first.
-   Core camera, hand tracking, frame manipulation, and effects must
    work on-device.
-   Do not add cloud inference, login, analytics, or frame uploads
    unless explicitly requested.
-   Do not make YOLO a prerequisite for the first MVP. Use MediaPipe
    Hand Landmarker for hand landmarks.
-   Keep the first release to one rectangular frame and four effects:
    negative, green vision, frosted blur, cyber glitch.
-   Provide touch controls as a fallback for every important gesture
    action.
-   Do not silently save camera images or video.

## 3. Engineering principles

### Keep responsibilities separated

-   `camera/`: camera lifecycle, frame acquisition, frame metadata.
-   `handtracking/`: MediaPipe adapter and landmark data models.
-   `gesture/`: gesture interpretation, smoothing, and interaction state
    machine.
-   `frame/`: frame geometry, constraints, and coordinate transforms.
-   `rendering/`: camera texture, frame mask, shaders, and compositing.
-   `ui/`: Compose screens and controls.
-   `domain/`: app-level state and effect types.
-   `util/`: logging and performance instrumentation.

Do not put all processing in `MainActivity`, a Compose screen, or one
giant camera callback.

### Threading and frame lifecycle

-   Never run expensive inference on the main/UI thread.
-   Close/release camera image resources correctly.
-   Use a latest-frame strategy or equivalent backpressure; do not
    accumulate an unbounded queue of camera frames.
-   Keep camera frame timestamps with inference results so stale
    landmarks are not applied to a much newer preview frame.
-   Handle lifecycle changes, permission denial, camera unavailable, and
    inference errors.
-   Do not block the rendering thread waiting for hand inference.

### Coordinate consistency

-   Use normalized coordinates internally where practical.
-   Centralize rotation, mirroring, crop, and preview mapping in
    `CoordinateMapper`.
-   Do not duplicate coordinate conversion formulas across gesture,
    frame, and rendering modules.
-   Document whether coordinates are sensor-oriented,
    analysis-image-oriented, or preview-oriented.
-   Add tests for front-camera mirroring and portrait/landscape
    transforms.

### Gesture robustness

-   Use explicit gesture states, not scattered boolean checks.
-   Add smoothing and hysteresis to reduce jitter and accidental state
    transitions.
-   Use dwell or temporal confirmation for discrete actions such as
    opening the effect picker or dismissing the frame.
-   Avoid triggering actions from a single noisy frame.
-   Keep thresholds configurable and document their units and expected
    range.

### Rendering

-   Apply effects through a shared compositor and `EffectType`
    abstraction.
-   Keep the original camera pixel unchanged outside the active frame
    mask.
-   Support frame translation, scale, and rotation in the mask
    transform.
-   Avoid expensive per-pixel operations when a shader or texture pass
    is more appropriate.
-   Do not add visual effects that materially reduce responsiveness
    without measuring the impact.
-   Keep shader uniforms and coordinate conventions documented.

## 4. Coding conventions

-   Use Kotlin for Android application code.
-   Prefer small, single-purpose classes and pure functions for geometry
    and gesture logic.
-   Use descriptive names; avoid abbreviations except established terms
    such as FPS, UV, ROI, and YOLO.
-   Keep public APIs typed and documented.
-   Handle errors explicitly; do not swallow exceptions silently.
-   Avoid unnecessary dependencies.
-   Pin dependency versions and explain major additions in the pull
    request or change summary.
-   Keep secrets, signing keys, local machine paths, and private
    datasets out of Git.

## 5. Testing requirements

Before considering a feature complete:

1.  Add or update unit tests for geometry, gesture interpretation, or
    state transitions.
2.  Build the Android app.
3.  Test camera lifecycle behavior on a real device when camera code
    changes.
4.  Test front-camera mirroring and portrait/landscape alignment when
    coordinate code changes.
5.  Test that effects remain inside the rotated frame.
6.  Report what was tested and what could not be tested.

Important test cases:

-   No hands detected.
-   One hand detected.
-   Two hands detected.
-   Pinch starts and ends.
-   Pinch confidence fluctuates near threshold.
-   Hands cross or swap order.
-   One hand is temporarily occluded.
-   Camera rotates.
-   App backgrounds and resumes.
-   Frame is rotated and partially clipped.

## 6. Performance requirements

-   Measure camera FPS, hand-inference latency, and render latency
    separately.
-   Prefer dropping stale frames over increasing latency.
-   Keep preview responsive while inference runs.
-   Profile on the actual target smartphone; emulator performance is not
    representative.
-   Do not claim a target FPS is achieved without device measurements.

## 7. YOLO extension rules

YOLO is a later, optional capability.

When adding YOLO:

-   Keep it behind a dedicated adapter/module; do not couple it to
    gesture state logic.
-   Start with a small model and benchmark on the target phone.
-   Validate the exact export format, operators, runtime, and device
    compatibility.
-   Use YOLO detection for object-aware interactions and YOLO
    segmentation for object masks.
-   Do not use object detection as a replacement for hand landmarks
    unless there is a clear, measured reason.
-   Document model provenance, license, input size, labels, and
    evaluation metrics.
-   Do not commit large model weights or datasets without an explicit
    repository decision.

## 8. Privacy and security

-   Camera frames stay on-device by default.
-   No network requests are needed for core MVP functionality.
-   Do not log image data, raw frames, or personal biometric
    information.
-   Request only permissions needed for the feature being implemented.
-   Make capture/export actions explicit and user initiated.

## 9. Working workflow for agents

For each task:

1.  Inspect the existing project structure and current implementation
    before editing.
2.  Read relevant docs (`PLAN.md`, `ARCHITECTURE.md`, and
    feature-specific docs).
3.  State a short implementation plan for multi-file changes.
4.  Make the smallest coherent change.
5.  Add tests for pure logic and state transitions.
6.  Run available build and test commands.
7.  Review the diff for unrelated changes, resource leaks, and
    coordinate inconsistencies.
8.  Summarize changed files, behavior, tests run, and known limitations.

Do not invent successful build/test results. If a command cannot be run
because the Android SDK, device, or dependency access is unavailable,
say so clearly.

## 10. Definition of MVP complete

The MVP is complete only when:

-   Camera preview works on a real Android phone.
-   Two-hand pinch interaction creates a frame.
-   The frame can be moved, resized, and rotated.
-   Releasing the gesture locks the frame.
-   At least four visual effects work inside the frame.
-   The effect mask aligns correctly with a rotated frame.
-   Touch fallback controls work.
-   No network is required for the core experience.
-   Basic performance and device tests are documented.
