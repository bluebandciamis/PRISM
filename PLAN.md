# PRISM --- Project Plan

**Tagline:** Shape Reality. Control Your Vision.\
**Project type:** Android-first, on-device, gesture-controlled visual
effects camera\
**Status:** Planning / MVP definition\
**Primary goal:** Let a user create and manipulate a virtual frame in a
live camera preview using hand gestures, then apply visual effects only
inside (or outside) that frame.

------------------------------------------------------------------------

## 1. Product vision

PRISM is a creative computer-vision experiment. It turns the phone
camera into a live visual canvas. The user uses both hands to create a
floating rectangular frame, resize it, move it, rotate it, and switch
visual effects without touching the screen.

The MVP should feel responsive and playful, not like a conventional
object-detection demo.

### Core experience

1.  Open the camera.
2.  Show a live preview.
3.  Show hand landmarks and gesture feedback while hands are visible.
4.  Pinch with both hands to create a virtual frame.
5.  Move hands to resize, reposition, and rotate the frame.
6.  Apply a selected effect to pixels inside the frame.
7.  Release or use a destroy gesture to dismiss the frame.

### Product principles

-   On-device processing; no cloud or account required.
-   Camera frames are not saved or uploaded by default.
-   Gestures should be forgiving and stable, not twitchy.
-   Visual effects must remain aligned with the camera preview.
-   Keep the first release small; add YOLO only after the gesture-frame
    pipeline works.

------------------------------------------------------------------------

## 2. MVP scope

### Must-have

-   Android camera preview.
-   Two-hand detection and 21-point hand landmarks.
-   Pinch detection for each hand.
-   Create a rectangular frame from two pinch points.
-   Frame translation, resizing, and rotation.
-   Frame visibility toggle / destroy gesture.
-   Four effects:
    -   Negative / invert
    -   Green monochrome
    -   Frosted blur
    -   Cyber glitch / RGB offset
-   Effect applies only inside the frame; outside remains the original
    camera image.
-   On-screen fallback controls for effect selection and reset.
-   Basic FPS / inference latency display for development.
-   Permission handling and graceful camera errors.

### Should-have

-   Hold-to-lock / release-to-unlock behavior.
-   Gesture smoothing and hysteresis.
-   Adjustable frame aspect ratio.
-   Snapshot export with the effect composited.
-   User-adjustable effect intensity.
-   A short onboarding overlay showing the gestures.

### Not in MVP

-   Multiple simultaneous frames.
-   Free-form polygon / arbitrary frame shape.
-   YOLO object detection or segmentation.
-   Object-aware masking.
-   Cloud inference, user accounts, social sharing.
-   iOS support.
-   Persistent video recording.

These are intentionally deferred so the first prototype can validate the
central interaction.

------------------------------------------------------------------------

## 3. Interaction design

### Gesture mapping

  -----------------------------------------------------------------------
  Gesture                 Meaning                 Expected behavior
  ----------------------- ----------------------- -----------------------
  Both hands visible;     Create / acquire frame  Create a frame between
  thumb-index pinch on                            the two pinch points
  each                                            

  Keep both pinches       Manipulate frame        Update center, width,
  active and move hands                           height, and angle

  Increase distance       Resize                  Increase frame width
  between pinch points                            

  Decrease distance       Resize                  Decrease frame width

  Rotate the line between Rotate                  Update frame angle
  pinch points                                    

  Release both pinches    Commit / hold           Freeze frame in place

  Open palm for a short   Show effect picker      Display effect
  dwell                                           selection UI

  Pinch one hand while    Select effect           Apply selected effect
  hovering an effect                              

  Closed fist for a short Dismiss                 Remove frame
  dwell                                           
  -----------------------------------------------------------------------

**MVP simplification:** two pinch points define the frame's horizontal
axis and width. Frame height is derived from a configurable aspect ratio
(default 16:9). This is more stable than trying to infer four corners
from two hands. A later version can use four fingertips or a free-form
quadrilateral.

### Coordinate model

Use normalized preview coordinates in the range `[0, 1]` after applying
camera rotation and mirroring consistently.

Let the two pinch points be `P1=(x1,y1)` and `P2=(x2,y2)`:

-   `center = (P1 + P2) / 2`
-   `width = distance(P1, P2)`
-   `angle = atan2(y2-y1, x2-x1)`
-   `height = width / aspectRatio`

Clamp the frame to safe preview bounds. Convert normalized coordinates
to render coordinates only at the rendering boundary.

### Gesture state machine

``` text
IDLE
  └─ both hands + stable pinches ─> CREATING

CREATING
  ├─ pinches remain active ─> MANIPULATING
  └─ pinches released ─> IDLE

MANIPULATING
  ├─ pinches remain active ─> MANIPULATING
  └─ pinches released ─> LOCKED

LOCKED
  ├─ both pinches reacquired ─> MANIPULATING
  ├─ open palm dwell ─> EFFECT_PICKER
  └─ fist dwell ─> IDLE

EFFECT_PICKER
  ├─ effect selected ─> LOCKED
  └─ timeout / cancel ─> LOCKED
```

Use temporal smoothing and hysteresis so the state does not flicker
around gesture thresholds. Require a short dwell (for example 150--250
ms) before entering a state. Tune these values on real devices.

------------------------------------------------------------------------

## 4. Technical stack

### Recommended MVP stack

  -----------------------------------------------------------------------
  Layer                   Technology              Responsibility
  ----------------------- ----------------------- -----------------------
  App                     Kotlin + Jetpack        Android app, controls,
                          Compose                 lifecycle

  Camera                  CameraX                 Preview and frame
                                                  analysis

  Hand tracking           MediaPipe Tasks Vision  21 landmarks per hand
                          --- Hand Landmarker     

  CV utilities            OpenCV (optional        Image operations /
                          initially)              debugging

  Rendering               OpenGL ES 3.0 or        Real-time effect
                          Android GPU shader      compositing
                          pipeline                

  Model extension         Ultralytics YOLO export Later object detection
                          to a mobile runtime     / segmentation

  Tests                   JUnit + instrumented    Geometry, state
                          tests                   machine, device
                                                  behavior
  -----------------------------------------------------------------------

**Why native Android first:** CameraX, camera frame lifecycle, GPU
rendering, and MediaPipe integration are easier to control directly than
through a cross-platform abstraction for this latency-sensitive
prototype. Flutter can be considered later if a cross-platform UI
becomes a priority.

### Model choice

-   Hand tracking: MediaPipe Hand Landmarker, not YOLO. It already
    provides hand landmarks suited to pinch geometry.
-   YOLO is an extension, not a dependency for the MVP.
-   Later object detection: a small YOLO model such as a nano-sized
    detector.
-   Later object-aware effects: YOLO segmentation model, exported to a
    supported Android runtime after verifying operator compatibility and
    latency.

Do not assume every Ultralytics export format or model version is
supported by every mobile runtime. Validate the exact exported artifact
on the target phone.

------------------------------------------------------------------------

## 5. System architecture

``` text
┌──────────────────────────── Android App ────────────────────────────┐
│                                                                     │
│  ┌──────────────┐       ┌──────────────────┐                        │
│  │ CameraX      │──────>│ Frame Coordinator│                        │
│  │ Preview      │       │ timestamps/format│                        │
│  └──────────────┘       └────────┬─────────┘                        │
│                                  │                                  │
│                    ┌─────────────▼────────────┐                     │
│                    │ Hand Tracking Adapter    │                     │
│                    │ MediaPipe Hand Landmarker│                     │
│                    └─────────────┬────────────┘                     │
│                                  │ landmarks                        │
│                    ┌─────────────▼────────────┐                     │
│                    │ Gesture Interpreter      │                     │
│                    │ pinch / palm / fist      │                     │
│                    └─────────────┬────────────┘                     │
│                                  │ events                           │
│                    ┌─────────────▼────────────┐                     │
│                    │ Interaction State        │                     │
│                    │ machine + smoothing      │                     │
│                    └─────────────┬────────────┘                     │
│                                  │ FrameState                       │
│  ┌────────────────┐   ┌─────────▼──────────┐                        │
│  │ Effect Controls│──>│ Frame Geometry     │                        │
│  │ Compose UI     │   │ center/size/angle  │                        │
│  └────────────────┘   └─────────┬──────────┘                        │
│                                  │                                  │
│                    ┌─────────────▼────────────┐                     │
│                    │ Visual Compositor        │                     │
│                    │ camera texture + mask    │                     │
│                    │ + selected shader       │                     │
│                    └─────────────┬────────────┘                     │
│                                  │                                  │
│                    ┌─────────────▼────────────┐                     │
│                    │ Display / Snapshot       │                     │
│                    └──────────────────────────┘                     │
│                                                                     │
│  Future extension: YOLO Detection / Segmentation ───────┐           │
│                                                         └─> Effects│
└─────────────────────────────────────────────────────────────────────┘
```

### Processing pipeline

1.  CameraX supplies frames with timestamps and image metadata.
2.  Frame coordinator handles rotation, mirroring, crop, and
    backpressure.
3.  MediaPipe processes selected frames asynchronously.
4.  Landmark coordinates are transformed into the same coordinate space
    as the preview.
5.  Gesture interpreter calculates pinch distance, palm/fist state, and
    confidence.
6.  State machine emits interaction events.
7.  Frame geometry updates with smoothing.
8.  GPU compositor renders the camera image and applies a shader inside
    the transformed frame mask.
9.  Compose UI draws controls and debug telemetry above the rendered
    surface.

### Critical coordinate alignment

Camera preview and analysis frames may differ in crop, rotation, and
mirroring. Implement one explicit `CoordinateMapper` and test it. Never
independently guess landmark-to-screen scaling in multiple modules.

For a rotated frame, the shader should transform each pixel into
frame-local coordinates. Apply the effect only when the local coordinate
lies within the frame bounds; otherwise output the original camera
pixel.

------------------------------------------------------------------------

## 6. Visual effect implementation

All effects should be selectable through an `EffectType` enum and
rendered by a shared compositor.

  -----------------------------------------------------------------------
  Effect                              Basic implementation
  ----------------------------------- -----------------------------------
  Negative                            `1.0 - rgb`

  Green vision                        Convert luminance to a green
                                      channel palette

  Frosted glass                       Sample a blurred camera texture;
                                      optionally add subtle tint and
                                      border

  Cyber glitch                        Offset red/blue channels and add
                                      time-based scanline displacement
  -----------------------------------------------------------------------

### Compositing logic

``` text
cameraPixel = sample(cameraTexture, uv)
localUV = inverse(frameTransform) * uv

if insideFrame(localUV):
    outputPixel = applySelectedEffect(cameraTexture, uv, localUV)
else:
    outputPixel = cameraPixel
```

For blur, use a separable blur or downsampled blur texture rather than
many expensive texture samples per pixel. Keep effect intensity
adjustable.

------------------------------------------------------------------------

## 7. Project structure

``` text
PRISM/
├── AGENTS.md
├── README.md
├── PLAN.md
├── ARCHITECTURE.md
├── LICENSE
├── .gitignore
│
├── docs/
│   ├── interaction-spec.md
│   ├── gesture-state-machine.md
│   ├── rendering-effects.md
│   ├── testing-plan.md
│   └── decisions/
│       ├── 0001-native-android.md
│       └── 0002-mediapipe-for-hands.md
│
├── app/
│   ├── build.gradle.kts
│   └── src/
│       ├── main/
│       │   ├── AndroidManifest.xml
│       │   ├── java/com/example/prism/
│       │   │   ├── MainActivity.kt
│       │   │   ├── PrismApplication.kt
│       │   │   │
│       │   │   ├── camera/
│       │   │   │   ├── CameraController.kt
│       │   │   │   ├── CameraAnalyzer.kt
│       │   │   │   └── FrameMetadata.kt
│       │   │   │
│       │   │   ├── handtracking/
│       │   │   │   ├── HandLandmarkerAdapter.kt
│       │   │   │   ├── HandLandmark.kt
│       │   │   │   └── HandTrackingResult.kt
│       │   │   │
│       │   │   ├── gesture/
│       │   │   │   ├── GestureInterpreter.kt
│       │   │   │   ├── GestureType.kt
│       │   │   │   ├── GestureSmoother.kt
│       │   │   │   └── InteractionStateMachine.kt
│       │   │   │
│       │   │   ├── frame/
│       │   │   │   ├── VirtualFrame.kt
│       │   │   │   ├── FrameController.kt
│       │   │   │   ├── FrameGeometry.kt
│       │   │   │   └── CoordinateMapper.kt
│       │   │   │
│       │   │   ├── rendering/
│       │   │   │   ├── PrismRenderer.kt
│       │   │   │   ├── CameraTexture.kt
│       │   │   │   ├── FrameMask.kt
│       │   │   │   ├── ShaderManager.kt
│       │   │   │   └── effects/
│       │   │   │       ├── negative.frag
│       │   │   │       ├── green_vision.frag
│       │   │   │       ├── frosted_glass.frag
│       │   │   │       └── cyber_glitch.frag
│       │   │   │
│       │   │   ├── ui/
│       │   │   │   ├── camera/
│       │   │   │   │   └── CameraScreen.kt
│       │   │   │   ├── components/
│       │   │   │   │   ├── EffectPicker.kt
│       │   │   │   │   ├── GestureHint.kt
│       │   │   │   │   └── DebugPanel.kt
│       │   │   │   └── theme/
│       │   │   │
│       │   │   ├── domain/
│       │   │   │   ├── EffectType.kt
│       │   │   │   └── PrismSession.kt
│       │   │   │
│       │   │   └── util/
│       │   │       ├── PerformanceMonitor.kt
│       │   │       └── Logger.kt
│       │   │
│       │   ├── assets/
│       │   │   └── hand_landmarker.task
│       │   └── res/
│       ├── test/
│       │   └── java/com/example/prism/
│       │       ├── FrameGeometryTest.kt
│       │       ├── GestureInterpreterTest.kt
│       │       └── InteractionStateMachineTest.kt
│       └── androidTest/
│           └── java/com/example/prism/
│               └── CameraPipelineTest.kt
│
└── future-yolo/
    ├── README.md
    ├── dataset/
    │   └── .gitkeep
    ├── training/
    │   ├── train.py
    │   └── evaluate.py
    ├── export/
    │   └── export_model.py
    └── models/
        └── .gitkeep
```

```
atau gunakan
PRISM/
├── PLAN.md
├── AGENTS.md
├── ARCHITECTURE.md
├── README.md
├── requirements.txt
├── .gitignore
│
├── assets/
│   ├── shaders/
│   ├── icons/
│   └── effects/
│
├── src/
│   ├── main.py
│   ├── camera/
│   │   └── webcam.py
│   ├── vision/
│   │   ├── hand_tracker.py
│   │   └── gesture_recognition.py
│   ├── core/
│   │   ├── frame_controller.py
│   │   └── coordinate_mapper.py
│   ├── effects/
│   │   ├── effect_engine.py
│   │   ├── negative.py
│   │   ├── night_vision.py
│   │   ├── frosted_glass.py
│   │   └── glitch.py
│   ├── yolo/
│   │   └── object_detector.py
│   └── ui/
│       └── overlay.py
│
├── tests/
└── experiments/
```

Package names, SDK versions, and dependency versions should be selected
and pinned when the Android project is initialized. Do not commit
private datasets or large model files unless the repository
intentionally uses Git LFS.

------------------------------------------------------------------------

## 8. Milestones and acceptance criteria

### Milestone 0 --- App boots

-   Android project builds.
-   Camera permission is requested correctly.
-   Camera preview opens and closes with lifecycle events.
-   No camera resource leak after leaving the screen.

### Milestone 1 --- Hand landmarks

-   Detect up to two hands.
-   Draw 21 landmarks per detected hand in a debug overlay.
-   Correctly account for preview rotation and front-camera mirroring.
-   Show tracking loss gracefully.

### Milestone 2 --- Stable frame

-   Two pinch points create one rectangle.
-   Width follows hand separation.
-   Center follows the midpoint.
-   Rotation follows the line between pinch points.
-   Frame does not jump dramatically when landmarks jitter.
-   Releasing both pinches locks the frame.

### Milestone 3 --- Effects

-   Negative, green vision, blur, and cyber glitch work inside the
    frame.
-   Outside pixels remain unchanged.
-   Rotated frame mask aligns with the camera preview.
-   Effect picker can change the active effect.

### Milestone 4 --- Usability and performance

-   Gesture hints explain controls.
-   Manual controls remain available as fallback.
-   FPS and processing latency are measurable.
-   No unbounded frame queue; discard stale frames when inference is
    busy.
-   Test in bright, dim, and mixed lighting.

### Suggested initial performance targets

These are engineering goals, not guarantees:

-   Gesture-to-render response: target under 100 ms.
-   Stable preview: target 24--30 FPS on the chosen test device.
-   Hand tracking: process at a controlled rate if full camera FPS is
    too expensive.
-   No network required for core interaction.
-   No crashes during a 5-minute continuous test.

------------------------------------------------------------------------

## 9. Testing plan

### Unit tests

-   Distance and angle calculations.
-   Frame center, width, height, and rotation.
-   Normalized-to-preview coordinate mapping.
-   Gesture threshold and hysteresis.
-   State-machine transitions.
-   Frame clipping and aspect-ratio constraints.

### Device tests

-   Front and rear camera.
-   Portrait and landscape.
-   One hand, two hands, partial occlusion.
-   Bright and low light.
-   Different hand sizes and distances from camera.
-   Fast movement and temporary tracking loss.
-   Thermal throttling during longer sessions.

### Visual correctness

-   Compare the frame border to the effect mask.
-   Check for mirrored-coordinate errors.
-   Verify that rotated frames do not produce rectangular, unrotated
    masks.
-   Verify blur does not bleed outside the frame.

------------------------------------------------------------------------

## 10. Risks and mitigations

  -----------------------------------------------------------------------
  Risk                                Mitigation
  ----------------------------------- -----------------------------------
  Landmark jitter                     EMA / One Euro filter, hysteresis,
                                      dwell

  Hands leave camera view             Freeze last valid frame briefly,
                                      then show tracking-lost hint

  Preview and analysis mismatch       Central CoordinateMapper and
                                      calibration tests

  GPU overload                        Downsample blur, simplify shaders,
                                      profile on device

  Camera frame backlog                Use latest-frame backpressure
                                      strategy

  Gesture false positives             Confidence thresholds and temporal
                                      confirmation

  Device compatibility                Test the exact phone early; keep
                                      fallback controls

  YOLO integration delays MVP         Keep YOLO in a separate future
                                      module
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 11. Privacy and permissions

-   Request camera permission only when entering the camera experience.
-   Process frames locally.
-   Do not save or upload frames by default.
-   If snapshot export is added, make it explicit and user initiated.
-   Do not retain hand landmarks beyond the active session unless
    required.
-   Include a clear camera-active indicator.

------------------------------------------------------------------------

## 12. First implementation sequence

1.  Create a native Android Kotlin project with Jetpack Compose.
2.  Add CameraX preview and lifecycle handling.
3.  Add MediaPipe Hand Landmarker and draw landmark debug points.
4.  Implement `CoordinateMapper`.
5.  Implement pinch detection and unit tests.
6.  Implement the gesture state machine.
7.  Render a simple rectangle from two pinch points.
8.  Add translation, resizing, and rotation.
9.  Add the first negative shader.
10. Add green, blur, and cyber glitch effects.
11. Add effect picker and onboarding.
12. Profile on the actual target phone.
13. Only then prototype YOLO detection/segmentation as an optional
    effect source.

**Definition of done for the first MVP:** A user can open the phone
camera, create a rectangle by pinching with both hands, manipulate it in
real time, and switch at least four effects that remain confined to the
rotated frame.
