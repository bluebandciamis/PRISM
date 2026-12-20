# PRISM --- Architecture

## 1. Architecture goals

-   Real-time camera preview with low perceived latency.
-   Independent hand-tracking and rendering pipelines.
-   Stable gesture interpretation despite noisy landmarks.
-   One canonical coordinate system for preview, gestures, and effects.
-   Effects composited only within a transformable frame.
-   YOLO can be added later without rewriting gesture control.

## 2. Logical components

### Camera layer

**Input:** CameraX stream.\
**Output:** preview surface plus timestamped analysis frames and
metadata.

Responsibilities: - Camera lifecycle and permission integration. -
Select front/rear camera. - Configure resolution and target rotation. -
Apply backpressure so old frames are dropped. - Supply frame timestamp,
dimensions, rotation, and mirroring metadata.

### Hand-tracking layer

**Input:** analysis frame.\
**Output:** zero, one, or two hand landmark sets with confidence and
timestamp.

MediaPipe Hand Landmarker provides 21 landmarks per hand. Wrap it in
`HandLandmarkerAdapter` so the rest of the app does not depend directly
on SDK classes.

### Gesture layer

**Input:** normalized hand landmarks.\
**Output:** semantic gesture events and interaction state.

Responsibilities: - Detect thumb-index pinch per hand. - Calculate pinch
point. - Detect open palm / fist using landmark geometry and
confidence. - Smooth coordinates. - Apply hysteresis and dwell. - Emit
typed events such as `FrameCreate`, `FrameUpdate`, `FrameCommit`,
`ShowEffectPicker`, and `FrameDismiss`.

### Frame layer

**Input:** semantic events.\
**Output:** immutable `VirtualFrame` state.

Suggested model:

``` kotlin
data class VirtualFrame(
    val centerX: Float,       // normalized [0, 1]
    val centerY: Float,       // normalized [0, 1]
    val width: Float,         // normalized to preview width
    val height: Float,        // normalized to preview height
    val rotationRadians: Float,
    val isVisible: Boolean,
    val isLocked: Boolean
)
```

The frame controller owns geometry constraints and updates. Keep
geometry functions pure so they can be unit tested.

### Rendering layer

**Input:** camera texture, `VirtualFrame`, selected `EffectType`.\
**Output:** composited camera view.

Responsibilities: - Draw camera texture. - Compute frame-local
coordinates. - Generate a rotated rectangular mask. - Apply selected
effect inside mask. - Draw frame border / handles / visual feedback. -
Expose render timing metrics.

### UI layer

Jetpack Compose owns: - Permission and onboarding screens. - Effect
picker. - Reset / camera switch / capture controls. - Debug telemetry in
development builds.

The high-frequency camera and shader rendering should not be driven by
frequent Compose recompositions. Pass stable state snapshots to the
renderer.

## 3. Data flow

``` text
CameraX
  ├── Preview surface ──────────────────────────────┐
  └── Analysis frame + metadata                     │
          │                                         │
          ▼                                         │
     MediaPipe Hand Landmarker                      │
          │                                         │
          ▼                                         │
     Landmark coordinate mapping                   │
          │                                         │
          ▼                                         │
     Gesture Interpreter                            │
          │                                         │
          ▼                                         │
     Gesture State Machine                          │
          │                                         │
          ▼                                         │
     Frame Controller                               │
          │                                         │
          └──────────────> VirtualFrame state       │
                                                    ▼
Effect selection ─────────────────────────> GPU Compositor
                                                    │
Camera texture ─────────────────────────────────────┤
                                                    ▼
                                            Final camera display
```

## 4. Gesture geometry

For left and right pinch points:

``` text
P1 = (x1, y1)
P2 = (x2, y2)

center = ((x1 + x2) / 2, (y1 + y2) / 2)
distance = sqrt((x2 - x1)^2 + (y2 - y1)^2)
angle = atan2(y2 - y1, x2 - x1)

frame.width = distance
frame.height = frame.width / aspectRatio
frame.rotation = angle
```

Use a stable hand ordering (for example, screen-left and screen-right
pinch points) to avoid sudden 180-degree flips when the detector changes
hand ordering. If hands cross, preserve identity where possible or
temporarily freeze rotation until tracking is stable.

For a later free-form frame, use four tracked corner points and a
homography. Do not include this complexity in the first MVP.

## 5. State machine

``` text
IDLE
  -> CREATING       both hands and both pinches stable

CREATING
  -> MANIPULATING   pinches remain active
  -> IDLE           pinches released before valid frame

MANIPULATING
  -> LOCKED         both pinches released
  -> TRACKING_LOST  landmark confidence lost temporarily

LOCKED
  -> MANIPULATING   both pinches reacquired
  -> EFFECT_PICKER  open-palm dwell
  -> IDLE           fist dwell

TRACKING_LOST
  -> MANIPULATING  tracking recovers within grace period
  -> LOCKED        grace period expires
```

The effect picker should not depend on a fragile one-frame gesture.
Require stable classification over a short dwell.

## 6. Rendering and frame mask

Represent the frame as a rotated rectangle. For each output pixel:

1.  Convert screen UV into frame-local UV using the inverse frame
    transform.
2.  Test whether local UV lies within the rectangle bounds.
3.  If outside, output the original camera pixel.
4.  If inside, sample the selected effect and blend according to effect
    opacity.

For an effect with alpha `a`:

``` text
output = mix(originalCameraPixel, effectPixel, a)
```

The border is rendered separately so it can remain crisp even when the
image inside is blurred.

## THANOS MODE integration

THANOS MODE is isolated under `prism/thanos/`. It uses the existing camera and
hand worker, `CoordinateMapper`, HUD, ModernGL compositor, and CPU fallback.
Its one gesture gate skips existing PRISM gesture dispatch while THANOS owns
input. Segmentation and dissolve resources remain asynchronous or snapshot-based,
and ESC resets active dissolve state.

Input remains focused-window only: `T`, `Esc`, `Space`, and `K`.

### Effect implementations

-   **Negative:** invert RGB values.
-   **Green vision:** compute luminance, map it to a green palette,
    optionally add noise/vignette.
-   **Frosted glass:** sample a pre-blurred camera texture, apply subtle
    tint and specular border.
-   **Cyber glitch:** time-varying UV displacement, RGB channel offsets,
    scanlines, and restrained noise.

Keep a common shader interface with uniforms for time, frame transform,
effect intensity, and frame bounds.

## 7. Coordinate system contract

Use normalized preview coordinates for gesture and frame state.

The coordinate mapper is responsible for: - Sensor orientation to
analysis orientation. - Analysis orientation to preview orientation. -
Front camera mirroring. - Center crop / fill scaling. - Aspect ratio
differences.

All modules must declare the coordinate space of their inputs and
outputs. Do not pass unlabelled raw pixel coordinates across module
boundaries.

## 8. Future YOLO extension

Add YOLO as an independent inference adapter:

``` text
Camera frame
   ├── Hand Landmarker -> Gesture -> Frame Controller
   └── YOLO Detector / Segmenter -> Object results
                                  │
                                  ▼
                         Object-aware effect policy
                                  │
                                  ▼
                            GPU Compositor
```

Possible later capabilities: - Highlight only the detected object inside
the frame. - Apply an effect only to a selected class. - Use
segmentation masks to isolate objects. - Track a selected object while
the frame follows or surrounds it.

Keep model loading, preprocessing, postprocessing, and runtime-specific
code behind an interface. Benchmark latency and memory on the target
phone before enabling YOLO continuously.

## 9. Key architectural decisions

  -----------------------------------------------------------------------
  Decision                Choice                  Reason
  ----------------------- ----------------------- -----------------------
  Platform                Native Android first    Direct camera and
                                                  rendering control

  Hand tracking           MediaPipe Hand          Provides landmarks
                          Landmarker              suited to pinch
                                                  geometry

  YOLO timing             Later extension         Not needed to
                                                  create/manipulate a
                                                  frame

  Frame shape             Rectangle, fixed aspect Stable two-point
                          ratio                   interaction

  Effects                 GPU shaders             Efficient per-pixel
                                                  real-time processing

  State                   Explicit state machine  Prevents gesture logic
                                                  from becoming fragile

  Coordinates             Central normalized      Prevents
                          preview space           preview/landmark drift
  -----------------------------------------------------------------------

## 10. Architecture validation checklist

-   [ ] Camera and analysis timestamps are preserved.
-   [ ] Camera image resources are always closed.
-   [ ] No inference runs on the UI thread.
-   [ ] Landmark coordinates align with preview.
-   [ ] Front-camera mirror is handled exactly once.
-   [ ] Hand ordering does not cause frame angle flips.
-   [ ] Frame mask rotates with frame geometry.
-   [ ] Effects do not leak outside the frame.
-   [ ] Stale inference results are discarded.
-   [ ] Renderer remains responsive when hand tracking drops frames.
-   [ ] YOLO can be disabled without affecting the MVP.
