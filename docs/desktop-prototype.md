# PRISM Desktop Webcam Prototype

Experimental desktop prototype for PRISM — real-time hand-gesture virtual frame manipulation and GPU shader effects on a live webcam feed.

> This prototype intentionally runs on desktop Python (Windows) without creating an Android app yet.

## Stack

- **Python 3.12** inside local `.venv`
- **OpenCV (`opencv-python` / `opencv-contrib-python`)** — threaded latest-frame webcam capture, CPU fallback effects, HUD drawing
- **MediaPipe** — 21-point two-hand landmark tracking (auto-supports both `mp.solutions.hands` and `mp.tasks.vision.HandLandmarker`)
- **NumPy** — geometry math, mask rasterization, vectorized fallbacks
- **Pygame-CE + ModernGL (OpenGL 3.3 Core)** — real-time GPU shader compositor (with automatic OpenCV CPU fallback)
- **Optional: Ultralytics YOLO** — modular background object detector for object-aware effect masking

## Installation

> **Windows ACL note on this machine:** `D:\ini file antigravity\Projek ComVis` currently grants `BUILTIN\Users` `RX,W` (no rename/delete), which breaks package installers inside `.venv` on `D:`. The working virtual environment is installed at `%LOCALAPPDATA%\prism-venv` (using `uv` hardlinks from the local cache).

```powershell
# Using uv (verified on this machine)
uv venv "$env:LOCALAPPDATA\prism-venv" --python 3.12
uv pip install --python "$env:LOCALAPPDATA\prism-venv\Scripts\python.exe" -r requirements.txt
```

### Optional YOLO Experiment (Phase 6)

Core PRISM features work without YOLO. To enable object-aware effects (`OBJ+FRAME`, `OBJ ONLY`, `BG ONLY`):

```powershell
uv pip install --python "$env:LOCALAPPDATA\prism-venv\Scripts\python.exe" ultralytics
```

Then run `main.py` and press **`Y`** (or start with `--yolo`). If `ultralytics` or model weights are unavailable, PRISM safely disables YOLO and logs a status notice without affecting the camera, gestures, or shaders.

### MediaPipe Model Note

When using newer MediaPipe (`1.5.0`) where the legacy `mp.solutions` module is removed, `HandTrackerAdapter` automatically uses the Tasks Vision `HandLandmarker` API and downloads `models/hand_landmarker.task` from Google's official MediaPipe model bucket on first run (already downloaded in this workspace). If offline, place `hand_landmarker.task` inside `models/`.

## Running PRISM

```powershell
$py = "$env:LOCALAPPDATA\prism-venv\Scripts\python.exe"

# Normal webcam mode (GPU ModernGL shaders)
& $py main.py

# Choose a different webcam index or resolution
& $py main.py --camera 1 --width 1280 --height 720

# Force OpenCV CPU fallback renderer
& $py main.py --cpu

# Run explicit synthetic demo feed (when no webcam is available)
& $py main.py --demo

# Enable YOLO on startup
& $py main.py --yolo

# Automated smoke test (render N frames then exit cleanly)
& $py main.py --demo --max-frames 30
```

## Gesture Controls

| Gesture | Action |
| --- | --- |
| Both hands visible + thumb-index pinch (hold ~140 ms) | Create virtual frame |
| Keep both pinches active & move/separate/tilt hands | Reposition, resize, and rotate frame |
| Release both pinches (both hands visible) | Lock frame in place |
| Reacquire both pinches | Resume manipulating locked frame |
| Open palm dwell (~450 ms) while locked | Open on-screen effect picker |
| Single pinch over an effect card | Select effect |
| Closed fist dwell (~600 ms) while locked | Dismiss frame |

## Keyboard & Mouse Fallback

| Input | Action |
| --- | --- |
| `Space` | Toggle centered frame (create/lock or dismiss) |
| `C` / `Backspace` / `Delete` | Dismiss frame |
| `1` – `8` | Select visual effect directly |
| `[` / `]` | Cycle previous / next visual effect |
| `W` `A` `S` `D` or Arrow keys | Move frame |
| `Q` / `E` | Rotate frame counter-clockwise / clockwise |
| `+` / `-` | Scale frame up / down |
| `,` / `.` | Decrease / increase effect intensity |
| `M` | Cycle mask mode (`INSIDE` → `OUTSIDE` → `OBJ+FRAME` → `OBJ ONLY` → `BG ONLY`) |
| `V` | Cycle frame aspect ratio (`16:9` → `4:3` → `1:1` → `9:16` → `21:9`) |
| `Enter` / `F12` | Save explicit PNG snapshot (frame + active effect) to `captures/` |
| `G` / `/` | Toggle gesture & controls guide overlay |
| `L` | Toggle 21-point hand landmark debug overlay |
| `Y` | Toggle optional YOLO object detection |
| `O` | Cycle YOLO class filter (`ALL` / detected classes) |
| `F` | Flip horizontal mirror |
| `H` | Toggle HUD visibility |
| `P` | Pause / resume tracking (live preview stays active) |
| `R` | Reset frame & settings |
| `Esc` / `X` | Safe clean exit |
| Left-drag | Create / move frame (or click picker card) |
| Right-drag | Rotate frame |
| Scroll wheel | Scale frame |

## Visual Effects (8 Shaders)

1. **Negative / Invert** — High-contrast RGB inversion.
2. **Green Night Vision** — Luminance-mapped phosphor green with scanlines, film grain, and vignette.
3. **Frosted Glass** — Quarter-res multi-pass separable Gaussian blur with cool ice tint and animated diagonal sheen.
4. **Cyberpunk Glitch** — Time-based horizontal slice displacement, RGB channel shift, scanlines, and flash bands.
5. **RGB Split** — Pulsing radial chromatic aberration relative to frame center.
6. **Pixelation** — Cyber mosaic quantization with subtle cell seams.
7. **Wireframe** — Sobel edge detection rendered as animated cyan/magenta neon edges over dark matte backing.
8. **Liquid Distortion** — Animated sinusoidal domain warp with iridescent cyan/violet sheen.

## Architecture Overview

- `prism/config.py` — Thresholds, `EffectType`, `MaskMode`, `InteractionState`, `AppConfig`.
- `prism/coordinates.py` — Single `CoordinateMapper` for preview/sensor/pixel/GL-UV conversions.
- `prism/camera.py` — Threaded latest-frame `CameraEngine` with DSHOW/MSMF fallback & explicit `--demo` feed.
- `prism/hand_tracking.py` — `HandTrackerAdapter` wrapping MediaPipe Solutions + Tasks Vision.
- `prism/gestures.py` — Scale-invariant `GestureInterpreter` (hysteresis + slot identity) & `InteractionStateMachine`.
- `prism/frame.py` — Immutable `VirtualFrame`, rotated SDF mask math, EMA smoothing, `FrameController`.
- `prism/object_detection.py` — Optional async `YoloDetectorAdapter` & `combine_masks` policy.
- `prism/shaders.py` — GLSL 330 core blur & composite shaders.
- `prism/effects_cpu.py` — Pure NumPy/OpenCV reference effects & compositor.
- `prism/renderer.py` — `ModernGLRenderer` (primary) & `OpenCvFallbackRenderer`.
- `prism/hud.py` — Minimalist cyberpunk-inspired translucent RGBA HUD overlay.
- `prism/app.py` — Main event loop, async hand worker, keyboard/mouse controls, safe shutdown.

## Running Unit Tests

```powershell
& "$env:LOCALAPPDATA\prism-venv\Scripts\python.exe" -m pytest -v
```

## Measured Verification Results (This Machine)

- **Hardware**: Windows 11 (10.0.26200), 16 logical CPU cores, NVIDIA GeForce RTX 2050, Python 3.12.10.
- **Unit tests**: `20 passed in 0.34s` (coordinate mirroring, rotated frame geometry & mask containment, pinch hysteresis, hand-swap identity stability, state machine lifecycle, all 8 CPU effects, inside/outside invert, YOLO fallback & mask policies).
- **Live webcam (`CameraEngine`)**: Opened successfully on index `0` via DirectShow at `1280×720` (`~7.9 FPS` steady state in current lighting/driver conditions, even with `MJPG` requested; try `--width 640 --height 480` if higher webcam FPS is needed).
- **Hand tracking (`MediaPipe Tasks 1.5.0`)**: `hand_landmarker.task` downloaded and initialized with XNNPACK delegate; `21.4 ms` avg inference (`14.6 ms` min, `62.4 ms` max) on a real webcam frame.
- **GPU shaders (`ModernGL` on RTX 2050)**: All 8 GLSL 330 effects and all 5 mask modes rendered with `GL_NO_ERROR` at `10.4–15.1 ms/frame` (measured synchronously with `ctx.finish()` + full texture uploads).
- **Fallbacks**: Both `--cpu` (`OpenCV CPU Fallback`) and `--yolo` (graceful disable when `ultralytics` is not installed) ran and exited cleanly with code `0`.
- **Not yet tested interactively**: Live human two-hand gesture manipulation in front of the webcam and real `ultralytics` YOLO model inference (since `ultralytics` / PyTorch was intentionally not installed to keep dependencies lean and preserve free disk space on `C:`).

