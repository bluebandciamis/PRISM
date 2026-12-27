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

The gauntlet is now rendered as a **real-time 3D PBR model via ModernGL**
(`assets/thanos/model/gauntlet_model.npz` + 1024px albedo/metallic/roughness/AO
textures), converted offline from `GauntletModel.usdz` in
[`coledennis/VisionOS-2-Hand-Tracked-Gauntlet`](https://github.com/coledennis/VisionOS-2-Hand-Tracked-Gauntlet)
(note: no `LICENSE` file was present in that upstream repository; verify
redistribution rights before public release). All 6 Infinity Stones (Time, Mind,
Power, Space, Reality, Soul) render with animated emissive glow that flares
during `CHARGE` and `DISSOLVE`. Running with `--force-cpu` or without the 3D
model automatically falls back to the 2D `GauntletOverlay`.

Hand tracking in THANOS MODE uses all **21 MediaPipe landmarks**:
- `prism/thanos/hand_pose.py`: 3D orthonormal palm basis, finger curl ratios,
  Left/Right handedness mirroring, and exponential pose smoothing.
- `prism/thanos/hand_authentication.py`: 21-point requirement and multi-point
  palm stability (optional learned palmar/dorsal classifier hook).
- `prism/thanos/snap_detector.py`: 21-point snap gesture with ring/pinky curl
  context.

### Optional 11k Hands Training (Offline)

The **11k Hands** dataset (`HandInfo.csv` + `Hands/`) is not bundled in this
repository. To optionally train a lightweight 21-point palmar/dorsal classifier
to augment `HandAuthenticator`:

```bash
python -m prism.thanos.train_11k_hands --dataset-dir /path/to/11kHands
```

This writes `models/hand_aspect_11k.npz` (pure NumPy logistic regression over
normalized 21-point MediaPipe landmarks). When absent, THANOS MODE uses the
geometric 21-point palm check. Segmentation uses
`models/selfie_segmenter.tflite`; missing or unreliable masks leave the frame
untouched.

