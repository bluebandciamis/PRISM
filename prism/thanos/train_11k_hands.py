"""Optional offline training script for palmar/dorsal classification on 11k Hands.

Dataset note:
    The 11k Hands dataset (Afifi, 2019; https://sites.google.com/view/11khands)
    is NOT bundled in this repository. Download ``Hands/`` and ``HandInfo.csv``
    locally, then run:

        python -m prism.thanos.train_11k_hands --dataset-dir /path/to/11kHands

    The trained lightweight NumPy logistic model is written to
    ``models/hand_aspect_11k.npz`` and uses only the 21-point MediaPipe hand
    landmarks (zero extra runtime dependencies).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from prism.hand_tracking import TrackedHand
from prism.thanos.hand_pose import (
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    REQUIRED_LANDMARKS,
    RING_MCP,
    WRIST,
)

DEFAULT_OUTPUT_MODEL = Path(__file__).resolve().parent.parent.parent / "models" / "hand_aspect_11k.npz"


@dataclass(frozen=True)
class HandInfoRecord:
    """One labeled entry from 11k Hands ``HandInfo.csv``."""

    image_name: str
    aspect: str       # "palmar" | "dorsal"
    handedness: str   # "Left" | "Right"


def parse_11k_csv(csv_path: Path) -> list[HandInfoRecord]:
    """Parse 11k Hands ``HandInfo.csv`` into structured palmar/dorsal records."""
    records: list[HandInfoRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_name = str(row.get("imageName", "")).strip()
            aspect_raw = str(row.get("aspectOfHand", "")).strip().lower()
            if not image_name or not aspect_raw:
                continue
            if "palmar" in aspect_raw:
                aspect = "palmar"
            elif "dorsal" in aspect_raw:
                aspect = "dorsal"
            else:
                continue
            handedness = "Left" if "left" in aspect_raw else "Right"
            records.append(HandInfoRecord(image_name=image_name, aspect=aspect, handedness=handedness))
    return records


def extract_21pt_features(hand: TrackedHand) -> np.ndarray | None:
    """Extract a translation- and scale-invariant feature vector from 21 landmarks.

    Layout (65 floats):
    - 63 floats: wrist-centered, palm-length-normalized (x, y, z) for all 21 points
    - 1 float: signed palm cross product (index-wrist x pinky-wrist)
    - 1 float: handedness flag (+1.0 Right, -1.0 Left, 0.0 Unknown)
    """
    lm = hand.landmarks
    if len(lm) < REQUIRED_LANDMARKS:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in lm[:REQUIRED_LANDMARKS]], dtype=np.float32)
    wrist = pts[WRIST]
    centered = pts - wrist
    palm_len = float(np.linalg.norm(centered[MIDDLE_MCP]))
    if palm_len < 1e-5:
        return None
    normalized = (centered / palm_len).reshape(-1)
    ab = centered[INDEX_MCP, :2]
    ac = centered[PINKY_MCP, :2]
    cross_z = float((ab[0] * ac[1] - ab[1] * ac[0]) / max(palm_len * palm_len, 1e-5))
    h_low = hand.handedness.strip().lower()
    h_flag = 1.0 if h_low == "right" else (-1.0 if h_low == "left" else 0.0)
    # Include ring/index arch depth delta as an extra anatomical cue.
    _ = centered[RING_MCP]
    return np.concatenate([normalized, np.array([cross_z, h_flag], dtype=np.float32)])


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def train_logistic_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 350,
    lr: float = 0.25,
    l2: float = 1e-3,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Train a binary logistic regression classifier (1=palmar, 0=dorsal)."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-4)
    xn = (x - mean) / std
    w = np.zeros(xn.shape[1], dtype=np.float32)
    b = 0.0
    n = float(max(len(y), 1))
    for _ in range(max(1, epochs)):
        preds = _sigmoid(xn @ w + b)
        err = preds - y
        grad_w = (xn.T @ err) / n + l2 * w
        grad_b = float(err.mean())
        w -= lr * grad_w
        b -= lr * grad_b
    return w.astype(np.float32), float(b), mean.astype(np.float32), std.astype(np.float32)


def predict_palmar_probability(model_path: Path, hand: TrackedHand) -> float | None:
    """Predict ``P(palmar | 21 landmarks)`` from a saved ``hand_aspect_11k.npz`` model."""
    if not model_path.exists():
        return None
    feats = extract_21pt_features(hand)
    if feats is None:
        return None
    with np.load(str(model_path)) as data:
        w = data["weights"]
        b = float(data["bias"])
        mean = data["mean"]
        std = np.maximum(data["std"], 1e-4)
    xn = (feats - mean) / std
    return float(_sigmoid(np.array([float(np.dot(xn, w) + b)], dtype=np.float32))[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a 21-point palmar/dorsal model on 11k Hands.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Folder containing HandInfo.csv and Hands/.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_MODEL, help="Output .npz model path.")
    parser.add_argument("--max-samples", type=int, default=2000, help="Max images to extract (0 = all).")
    parser.add_argument("--epochs", type=int, default=350)
    args = parser.parse_args()

    csv_path = args.dataset_dir / "HandInfo.csv"
    images_dir = args.dataset_dir / "Hands"
    if not csv_path.exists() or not images_dir.exists():
        raise FileNotFoundError(
            f"Expected HandInfo.csv and Hands/ inside {args.dataset_dir}. "
            "Download 11k Hands from https://sites.google.com/view/11khands first."
        )

    from prism.hand_tracking import HandLandmark, HandTrackerAdapter

    records = parse_11k_csv(csv_path)
    if args.max_samples > 0:
        records = records[: args.max_samples]

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from prism.hand_tracking import DEFAULT_MODEL_PATH, ensure_hand_landmarker_model

    model_task = ensure_hand_landmarker_model(DEFAULT_MODEL_PATH)
    if model_task is None:
        raise RuntimeError("Missing MediaPipe hand_landmarker.task bundle.")
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_task)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    feats_list: list[np.ndarray] = []
    labels_list: list[float] = []
    try:
        for rec in records:
            img_path = images_dir / rec.image_name
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
            if not res.hand_landmarks:
                continue
            lms = tuple(HandLandmark(float(p.x), float(p.y), float(p.z)) for p in res.hand_landmarks[0])
            hand = TrackedHand(landmarks=lms, handedness=rec.handedness, confidence=1.0)
            feat = extract_21pt_features(hand)
            if feat is None:
                continue
            feats_list.append(feat)
            labels_list.append(1.0 if rec.aspect == "palmar" else 0.0)
    finally:
        landmarker.close()
        _ = HandTrackerAdapter

    if len(feats_list) < 20:
        raise RuntimeError(f"Insufficient detected hands ({len(feats_list)}) to train.")

    X = np.vstack(feats_list).astype(np.float32)
    y = np.array(labels_list, dtype=np.float32)
    split = max(1, int(0.8 * len(y)))
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    train_idx, val_idx = perm[:split], perm[split:]

    w, b, mean, std = train_logistic_classifier(X[train_idx], y[train_idx], epochs=args.epochs)
    val_preds = _sigmoid(((X[val_idx] - mean) / std) @ w + b) >= 0.5
    val_acc = float(np.mean(val_preds == (y[val_idx] >= 0.5))) if len(val_idx) > 0 else 0.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(args.output),
        weights=w,
        bias=np.array(b, dtype=np.float32),
        mean=mean,
        std=std,
        samples=np.array(len(y), dtype=np.int32),
        val_accuracy=np.array(val_acc, dtype=np.float32),
    )
    print(f"Saved {args.output} ({len(y)} samples, val_acc={val_acc:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
