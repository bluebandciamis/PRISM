"""Generate THANOS gauntlet placeholder and anchor metadata."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
ASSETS = ROOT / "assets" / "thanos"
REFERENCE = ASSETS / "gauntlet_reference.jpg"
OVERLAY = ASSETS / "gauntlet_overlay.png"
ANCHORS = ASSETS / "gauntlet_anchors.json"


def remove_white_background(reference: np.ndarray) -> np.ndarray:
    h, w = reference.shape[:2]
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    white = ((gray >= 238).astype(np.uint8) * 255)
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(white, mask, (0, 0), 0)
    cv2.floodFill(white, mask, (w - 1, h - 1), 0)
    alpha = np.where(white == 255, 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.2)
    rgb = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
    return np.dstack((rgb, alpha))


def build_placeholder(width: int = 360, height: int = 520) -> np.ndarray:
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    gold = (220, 172, 55, 255)
    dark_gold = (150, 105, 35, 255)
    cv2.ellipse(canvas, (180, 410), (115, 92), 0, 0, 360, gold, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (180, 410), (92, 70), 0, 0, 360, dark_gold, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (92, 280), (268, 390), gold, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (105, 292), (255, 378), dark_gold, 5, cv2.LINE_AA)
    cv2.putText(canvas, "THANOS", (122, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 230, 120, 255), 2, cv2.LINE_AA)
    stones = (
        ((145, 305), (70, 180, 255)),
        ((180, 305), (255, 220, 80)),
        ((215, 305), (255, 70, 80)),
        ((145, 345), (190, 80, 255)),
        ((180, 345), (70, 255, 150)),
        ((215, 345), (255, 155, 70)),
    )
    for center, color in stones:
        cv2.circle(canvas, center, 14, (*color, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, center, 7, (255, 255, 255, 255), -1, cv2.LINE_AA)
    return canvas


def build() -> tuple[bool, dict[str, object]]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    real_asset = REFERENCE.exists()
    if real_asset:
        reference = cv2.imread(str(REFERENCE), cv2.IMREAD_COLOR)
        overlay = remove_white_background(reference)
    else:
        overlay = build_placeholder()
    h, w = overlay.shape[:2]
    anchors = {
        "image_width": w,
        "image_height": h,
        "wrist": [180, 430],
        "index_mcp": [142, 210],
        "middle_mcp": [162, 110],
        "ring_mcp": [210, 110],
        "pinky_mcp": [228, 210],
        "stone_centers": {
            "Space": [145, 305],
            "Mind": [180, 305],
            "Reality": [215, 305],
            "Power": [145, 345],
            "Time": [180, 345],
            "Soul": [215, 345],
        },
        "placeholder": not real_asset,
    }
    cv2.imwrite(str(OVERLAY), cv2.cvtColor(overlay, cv2.COLOR_RGBA2BGRA))
    ANCHORS.write_text(json.dumps(anchors, indent=2), encoding="utf-8")
    return real_asset, anchors


if __name__ == "__main__":
    real_asset, _ = build()
    print("Using real gauntlet reference" if real_asset else "Using procedural gauntlet placeholder")
