"""2D gauntlet overlay mapping and procedural asset renderer."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from prism.coordinates import CoordinateMapper
from prism.hand_tracking import TrackedHand

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17


class GauntletOverlay:
    def __init__(self, assets_dir: Path | None = None) -> None:
        root = Path(__file__).resolve().parent.parent.parent
        self.assets_dir = assets_dir or (root / "assets" / "thanos")
        self.overlay_path = self.assets_dir / "gauntlet_overlay.png"
        self.anchor_path = self.assets_dir / "gauntlet_anchors.json"
        self.overlay_bgra = None
        self.anchors: dict[str, object] = {}
        self._load()

    def _load(self) -> None:
        if self.overlay_path.exists():
            self.overlay_bgra = cv2.imread(str(self.overlay_path), cv2.IMREAD_UNCHANGED)
        if self.anchor_path.exists():
            self.anchors = json.loads(self.anchor_path.read_text(encoding="utf-8"))

    def render(
        self,
        hud_rgba: np.ndarray,
        hand: TrackedHand | None,
        mapper: CoordinateMapper,
        time_s: float,
        fade: float = 1.0,
    ) -> np.ndarray:
        if hand is None or self.overlay_bgra is None or not self.anchors:
            return hud_rgba
        lm = hand.landmarks
        if len(lm) < 18:
            return hud_rgba

        names = ("wrist", "index_mcp", "middle_mcp", "ring_mcp", "pinky_mcp")
        indices = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
        source = np.array(
            [[float(self.anchors[name][0]), float(self.anchors[name][1])] for name in names],
            dtype=np.float32,
        )
        target = np.array(
            [mapper.preview_to_pixel(lm[index].x, lm[index].y) for index in indices],
            dtype=np.float32,
        )
        matrix, _ = cv2.findHomography(source, target, method=cv2.RANSAC)
        if matrix is None:
            matrix = cv2.getAffineTransform(source[:3], target[:3])
            warped = cv2.warpAffine(
                self.overlay_bgra,
                matrix,
                (hud_rgba.shape[1], hud_rgba.shape[0]),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
        else:
            warped = cv2.warpPerspective(
                self.overlay_bgra,
                matrix,
                (hud_rgba.shape[1], hud_rgba.shape[0]),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
        if hand.handedness.lower() == "left":
            warped = cv2.flip(warped, 1)

        out = hud_rgba.copy()
        alpha = warped[:, :, 3:4].astype(np.float32) / 255.0
        alpha *= float(max(0.0, min(1.0, fade)))
        overlay_rgb = warped[:, :, :3].astype(np.float32)
        out_rgb = out[:, :, :3].astype(np.float32)
        out[:, :, :3] = np.clip(out_rgb * (1.0 - alpha) + overlay_rgb * alpha, 0, 255).astype(np.uint8)
        out[:, :, 3] = np.maximum(out[:, :, 3], (alpha[:, :, 0] * 255).astype(np.uint8))

        stone_names = ("Space", "Mind", "Reality", "Power", "Time", "Soul")
        stone_colors = (
            (70, 180, 255),
            (255, 220, 80),
            (255, 70, 80),
            (190, 80, 255),
            (70, 255, 150),
            (255, 155, 70),
        )
        for index, name in enumerate(stone_names):
            point = self.anchors.get("stone_centers", {}).get(name)
            if not isinstance(point, list):
                continue
            src = np.array([[[point[0], point[1]]]], dtype=np.float32)
            dst = cv2.perspectiveTransform(src, matrix)[0][0]
            px = int(round(dst[0]))
            py = int(round(dst[1]))
            if hand.handedness.lower() == "left":
                px = out.shape[1] - px
            pulse = 0.65 + 0.35 * math.sin(time_s * 3.0 + index)
            radius = int(round(7 + 4 * pulse))
            color = stone_colors[index]
            cv2.circle(out, (px, py), radius * 2, (*color, int(55 * pulse)), -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), radius, (*color, 235), -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), max(2, radius // 3), (255, 255, 255, 255), -1, cv2.LINE_AA)
        return out
