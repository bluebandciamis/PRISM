"""3D hand pose estimation from all 21 MediaPipe landmarks for THANOS MODE."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from prism.hand_tracking import TrackedHand

# Complete 21-point MediaPipe hand landmark indices.
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

FINGER_CHAINS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
}

REQUIRED_LANDMARKS = 21


def _safe_normalize(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return fallback.copy()
    return (vec / norm).astype(np.float32)


def _preview_to_iso(x: float, y: float, z: float, aspect: float) -> np.ndarray:
    """Convert normalized preview landmark to isotropic OpenGL view space.

    With an orthographic projection ``ortho(-aspect, aspect, -1, 1, -10, 10)``,
    points in this space align pixel-perfectly with the displayed camera frame
    while preserving uniform scaling across X, Y, and Z.
    """
    return np.array(
        [
            (float(x) - 0.5) * 2.0 * aspect,
            (0.5 - float(y)) * 2.0,
            -float(z) * 2.0 * aspect,
        ],
        dtype=np.float32,
    )


def compute_finger_curls(hand: TrackedHand) -> dict[str, float]:
    """Compute normalized curl ratios ``[0.0=extended, 1.0=curled]`` for all 5 fingers.

    Uses all 21 landmarks (MCP/PIP/DIP/TIP chains relative to wrist).
    """
    lm = hand.landmarks
    if len(lm) < REQUIRED_LANDMARKS:
        return {name: 0.0 for name in FINGER_CHAINS}

    def dist3(a: int, b: int) -> float:
        dx = lm[a].x - lm[b].x
        dy = lm[a].y - lm[b].y
        dz = lm[a].z - lm[b].z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    curls: dict[str, float] = {}
    for name, (mcp, pip, dip, tip) in FINGER_CHAINS.items():
        if name == "thumb":
            # Thumb curl compares tip-to-pinky-MCP vs MCP-to-pinky-MCP span.
            span = max(dist3(THUMB_MCP, PINKY_MCP), 1e-4)
            ratio = dist3(THUMB_TIP, PINKY_MCP) / span
            curl = 1.0 - (ratio - 0.55) / 0.85
        else:
            # Measure tip->MCP vs straight bone chain length (MCP-PIP + PIP-DIP + DIP-TIP).
            bone_len = dist3(mcp, pip) + dist3(pip, dip) + dist3(dip, tip)
            if bone_len < 1e-5:
                curl = 0.0
            else:
                direct = dist3(mcp, tip)
                straightness = direct / bone_len
                curl = 1.0 - (straightness - 0.35) / 0.60
        curls[name] = float(max(0.0, min(1.0, curl)))
    return curls


@dataclass(frozen=True)
class HandPose3D:
    """Full 3D pose derived from all 21 hand landmarks."""

    model_matrix: np.ndarray        # (4, 4) float32 column-major-ready transform (OpenGL uses .T)
    origin_iso: np.ndarray          # (3,) wrist center in isotropic view space
    right_x: np.ndarray             # (3,) unit thumb-side axis
    up_y: np.ndarray                # (3,) unit wrist->middle-MCP axis
    dorsal_z: np.ndarray            # (3,) unit palm->back-of-hand normal
    palm_scale: float               # palm length in isotropic view units
    handedness: str                 # "Left" | "Right" | "Unknown"
    mirrored_winding: bool          # True when det(basis) < 0 (Right hand reflection)
    finger_curls: dict[str, float]  # 0..1 curl for each of the 5 fingers
    openness: float                 # 0..1 average extension across all 5 fingers
    landmarks_iso: np.ndarray       # (21, 3) float32 all 21 points in isotropic space


def estimate_hand_pose_3d(
    hand: TrackedHand,
    aspect: float = 16.0 / 9.0,
    scale_multiplier: float = 1.0,
) -> HandPose3D | None:
    """Estimate a 3D orthonormal basis and model matrix from 21 MediaPipe landmarks."""
    lm = hand.landmarks
    if len(lm) < REQUIRED_LANDMARKS:
        return None
    safe_aspect = max(float(aspect), 0.1)
    pts = np.vstack([_preview_to_iso(p.x, p.y, p.z, safe_aspect) for p in lm]).astype(np.float32)

    wrist = pts[WRIST]
    # Average MCP arch slightly with middle MCP for rock-steady palm origin & axis.
    mcp_center = (
        0.20 * pts[INDEX_MCP]
        + 0.40 * pts[MIDDLE_MCP]
        + 0.25 * pts[RING_MCP]
        + 0.15 * pts[PINKY_MCP]
    )
    raw_up = mcp_center - wrist
    palm_scale = float(np.linalg.norm(raw_up))
    if palm_scale < 1e-4:
        return None

    up_y = _safe_normalize(raw_up, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    # Combine index->pinky and ring/middle width vectors so palm roll stays stable.
    across = (pts[INDEX_MCP] - pts[PINKY_MCP]) * 0.65 + (pts[MIDDLE_MCP] - pts[RING_MCP]) * 0.70
    # Gram-Schmidt orthogonalize across-palm axis against up_y.
    across_ortho = across - float(np.dot(across, up_y)) * up_y
    right_x = _safe_normalize(across_ortho, np.array([1.0, 0.0, 0.0], dtype=np.float32))

    handed = hand.handedness.strip().lower()
    if handed == "right":
        dorsal_z = _safe_normalize(np.cross(up_y, right_x), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        mirrored_winding = True
    else:
        dorsal_z = _safe_normalize(np.cross(right_x, up_y), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        mirrored_winding = False

    # Re-orthogonalize right_x to guarantee exact right/left orthonormal basis.
    if mirrored_winding:
        right_x = _safe_normalize(np.cross(dorsal_z, up_y), right_x)
    else:
        right_x = _safe_normalize(np.cross(up_y, dorsal_z), right_x)

    # Slight extra scaling so the armored gauntlet visibly wraps around the hand.
    s = palm_scale * max(0.2, float(scale_multiplier))
    model = np.eye(4, dtype=np.float32)
    model[:3, 0] = right_x * s
    model[:3, 1] = up_y * s
    model[:3, 2] = dorsal_z * s
    model[:3, 3] = wrist

    curls = compute_finger_curls(hand)
    openness = float(1.0 - sum(curls.values()) / max(len(curls), 1))

    return HandPose3D(
        model_matrix=model,
        origin_iso=wrist,
        right_x=right_x,
        up_y=up_y,
        dorsal_z=dorsal_z,
        palm_scale=palm_scale,
        handedness=hand.handedness,
        mirrored_winding=mirrored_winding,
        finger_curls=curls,
        openness=max(0.0, min(1.0, openness)),
        landmarks_iso=pts,
    )


class HandPoseSmoother:
    """Exponential smoother for 3D hand pose with Gram-Schmidt orthonormalization."""

    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = float(max(0.05, min(1.0, alpha)))
        self._state: HandPose3D | None = None

    def reset(self) -> None:
        self._state = None

    def update(self, pose: HandPose3D | None, scale_multiplier: float = 1.0) -> HandPose3D | None:
        if pose is None:
            self._state = None
            return None
        if self._state is None or self._state.handedness.lower() != pose.handedness.lower():
            self._state = pose
            return pose

        a = self.alpha
        prev = self._state
        origin = prev.origin_iso * (1.0 - a) + pose.origin_iso * a
        up_y = _safe_normalize(prev.up_y * (1.0 - a) + pose.up_y * a, pose.up_y)
        right_raw = prev.right_x * (1.0 - a) + pose.right_x * a
        right_raw = right_raw - float(np.dot(right_raw, up_y)) * up_y
        right_x = _safe_normalize(right_raw, pose.right_x)
        if pose.mirrored_winding:
            dorsal_z = _safe_normalize(np.cross(up_y, right_x), pose.dorsal_z)
        else:
            dorsal_z = _safe_normalize(np.cross(right_x, up_y), pose.dorsal_z)

        palm_scale = prev.palm_scale * (1.0 - a) + pose.palm_scale * a
        s = palm_scale * max(0.2, float(scale_multiplier))
        model = np.eye(4, dtype=np.float32)
        model[:3, 0] = right_x * s
        model[:3, 1] = up_y * s
        model[:3, 2] = dorsal_z * s
        model[:3, 3] = origin

        curls = {
            k: prev.finger_curls.get(k, 0.0) * (1.0 - a) + pose.finger_curls.get(k, 0.0) * a
            for k in FINGER_CHAINS
        }
        openness = float(1.0 - sum(curls.values()) / max(len(curls), 1))
        smoothed = HandPose3D(
            model_matrix=model,
            origin_iso=origin.astype(np.float32),
            right_x=right_x,
            up_y=up_y,
            dorsal_z=dorsal_z,
            palm_scale=palm_scale,
            handedness=pose.handedness,
            mirrored_winding=pose.mirrored_winding,
            finger_curls=curls,
            openness=max(0.0, min(1.0, openness)),
            landmarks_iso=prev.landmarks_iso * (1.0 - a) + pose.landmarks_iso * a,
        )
        self._state = smoothed
        return smoothed


def build_ortho_matrix(aspect: float, near: float = -10.0, far: float = 10.0) -> np.ndarray:
    """Return a 4x4 orthographic projection matching ``_preview_to_iso``."""
    safe_aspect = max(float(aspect), 0.1)
    proj = np.zeros((4, 4), dtype=np.float32)
    proj[0, 0] = 1.0 / safe_aspect
    proj[1, 1] = 1.0
    proj[2, 2] = -2.0 / (far - near)
    proj[2, 3] = -(far + near) / (far - near)
    proj[3, 3] = 1.0
    return proj
