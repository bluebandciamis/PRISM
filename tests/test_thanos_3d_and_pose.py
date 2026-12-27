"""Unit tests for 21-point hand pose, 3D gauntlet assets, and 11k Hands helpers."""

from pathlib import Path

import numpy as np

from prism.hand_tracking import HandLandmark, TrackedHand
from prism.thanos.gauntlet_renderer_gl import DEFAULT_MODEL_DIR, STONE_NAMES, load_gauntlet_asset
from prism.thanos.hand_pose import (
    HandPoseSmoother,
    build_ortho_matrix,
    compute_finger_curls,
    estimate_hand_pose_3d,
)
from prism.thanos.train_11k_hands import (
    extract_21pt_features,
    parse_11k_csv,
    predict_palmar_probability,
    train_logistic_classifier,
)


def _open_hand(handedness: str = "Left") -> TrackedHand:
    """Create a synthetic open 21-point hand facing the camera."""
    pts = [
        (0.50, 0.72, 0.00),  # 0 wrist
        (0.56, 0.68, -0.01), # 1 thumb cmc
        (0.61, 0.62, -0.02), # 2 thumb mcp
        (0.65, 0.56, -0.02), # 3 thumb ip
        (0.69, 0.50, -0.02), # 4 thumb tip
        (0.55, 0.52, 0.00),  # 5 index mcp
        (0.56, 0.44, -0.01), # 6 index pip
        (0.57, 0.37, -0.01), # 7 index dip
        (0.58, 0.30, -0.01), # 8 index tip
        (0.50, 0.50, 0.00),  # 9 middle mcp
        (0.50, 0.41, -0.01), # 10 middle pip
        (0.50, 0.33, -0.01), # 11 middle dip
        (0.50, 0.25, -0.01), # 12 middle tip
        (0.45, 0.52, 0.00),  # 13 ring mcp
        (0.44, 0.44, -0.01), # 14 ring pip
        (0.43, 0.37, -0.01), # 15 ring dip
        (0.42, 0.30, -0.01), # 16 ring tip
        (0.40, 0.56, 0.00),  # 17 pinky mcp
        (0.39, 0.49, -0.01), # 18 pinky pip
        (0.38, 0.43, -0.01), # 19 pinky dip
        (0.37, 0.37, -0.01), # 20 pinky tip
    ]
    if handedness.lower() == "right":
        pts = [(1.0 - x, y, z) for (x, y, z) in pts]
    return TrackedHand(
        landmarks=tuple(HandLandmark(x, y, z) for x, y, z in pts),
        handedness=handedness,
        confidence=0.95,
    )


def _curled_hand(handedness: str = "Left") -> TrackedHand:
    hand = _open_hand(handedness)
    lm = list(hand.landmarks)
    # Pull fingertips back onto MCP knuckles to simulate a closed fist.
    for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17)):
        lm[tip] = HandLandmark(lm[mcp].x, lm[mcp].y + 0.01, lm[mcp].z - 0.02)
    lm[4] = HandLandmark(lm[13].x, lm[13].y + 0.02, lm[13].z - 0.02)
    return TrackedHand(tuple(lm), handedness, 0.95)


def test_estimate_hand_pose_3d_orthonormal_and_chirality() -> None:
    aspect = 16.0 / 9.0
    left = estimate_hand_pose_3d(_open_hand("Left"), aspect=aspect)
    right = estimate_hand_pose_3d(_open_hand("Right"), aspect=aspect)
    assert left is not None and right is not None
    assert left.mirrored_winding is False
    assert right.mirrored_winding is True
    assert left.landmarks_iso.shape == (21, 3)

    # Basis vectors must be unit-length and mutually orthogonal.
    for pose in (left, right):
        assert np.isclose(np.linalg.norm(pose.right_x), 1.0, atol=1e-4)
        assert np.isclose(np.linalg.norm(pose.up_y), 1.0, atol=1e-4)
        assert np.isclose(np.linalg.norm(pose.dorsal_z), 1.0, atol=1e-4)
        assert np.isclose(np.dot(pose.right_x, pose.up_y), 0.0, atol=1e-4)
        assert np.isclose(np.dot(pose.up_y, pose.dorsal_z), 0.0, atol=1e-4)
        assert np.isclose(np.dot(pose.right_x, pose.dorsal_z), 0.0, atol=1e-4)

    # Ortho projection must place wrist (0.5, 0.72) at expected NDC.
    proj = build_ortho_matrix(aspect)
    ndc = proj @ np.array([*left.origin_iso, 1.0], dtype=np.float32)
    assert np.isclose(ndc[0], 0.0, atol=1e-4)
    assert np.isclose(ndc[1], (0.5 - 0.72) * 2.0, atol=1e-4)


def test_estimate_hand_pose_3d_rejects_short_landmarks() -> None:
    short = TrackedHand(tuple(HandLandmark(0.5, 0.5, 0.0) for _ in range(18)), "Left", 1.0)
    assert estimate_hand_pose_3d(short) is None


def test_finger_curls_and_pose_smoother() -> None:
    open_curls = compute_finger_curls(_open_hand("Left"))
    closed_curls = compute_finger_curls(_curled_hand("Left"))
    for finger in ("index", "middle", "ring", "pinky"):
        assert open_curls[finger] < 0.25
        assert closed_curls[finger] > 0.75

    smoother = HandPoseSmoother(alpha=0.5)
    p1 = estimate_hand_pose_3d(_open_hand("Left"))
    shifted_lm = tuple(HandLandmark(p.x + 0.1, p.y, p.z) for p in _open_hand("Left").landmarks)
    p2 = estimate_hand_pose_3d(TrackedHand(shifted_lm, "Left", 0.95))
    assert p1 is not None and p2 is not None
    assert smoother.update(p1) is not None
    mid = smoother.update(p2)
    assert mid is not None
    assert p1.origin_iso[0] < mid.origin_iso[0] < p2.origin_iso[0]

    # Handedness switch resets smoothing immediately.
    pr = estimate_hand_pose_3d(_open_hand("Right"))
    assert pr is not None
    swapped = smoother.update(pr)
    assert swapped is not None and np.allclose(swapped.origin_iso, pr.origin_iso)


def test_exported_3d_gauntlet_asset_integrity() -> None:
    loaded = load_gauntlet_asset(DEFAULT_MODEL_DIR)
    assert loaded is not None, f"Missing exported 3D gauntlet asset in {DEFAULT_MODEL_DIR}"
    arrays, meta = loaded
    n_verts = arrays["positions"].shape[0]
    n_idx = arrays["indices"].shape[0]
    assert arrays["positions"].shape == (n_verts, 3)
    assert arrays["normals"].shape == (n_verts, 3)
    assert arrays["uvs"].shape == (n_verts, 2)
    assert n_idx % 3 == 0 and n_idx > 10_000
    assert int(arrays["indices"].max()) < n_verts

    parts = meta["parts"]
    assert isinstance(parts, dict)
    for required in ("gauntlet", *STONE_NAMES):
        assert required in parts
        info = parts[required]
        assert info["index_count"] > 0
        assert info["index_offset"] + info["index_count"] <= n_idx

    textures = meta["textures"]
    assert isinstance(textures, dict)
    for key in ("gauntlet_albedo", "gauntlet_metallic", "gauntlet_roughness", "gauntlet_ao"):
        assert (DEFAULT_MODEL_DIR / str(textures[key])).exists()


def test_11k_hands_csv_features_and_classifier(tmp_path: Path) -> None:
    csv_path = tmp_path / "HandInfo.csv"
    csv_path.write_text(
        "id,age,gender,skinColor,accessories,nailPolish,aspectOfHand,imageName,irregularities\n"
        "1,20,male,fair,0,0,palmar right,Hand_0001.jpg,0\n"
        "2,21,female,medium,0,0,dorsal left,Hand_0002.jpg,0\n",
        encoding="utf-8",
    )
    records = parse_11k_csv(csv_path)
    assert len(records) == 2
    assert records[0].aspect == "palmar" and records[0].handedness == "Right"
    assert records[1].aspect == "dorsal" and records[1].handedness == "Left"

    palmar = _open_hand("Right")
    dorsal = _open_hand("Left")
    fp = extract_21pt_features(palmar)
    fd = extract_21pt_features(dorsal)
    assert fp is not None and fd is not None
    assert fp.shape == (65,)

    X = np.vstack([fp, fp, fd, fd])
    y = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    w, b, mean, std = train_logistic_classifier(X, y, epochs=120, lr=0.4)
    model_path = tmp_path / "hand_aspect_11k.npz"
    np.savez_compressed(str(model_path), weights=w, bias=np.array(b, dtype=np.float32), mean=mean, std=std)

    p_palmar = predict_palmar_probability(model_path, palmar)
    p_dorsal = predict_palmar_probability(model_path, dorsal)
    assert p_palmar is not None and p_dorsal is not None
    assert p_palmar > 0.7
    assert p_dorsal < 0.3
