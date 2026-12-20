"""Unit tests for GestureInterpreter (pinch hysteresis, swap, poses) & InteractionStateMachine."""

import math

from prism.config import GestureConfig, InteractionState
from prism.gestures import (
    GestureInterpreter,
    HandPose,
    InteractionEventType,
    InteractionStateMachine,
)
from prism.hand_tracking import HandLandmark, TrackedHand


def _make_hand(
    cx: float,
    cy: float,
    pinch_gap: float = 0.08,
    extended: bool = True,
    curled: bool = False,
    confidence: float = 0.95,
) -> TrackedHand:
    """Build a synthetic 21-point hand centered around (cx, cy) with palm span ~0.10."""
    pts = [HandLandmark(cx, cy + 0.10, 0.0)]  # 0: WRIST
    pts.extend([HandLandmark(cx - 0.03, cy + 0.06, 0.0), HandLandmark(cx - 0.04, cy + 0.03, 0.0), HandLandmark(cx - 0.03, cy, 0.0)])
    pts.append(HandLandmark(cx - pinch_gap * 0.5, cy - 0.05, 0.0))  # 4: THUMB_TIP

    ext_len = 0.18 if extended else (0.04 if curled else 0.11)
    for finger_idx, x_off in enumerate((-0.03, 0.0, 0.03, 0.06)):
        mcp_y = cy
        tip_y = cy + 0.10 - (0.10 + ext_len)  # wrist is at cy+0.10
        if curled:
            tip_y = cy + 0.05
        if finger_idx == 0 and pinch_gap < 0.06:
            # Index finger pinched toward thumb
            pts.extend([
                HandLandmark(cx + x_off, mcp_y, 0.0),
                HandLandmark(cx + x_off, mcp_y - 0.03, 0.0),
                HandLandmark(cx + x_off, mcp_y - 0.04, 0.0),
                HandLandmark(cx + pinch_gap * 0.5, cy - 0.05, 0.0),  # 8: INDEX_TIP
            ])
        else:
            pts.extend([
                HandLandmark(cx + x_off, mcp_y, 0.0),
                HandLandmark(cx + x_off, (mcp_y + tip_y) * 0.5, 0.0),
                HandLandmark(cx + x_off, (mcp_y + tip_y) * 0.7, 0.0),
                HandLandmark(cx + x_off, tip_y, 0.0),
            ])
    return TrackedHand(landmarks=tuple(pts), handedness="Unknown", confidence=confidence)


def test_no_hands_one_hand_two_hands():
    gi = GestureInterpreter()
    assert gi.interpret(()).pinch_pair is None

    one = _make_hand(0.3, 0.5, pinch_gap=0.01)
    res_one = gi.interpret((one,))
    assert len(res_one.hands) == 1
    assert res_one.hands[0].is_pinching
    assert res_one.pinch_pair is None

    two = (_make_hand(0.3, 0.5, pinch_gap=0.01), _make_hand(0.7, 0.5, pinch_gap=0.01))
    res_two = gi.interpret(two)
    assert res_two.pinch_pair is not None


def test_pinch_hysteresis_prevents_flicker():
    cfg = GestureConfig(pinch_on_ratio=0.42, pinch_off_ratio=0.58)
    gi = GestureInterpreter(cfg)

    # Not pinching yet; gap=0.05 (ratio ~0.50) should NOT turn pinch on.
    h_mid = _make_hand(0.5, 0.5, pinch_gap=0.05)
    assert not gi.interpret((h_mid,)).hands[0].is_pinching

    # Tight pinch; gap=0.02 (ratio ~0.20) turns pinch ON.
    h_tight = _make_hand(0.5, 0.5, pinch_gap=0.02)
    assert gi.interpret((h_tight,)).hands[0].is_pinching

    # Fluctuate back to ratio ~0.50 -> stays ON due to hysteresis.
    assert gi.interpret((h_mid,)).hands[0].is_pinching

    # Wide open; gap=0.08 (ratio ~0.80) turns pinch OFF.
    h_wide = _make_hand(0.5, 0.5, pinch_gap=0.08)
    assert not gi.interpret((h_wide,)).hands[0].is_pinching


def test_hand_swap_preserves_slot_identity():
    gi = GestureInterpreter()
    h_left = _make_hand(0.25, 0.5, pinch_gap=0.01)
    h_right = _make_hand(0.75, 0.5, pinch_gap=0.08)
    r1 = gi.interpret((h_left, h_right))
    slot_map_1 = {g.slot: g.center[0] for g in r1.hands}

    # Detector reverses array order in next frame.
    r2 = gi.interpret((h_right, h_left))
    slot_map_2 = {g.slot: g.center[0] for g in r2.hands}
    assert math.isclose(slot_map_1["slot_0"], slot_map_2["slot_0"], abs_tol=1e-5)
    assert math.isclose(slot_map_1["slot_1"], slot_map_2["slot_1"], abs_tol=1e-5)


def test_state_machine_full_lifecycle():
    cfg = GestureConfig(
        create_dwell_s=0.10,
        effect_picker_dwell_s=0.20,
        dismiss_dwell_s=0.20,
        tracking_loss_grace_s=0.15,
    )
    gi = GestureInterpreter(cfg)
    sm = InteractionStateMachine(cfg)

    pinch_pair = (_make_hand(0.3, 0.5, pinch_gap=0.01), _make_hand(0.7, 0.5, pinch_gap=0.01))
    a_pinch = gi.interpret(pinch_pair)

    # First frame starts dwell.
    out = sm.update(a_pinch, 0.05)
    assert out.state == InteractionState.IDLE

    # Dwell reached -> CREATING.
    out = sm.update(a_pinch, 0.08)
    assert out.state == InteractionState.CREATING
    assert out.event == InteractionEventType.FRAME_CREATE

    # Keep pinching -> MANIPULATING.
    out = sm.update(a_pinch, 0.05)
    assert out.state == InteractionState.MANIPULATING

    # Temporary occlusion (0 hands) -> TRACKING_LOST.
    a_none = gi.interpret(())
    out = sm.update(a_none, 0.05)
    assert out.state == InteractionState.TRACKING_LOST

    # Recover within grace period -> MANIPULATING.
    a_pinch = gi.interpret(pinch_pair)
    out = sm.update(a_pinch, 0.05)
    assert out.state == InteractionState.MANIPULATING
    assert out.event == InteractionEventType.TRACKING_RECOVERED

    # Both hands open -> LOCKED.
    open_pair = (_make_hand(0.3, 0.5, pinch_gap=0.09, extended=True), _make_hand(0.7, 0.5, pinch_gap=0.09, extended=True))
    a_open = gi.interpret(open_pair)
    out = sm.update(a_open, 0.05)
    assert out.state == InteractionState.LOCKED
    assert out.event == InteractionEventType.FRAME_COMMIT

    # Open palm dwell -> EFFECT_PICKER.
    sm.update(a_open, 0.12)
    out = sm.update(a_open, 0.12)
    assert out.state == InteractionState.EFFECT_PICKER
    assert out.event == InteractionEventType.SHOW_EFFECT_PICKER

    for _ in range(25):
        sm.update(a_none, 0.25)
    assert sm.state == InteractionState.LOCKED

    # Closed fist dwell -> IDLE (dismiss).
    fist_hand = _make_hand(0.5, 0.5, pinch_gap=0.09, extended=False, curled=True)
    a_fist = gi.interpret((fist_hand,))
    assert a_fist.hands[0].pose == HandPose.CLOSED_FIST
    sm.update(a_fist, 0.12)
    out = sm.update(a_fist, 0.12)
    assert out.state == InteractionState.IDLE
    assert out.event == InteractionEventType.FRAME_DISMISS
