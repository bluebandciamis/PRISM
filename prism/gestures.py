"""Gesture interpretation (pinch/palm/fist with hysteresis) and interaction state machine."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from prism.config import GestureConfig, InteractionState
from prism.hand_tracking import HandLandmark, TrackedHand

# MediaPipe landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

_FINGER_PAIRS: tuple[tuple[int, int], ...] = (
    (INDEX_MCP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_TIP),
    (RING_MCP, RING_TIP),
    (PINKY_MCP, PINKY_TIP),
)


class HandPose(Enum):
    """Classified single-hand pose."""

    UNKNOWN = "UNKNOWN"
    PINCH = "PINCH"
    OPEN_PALM = "OPEN_PALM"
    CLOSED_FIST = "CLOSED_FIST"


class InteractionEventType(Enum):
    """Semantic events emitted by the interaction state machine."""

    NONE = "NONE"
    FRAME_CREATE = "FRAME_CREATE"
    FRAME_UPDATE = "FRAME_UPDATE"
    FRAME_COMMIT = "FRAME_COMMIT"
    SHOW_EFFECT_PICKER = "SHOW_EFFECT_PICKER"
    PICKER_SELECT_EFFECT = "PICKER_SELECT_EFFECT"
    FRAME_DISMISS = "FRAME_DISMISS"
    TRACKING_LOST = "TRACKING_LOST"
    TRACKING_RECOVERED = "TRACKING_RECOVERED"


@dataclass(frozen=True)
class HandGesture:
    """Interpreted gesture information for a single tracked hand."""

    slot: str  # "slot_0" | "slot_1" (stabilized left/right identity)
    pose: HandPose
    is_pinching: bool
    pinch_point: tuple[float, float]
    pinch_ratio: float
    center: tuple[float, float]
    confidence: float


@dataclass(frozen=True)
class GestureFrameAnalysis:
    """Output of analyzing all hands in one frame."""

    hands: tuple[HandGesture, ...]
    pinch_pair: tuple[tuple[float, float], tuple[float, float]] | None
    has_open_palm: bool
    has_closed_fist: bool
    any_single_pinch: bool
    pointer: tuple[float, float] | None


@dataclass(frozen=True)
class InteractionOutput:
    """State machine output for one update tick."""

    state: InteractionState
    event: InteractionEventType
    pinch_pair: tuple[tuple[float, float], tuple[float, float]] | None
    pointer: tuple[float, float] | None
    dwell_progress: float = 0.0  # 0..1 progress for active dwell gesture
    status_hint: str = ""


def _dist2d(a: HandLandmark, b: HandLandmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _palm_span(landmarks: tuple[HandLandmark, ...]) -> float:
    """Reference scale (wrist -> middle MCP), guarded against degenerate zeros."""
    return max(_dist2d(landmarks[WRIST], landmarks[MIDDLE_MCP]), 1e-4)


def _count_extended_and_curled(
    landmarks: tuple[HandLandmark, ...], config: GestureConfig
) -> tuple[int, int]:
    """Count extended and curled non-thumb fingers using wrist-distance ratios."""
    wrist = landmarks[WRIST]
    extended = 0
    curled = 0
    for mcp_idx, tip_idx in _FINGER_PAIRS:
        mcp_d = max(_dist2d(wrist, landmarks[mcp_idx]), 1e-4)
        tip_d = _dist2d(wrist, landmarks[tip_idx])
        ratio = tip_d / mcp_d
        if ratio >= config.finger_extended_ratio:
            extended += 1
        elif ratio <= config.finger_curled_ratio:
            curled += 1
    return extended, curled


class GestureInterpreter:
    """Converts normalized 21-point hand landmarks into stabilized gestures."""

    def __init__(self, config: GestureConfig | None = None) -> None:
        self.config = config or GestureConfig()
        self._pinch_state: dict[str, bool] = {"slot_0": False, "slot_1": False}
        self._last_centers: dict[str, tuple[float, float]] = {}

    def reset(self) -> None:
        self._pinch_state = {"slot_0": False, "slot_1": False}
        self._last_centers.clear()

    def _assign_slots(self, hands: tuple[TrackedHand, ...]) -> list[tuple[str, TrackedHand]]:
        """Assign stable slot IDs to minimize flips when hands cross or swap detector order."""
        if not hands:
            return []
        if len(hands) == 1:
            lm = hands[0].landmarks
            c = (lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y)
            if self._last_centers:
                best_slot = min(
                    self._last_centers.keys(),
                    key=lambda s: math.hypot(c[0] - self._last_centers[s][0], c[1] - self._last_centers[s][1]),
                )
            else:
                best_slot = "slot_0" if c[0] < 0.5 else "slot_1"
            self._last_centers = {best_slot: c}
            return [(best_slot, hands[0])]

        # Exactly two hands (take top two by confidence if more ever appear).
        h0, h1 = sorted(hands, key=lambda h: h.confidence, reverse=True)[:2]
        c0 = (h0.landmarks[MIDDLE_MCP].x, h0.landmarks[MIDDLE_MCP].y)
        c1 = (h1.landmarks[MIDDLE_MCP].x, h1.landmarks[MIDDLE_MCP].y)

        if "slot_0" in self._last_centers and "slot_1" in self._last_centers:
            p0 = self._last_centers["slot_0"]
            p1 = self._last_centers["slot_1"]
            cost_direct = math.hypot(c0[0] - p0[0], c0[1] - p0[1]) + math.hypot(c1[0] - p1[0], c1[1] - p1[1])
            cost_swap = math.hypot(c1[0] - p0[0], c1[1] - p0[1]) + math.hypot(c0[0] - p1[0], c0[1] - p1[1])
            if cost_swap < cost_direct:
                assignment = [("slot_0", h1), ("slot_1", h0)]
                self._last_centers = {"slot_0": c1, "slot_1": c0}
            else:
                assignment = [("slot_0", h0), ("slot_1", h1)]
                self._last_centers = {"slot_0": c0, "slot_1": c1}
            return assignment

        # Initial ordering: screen-left is slot_0, screen-right is slot_1.
        if c0[0] <= c1[0]:
            self._last_centers = {"slot_0": c0, "slot_1": c1}
            return [("slot_0", h0), ("slot_1", h1)]
        self._last_centers = {"slot_0": c1, "slot_1": c0}
        return [("slot_0", h1), ("slot_1", h0)]

    def interpret(self, hands: tuple[TrackedHand, ...]) -> GestureFrameAnalysis:
        """Analyze up to two detected hands."""
        slotted = self._assign_slots(hands)
        seen_slots = {slot for slot, _ in slotted}
        for slot in ("slot_0", "slot_1"):
            if slot not in seen_slots:
                self._pinch_state[slot] = False

        gestures: list[HandGesture] = []
        for slot, hand in slotted:
            lm = hand.landmarks
            if len(lm) < 21:
                continue

            span = _palm_span(lm)
            pinch_dist = _dist2d(lm[THUMB_TIP], lm[INDEX_TIP])
            pinch_ratio = pinch_dist / span

            was_pinching = self._pinch_state.get(slot, False)
            if was_pinching:
                is_pinching = pinch_ratio <= self.config.pinch_off_ratio
            else:
                is_pinching = pinch_ratio <= self.config.pinch_on_ratio
            self._pinch_state[slot] = is_pinching

            pinch_pt = (
                (lm[THUMB_TIP].x + lm[INDEX_TIP].x) * 0.5,
                (lm[THUMB_TIP].y + lm[INDEX_TIP].y) * 0.5,
            )
            center = (lm[MIDDLE_MCP].x, lm[MIDDLE_MCP].y)

            extended, curled = _count_extended_and_curled(lm, self.config)
            if is_pinching:
                pose = HandPose.PINCH
            elif extended >= 4:
                pose = HandPose.OPEN_PALM
            elif curled >= 4:
                pose = HandPose.CLOSED_FIST
            else:
                pose = HandPose.UNKNOWN

            gestures.append(
                HandGesture(
                    slot=slot,
                    pose=pose,
                    is_pinching=is_pinching,
                    pinch_point=pinch_pt,
                    pinch_ratio=pinch_ratio,
                    center=center,
                    confidence=hand.confidence,
                )
            )

        pinching_hands = [g for g in gestures if g.is_pinching]
        pinch_pair: tuple[tuple[float, float], tuple[float, float]] | None = None
        if len(pinching_hands) == 2:
            p1, p2 = pinching_hands[0].pinch_point, pinching_hands[1].pinch_point
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= self.config.min_pinch_separation:
                pinch_pair = (p1, p2)

        has_open_palm = any(g.pose == HandPose.OPEN_PALM for g in gestures)
        has_closed_fist = any(g.pose == HandPose.CLOSED_FIST for g in gestures) and not pinching_hands
        any_single_pinch = len(pinching_hands) == 1
        pointer = pinching_hands[0].pinch_point if any_single_pinch else (gestures[0].center if gestures else None)

        return GestureFrameAnalysis(
            hands=tuple(gestures),
            pinch_pair=pinch_pair,
            has_open_palm=has_open_palm,
            has_closed_fist=has_closed_fist,
            any_single_pinch=any_single_pinch,
            pointer=pointer,
        )


class InteractionStateMachine:
    """Explicit state machine with dwell confirmation and tracking-loss grace period."""

    def __init__(self, config: GestureConfig | None = None) -> None:
        self.config = config or GestureConfig()
        self.state = InteractionState.IDLE

        self._create_dwell_s = 0.0
        self._palm_dwell_s = 0.0
        self._fist_dwell_s = 0.0
        self._picker_elapsed_s = 0.0
        self._loss_elapsed_s = 0.0
        self._single_pinch_latched = False

    def reset(self) -> None:
        self.state = InteractionState.IDLE
        self._clear_timers()

    def force_locked(self) -> None:
        """Called when user creates/shows a frame via keyboard or mouse fallback."""
        self.state = InteractionState.LOCKED
        self._clear_timers()

    def force_idle(self) -> None:
        """Called when user dismisses the frame via keyboard or mouse fallback."""
        self.state = InteractionState.IDLE
        self._clear_timers()

    def _clear_timers(self) -> None:
        self._create_dwell_s = 0.0
        self._palm_dwell_s = 0.0
        self._fist_dwell_s = 0.0
        self._picker_elapsed_s = 0.0
        self._loss_elapsed_s = 0.0
        self._single_pinch_latched = False

    def update(self, analysis: GestureFrameAnalysis, dt_s: float) -> InteractionOutput:
        """Advance state machine by ``dt_s`` seconds and emit an interaction event."""
        dt = max(0.0, min(dt_s, 0.25))
        both_pinch = analysis.pinch_pair is not None

        if self.state == InteractionState.IDLE:
            self._palm_dwell_s = 0.0
            self._fist_dwell_s = 0.0
            if both_pinch:
                self._create_dwell_s += dt
                progress = min(1.0, self._create_dwell_s / max(self.config.create_dwell_s, 1e-3))
                if self._create_dwell_s >= self.config.create_dwell_s:
                    self.state = InteractionState.CREATING
                    self._create_dwell_s = 0.0
                    return InteractionOutput(
                        state=self.state,
                        event=InteractionEventType.FRAME_CREATE,
                        pinch_pair=analysis.pinch_pair,
                        pointer=analysis.pointer,
                        dwell_progress=1.0,
                        status_hint="FRAME CREATED",
                    )
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.NONE,
                    pinch_pair=analysis.pinch_pair,
                    pointer=analysis.pointer,
                    dwell_progress=progress,
                    status_hint="HOLD PINCH...",
                )
            self._create_dwell_s = 0.0
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.NONE,
                pinch_pair=None,
                pointer=analysis.pointer,
                status_hint="PINCH BOTH HANDS TO CREATE FRAME",
            )

        if self.state == InteractionState.CREATING:
            if both_pinch:
                self.state = InteractionState.MANIPULATING
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.FRAME_UPDATE,
                    pinch_pair=analysis.pinch_pair,
                    pointer=analysis.pointer,
                    status_hint="MOVE / SCALE / ROTATE",
                )
            self.state = InteractionState.IDLE
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.FRAME_DISMISS,
                pinch_pair=None,
                pointer=analysis.pointer,
                status_hint="FRAME CANCELLED",
            )

        if self.state == InteractionState.MANIPULATING:
            if both_pinch:
                self._loss_elapsed_s = 0.0
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.FRAME_UPDATE,
                    pinch_pair=analysis.pinch_pair,
                    pointer=analysis.pointer,
                    status_hint="MANIPULATING",
                )
            # If hands are still visible and released pinch intentionally -> LOCKED.
            if len(analysis.hands) == 2:
                self.state = InteractionState.LOCKED
                self._clear_timers()
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.FRAME_COMMIT,
                    pinch_pair=None,
                    pointer=analysis.pointer,
                    status_hint="FRAME LOCKED",
                )
            # Fewer than 2 hands visible -> brief grace period for occlusion.
            self.state = InteractionState.TRACKING_LOST
            self._loss_elapsed_s = 0.0
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.TRACKING_LOST,
                pinch_pair=None,
                pointer=analysis.pointer,
                status_hint="TRACKING LOST — HOLDING FRAME",
            )

        if self.state == InteractionState.TRACKING_LOST:
            if both_pinch:
                self.state = InteractionState.MANIPULATING
                self._loss_elapsed_s = 0.0
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.TRACKING_RECOVERED,
                    pinch_pair=analysis.pinch_pair,
                    pointer=analysis.pointer,
                    status_hint="TRACKING RECOVERED",
                )
            self._loss_elapsed_s += dt
            if self._loss_elapsed_s >= self.config.tracking_loss_grace_s:
                self.state = InteractionState.LOCKED
                self._clear_timers()
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.FRAME_COMMIT,
                    pinch_pair=None,
                    pointer=analysis.pointer,
                    status_hint="FRAME LOCKED",
                )
            progress = min(1.0, self._loss_elapsed_s / max(self.config.tracking_loss_grace_s, 1e-3))
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.NONE,
                pinch_pair=None,
                pointer=analysis.pointer,
                dwell_progress=progress,
                status_hint="TRACKING LOST — HOLDING",
            )

        if self.state == InteractionState.LOCKED:
            if both_pinch:
                self._palm_dwell_s = 0.0
                self._fist_dwell_s = 0.0
                self.state = InteractionState.MANIPULATING
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.FRAME_UPDATE,
                    pinch_pair=analysis.pinch_pair,
                    pointer=analysis.pointer,
                    status_hint="RESUMED MANIPULATION",
                )
            if analysis.has_open_palm:
                self._palm_dwell_s += dt
                self._fist_dwell_s = 0.0
                prog = min(1.0, self._palm_dwell_s / max(self.config.effect_picker_dwell_s, 1e-3))
                if self._palm_dwell_s >= self.config.effect_picker_dwell_s:
                    self.state = InteractionState.EFFECT_PICKER
                    self._clear_timers()
                    return InteractionOutput(
                        state=self.state,
                        event=InteractionEventType.SHOW_EFFECT_PICKER,
                        pinch_pair=None,
                        pointer=analysis.pointer,
                        dwell_progress=1.0,
                        status_hint="EFFECT PICKER OPEN",
                    )
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.NONE,
                    pinch_pair=None,
                    pointer=analysis.pointer,
                    dwell_progress=prog,
                    status_hint="HOLD PALM FOR EFFECTS...",
                )
            if analysis.has_closed_fist:
                self._fist_dwell_s += dt
                self._palm_dwell_s = 0.0
                prog = min(1.0, self._fist_dwell_s / max(self.config.dismiss_dwell_s, 1e-3))
                if self._fist_dwell_s >= self.config.dismiss_dwell_s:
                    self.state = InteractionState.IDLE
                    self._clear_timers()
                    return InteractionOutput(
                        state=self.state,
                        event=InteractionEventType.FRAME_DISMISS,
                        pinch_pair=None,
                        pointer=analysis.pointer,
                        dwell_progress=1.0,
                        status_hint="FRAME DISMISSED",
                    )
                return InteractionOutput(
                    state=self.state,
                    event=InteractionEventType.NONE,
                    pinch_pair=None,
                    pointer=analysis.pointer,
                    dwell_progress=prog,
                    status_hint="HOLD FIST TO DISMISS...",
                )
            self._palm_dwell_s = 0.0
            self._fist_dwell_s = 0.0
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.NONE,
                pinch_pair=None,
                pointer=analysis.pointer,
                status_hint="LOCKED | PALM: EFFECTS | FIST: DISMISS",
            )

        # EFFECT_PICKER
        self._picker_elapsed_s += dt
        if analysis.any_single_pinch and analysis.pointer is not None and not self._single_pinch_latched:
            self._single_pinch_latched = True
            self.state = InteractionState.LOCKED
            self._clear_timers()
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.PICKER_SELECT_EFFECT,
                pinch_pair=None,
                pointer=analysis.pointer,
                status_hint="EFFECT SELECTED",
            )
        if not analysis.any_single_pinch:
            self._single_pinch_latched = False

        if self._picker_elapsed_s >= self.config.picker_timeout_s:
            self.state = InteractionState.LOCKED
            self._clear_timers()
            return InteractionOutput(
                state=self.state,
                event=InteractionEventType.NONE,
                pinch_pair=None,
                pointer=analysis.pointer,
                status_hint="PICKER CLOSED",
            )

        return InteractionOutput(
            state=self.state,
            event=InteractionEventType.NONE,
            pinch_pair=None,
            pointer=analysis.pointer,
            dwell_progress=max(0.0, 1.0 - self._picker_elapsed_s / max(self.config.picker_timeout_s, 1e-3)),
            status_hint="PINCH AN EFFECT OR PRESS 1-8",
        )
