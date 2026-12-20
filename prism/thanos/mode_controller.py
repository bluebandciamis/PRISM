"""Pure-Python THANOS MODE state controller."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from prism.config import ThanosConfig

from .state import ThanosState

logger = logging.getLogger(__name__)


class ThanosModeController:
    def __init__(
        self,
        config: ThanosConfig | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or ThanosConfig()
        self._clock = clock or time.perf_counter
        self.state = ThanosState.DISABLED
        self.status_reason = "THANOS MODE OFF"
        self.illegal_transitions: list[tuple[ThanosState, ThanosState]] = []
        self._state_entered_s = self._clock()

    @property
    def active(self) -> bool:
        return self.state != ThanosState.DISABLED

    def elapsed_in_state(self) -> float:
        return max(0.0, self._clock() - self._state_entered_s)

    def _enter(self, state: ThanosState, reason: str) -> None:
        if state == self.state:
            return
        self.state = state
        self.status_reason = reason
        self._state_entered_s = self._clock()

    def _reject(self, target: ThanosState) -> None:
        pair = (self.state, target)
        self.illegal_transitions.append(pair)
        logger.warning("Illegal THANOS transition ignored: %s -> %s", pair[0].value, pair[1].value)

    def toggle(self) -> ThanosState:
        if self.state == ThanosState.DISABLED:
            self._enter(ThanosState.ARMING, "Show your palm")
        else:
            self.disable()
        return self.state

    def disable(self) -> ThanosState:
        self._enter(ThanosState.DISABLED, "THANOS MODE OFF")
        return self.state

    def escape(self) -> ThanosState:
        return self.disable()

    def update(self) -> ThanosState:
        if self.state == ThanosState.ARMING:
            if self.elapsed_in_state() >= self.config.arming_s:
                self._enter(ThanosState.HAND_VALIDATION, "Validate palm")
        elif self.state == ThanosState.COOLDOWN:
            if self.elapsed_in_state() >= self.config.cooldown_s:
                self._enter(ThanosState.EQUIPPED, "Snap with the locked hand")
        return self.state

    def hand_validated(self) -> ThanosState:
        if self.state in (ThanosState.ARMING, ThanosState.HAND_VALIDATION):
            self._enter(ThanosState.EQUIPPED, "Locked hand equipped")
        else:
            self._reject(ThanosState.EQUIPPED)
        return self.state

    def tracking_lost(self) -> ThanosState:
        if self.state in (ThanosState.HAND_VALIDATION, ThanosState.EQUIPPED):
            self.status_reason = "Tracking lost; overlay fading"
        return self.state

    def test_snap(self) -> bool:
        if self.state != ThanosState.EQUIPPED:
            return False
        self.detect_snap()
        return True

    def detect_snap(self) -> ThanosState:
        if self.state == ThanosState.EQUIPPED:
            self._enter(ThanosState.SNAP_DETECTED, "Snap detected")
        else:
            self._reject(ThanosState.SNAP_DETECTED)
        return self.state

    def begin_dissolve(self) -> ThanosState:
        if self.state == ThanosState.SNAP_DETECTED:
            self._enter(ThanosState.DISSOLVING, "Dissolve in progress")
        else:
            self._reject(ThanosState.DISSOLVING)
        return self.state

    def begin_restore(self) -> ThanosState:
        if self.state == ThanosState.DISSOLVING:
            self._enter(ThanosState.RESTORING, "Restoring camera")
        else:
            self._reject(ThanosState.RESTORING)
        return self.state

    def enter_cooldown(self) -> ThanosState:
        if self.state in (ThanosState.DISSOLVING, ThanosState.RESTORING):
            self._enter(ThanosState.COOLDOWN, "Snap cooldown")
        else:
            self._reject(ThanosState.COOLDOWN)
        return self.state
