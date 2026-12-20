"""Tests for THANOS MODE state controller."""

from prism.thanos.mode_controller import ThanosModeController
from prism.thanos.state import ThanosState


def test_activation_and_validation() -> None:
    now = [0.0]
    controller = ThanosModeController(clock=lambda: now[0])
    assert controller.toggle() == ThanosState.ARMING
    now[0] = 0.36
    assert controller.update() == ThanosState.HAND_VALIDATION
    assert controller.hand_validated() == ThanosState.EQUIPPED


def test_escape_from_every_state() -> None:
    controller = ThanosModeController()
    for state in (
        ThanosState.ARMING,
        ThanosState.HAND_VALIDATION,
        ThanosState.EQUIPPED,
        ThanosState.SNAP_DETECTED,
        ThanosState.DISSOLVING,
        ThanosState.COOLDOWN,
        ThanosState.RESTORING,
    ):
        controller.state = state
        assert controller.escape() == ThanosState.DISABLED


def test_space_snap_only_when_equipped() -> None:
    controller = ThanosModeController()
    assert controller.test_snap() is False
    controller.toggle()
    assert controller.test_snap() is False
    controller.hand_validated()
    assert controller.test_snap() is True
    assert controller.state == ThanosState.SNAP_DETECTED


def test_cooldown_returns_to_equipped() -> None:
    now = [10.0]
    controller = ThanosModeController(clock=lambda: now[0])
    controller.toggle()
    controller.hand_validated()
    controller.detect_snap()
    controller.begin_dissolve()
    controller.enter_cooldown()
    now[0] += 2.51
    assert controller.update() == ThanosState.EQUIPPED
