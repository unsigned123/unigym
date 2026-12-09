"""Guarded action writer: phase, binding, last-wins, strict and trace results."""

from __future__ import annotations

import numpy as np
import pytest

from unigym.components import (
    ActionConflictError,
    ActionTrace,
    ActionWriteContextError,
    ActionWritePhaseError,
    ActionWriteRecorder,
    BoundActionWriter,
)

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend


class _SpyBackend(FakeSceneBackend):
    """A fake backend that records every forwarded action-target call."""

    def __init__(self) -> None:
        super().__init__(num_envs=2)
        self.target_writes: list[tuple[str, tuple[str, ...], np.ndarray]] = []

    def write_native_joint_position_target(
        self, env_ids, articulation, joint_names, target
    ) -> None:
        self.target_writes.append(("position", tuple(joint_names), np.array(target, copy=True)))
        super().write_native_joint_position_target(env_ids, articulation, joint_names, target)

    def write_soft_joint_torque(self, env_ids, articulation, joint_names, torque) -> None:
        self.target_writes.append(("soft", tuple(joint_names), np.array(torque, copy=True)))
        super().write_soft_joint_torque(env_ids, articulation, joint_names, torque)


def _values(value: float) -> np.ndarray:
    return np.full((2, len(JOINT_NAMES)), value, dtype=np.float64)


def _one_joint(value: float) -> np.ndarray:
    return np.ascontiguousarray(np.full((2, 1), value, dtype=np.float64))


def test_unbound_facade_rejects_every_write_without_a_stamp() -> None:
    """A retained facade cannot write outside its hook and records nothing."""
    backend = _SpyBackend()
    trace = ActionTrace(limit=8)
    writer = BoundActionWriter(ActionWriteRecorder(backend, trace=trace))

    with pytest.raises(ActionWriteContextError, match="unbound"):
        writer.write_native_joint_position_target(
            None, ARTICULATION_NAME, JOINT_NAMES, _values(0.1)
        )

    assert trace.stamps == ()
    assert backend.target_writes == []


@pytest.mark.parametrize("hook", ["on_tick", "before_substep"])
def test_only_before_step_hooks_may_write(hook: str) -> None:
    """Both before_step writing hooks forward the call."""
    backend = _SpyBackend()
    recorder = ActionWriteRecorder(backend)
    writer = BoundActionWriter(recorder)
    recorder.bind("action", 0, hook, "before_step")

    writer.write_native_joint_position_target(None, ARTICULATION_NAME, JOINT_NAMES, _values(0.5))

    assert len(backend.target_writes) == 1


def test_after_step_hook_is_phase_rejected_and_never_forwarded() -> None:
    """An after_step on_tick write is recorded but not forwarded."""
    backend = _SpyBackend()
    trace = ActionTrace(limit=8)
    recorder = ActionWriteRecorder(backend, trace=trace)
    writer = BoundActionWriter(recorder)
    recorder.bind("late", 3, "on_tick", "after_step")

    with pytest.raises(ActionWritePhaseError, match="late"):
        writer.write_soft_joint_torque(None, ARTICULATION_NAME, JOINT_NAMES, _values(0.2))

    assert backend.target_writes == []
    assert [stamp.result for stamp in trace.stamps] == ["phase_rejected"]


def test_last_wins_forwards_every_call_in_order() -> None:
    """The default policy forwards both calls; the later target wins."""
    backend = _SpyBackend()
    recorder = ActionWriteRecorder(backend, policy="last_wins")
    writer = BoundActionWriter(recorder)
    recorder.begin_tick()
    recorder.bind("first", 0, "on_tick", "before_step")
    writer.write_native_joint_position_target(None, ARTICULATION_NAME, JOINT_NAMES, _values(0.1))
    recorder.bind("second", 0, "on_tick", "before_step")
    writer.write_native_joint_position_target(None, ARTICULATION_NAME, JOINT_NAMES, _values(0.9))

    assert [call[2][0, 0] for call in backend.target_writes] == [0.1, 0.9]


def test_strict_mode_allows_one_component_to_rewrite_its_own_target() -> None:
    """A component may overwrite its own target; only cross-component writes conflict."""
    backend = _SpyBackend()
    recorder = ActionWriteRecorder(backend, policy="strict_disjoint")
    writer = BoundActionWriter(recorder)
    recorder.begin_tick()
    recorder.bind("action", 0, "on_tick", "before_step")
    writer.write_native_joint_position_target(
        None, ARTICULATION_NAME, ("shoulder",), _one_joint(0.1)
    )
    writer.write_native_joint_position_target(
        None, ARTICULATION_NAME, ("shoulder",), _one_joint(0.2)
    )

    assert len(backend.target_writes) == 2


def test_strict_mode_conflicts_across_components_before_any_partial_forward() -> None:
    """A conflict on any joint in the call forwards none of the call."""
    backend = _SpyBackend()
    trace = ActionTrace(limit=8)
    recorder = ActionWriteRecorder(backend, policy="strict_disjoint", trace=trace)
    writer = BoundActionWriter(recorder)
    recorder.begin_tick()
    recorder.bind("first", 0, "on_tick", "before_step")
    writer.write_native_joint_position_target(
        None, ARTICULATION_NAME, ("shoulder",), _one_joint(0.1)
    )
    recorder.bind("second", 0, "before_substep", "before_step")

    with pytest.raises(ActionConflictError, match="shoulder"):
        writer.write_native_joint_position_target(
            None,
            ARTICULATION_NAME,
            JOINT_NAMES,
            _values(0.9),
        )

    assert len(backend.target_writes) == 1
    assert [stamp.result for stamp in trace.stamps] == ["ok", "conflict"]


def test_strict_mode_conflicts_between_on_tick_and_before_substep() -> None:
    """The target identity is the joint, independent of the write method/hook."""
    backend = _SpyBackend()
    recorder = ActionWriteRecorder(backend, policy="strict_disjoint")
    writer = BoundActionWriter(recorder)
    recorder.begin_tick()
    recorder.bind("position", 0, "on_tick", "before_step")
    writer.write_native_joint_position_target(None, ARTICULATION_NAME, ("elbow",), _one_joint(0.1))
    recorder.bind("torque", 0, "before_substep", "before_step")

    with pytest.raises(ActionConflictError, match="elbow"):
        writer.write_soft_joint_torque(None, ARTICULATION_NAME, ("elbow",), _one_joint(0.1))


def test_begin_tick_clears_strict_history() -> None:
    """A new tick may reuse a target even in strict mode."""
    backend = _SpyBackend()
    recorder = ActionWriteRecorder(backend, policy="strict_disjoint")
    writer = BoundActionWriter(recorder)
    recorder.bind("first", 0, "on_tick", "before_step")
    writer.write_native_joint_position_target(None, ARTICULATION_NAME, JOINT_NAMES, _values(0.1))
    recorder.begin_tick()
    recorder.bind("second", 1, "on_tick", "before_step")
    writer.write_native_joint_position_target(None, ARTICULATION_NAME, JOINT_NAMES, _values(0.3))

    assert len(backend.target_writes) == 2


def test_trace_records_ok_method_hook_and_env_selection() -> None:
    """A successful call records the component, tick, hook, method and selection."""
    backend = _SpyBackend()
    trace = ActionTrace(limit=8)
    recorder = ActionWriteRecorder(backend, trace=trace)
    writer = BoundActionWriter(recorder)
    recorder.bind("action", 2, "before_substep", "before_step")

    writer.write_soft_joint_torque(
        np.array([1], dtype=np.int64),
        ARTICULATION_NAME,
        JOINT_NAMES,
        np.ascontiguousarray(_values(0.4)[1:]),
    )

    stamp = trace.stamps[0]
    assert stamp.component == "action"
    assert stamp.tick == 2
    assert stamp.hook == "before_substep"
    assert stamp.phase == "before_step"
    assert stamp.method == "write_soft_joint_torque"
    assert stamp.joint_names == JOINT_NAMES
    assert stamp.env_ids == (1,)
    assert stamp.result == "ok"


def test_recorder_rejects_an_unknown_policy() -> None:
    """Only last_wins and strict_disjoint are supported."""
    with pytest.raises(ValueError, match="policy"):
        ActionWriteRecorder(_SpyBackend(), policy="first_wins")
