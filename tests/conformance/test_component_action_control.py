"""Conformance: component action writes go through the guarded runner writer."""

from __future__ import annotations

import numpy as np
import pytest

from unigym.components import ActionConflictError, ActionWritePhaseError, RunnerContext
from unigym.components.base import ComponentPhase
from unigym.runner.sync import ComponentRunner

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend


class _RecordingBackend(FakeSceneBackend):
    """Fake backend that records forwarded native position targets."""

    def __init__(self, num_envs: int = 1) -> None:
        super().__init__(num_envs=num_envs)
        self.position_targets: list[np.ndarray] = []

    def write_native_joint_position_target(
        self, env_ids, articulation, joint_names, target
    ) -> None:
        super().write_native_joint_position_target(env_ids, articulation, joint_names, target)
        self.position_targets.append(np.array(target, copy=True))


class _Writer:
    """A real component that writes one target through the guarded writer."""

    def __init__(self, name: str, value: float, *, phase: ComponentPhase = "before_step") -> None:
        self.name = name
        self.phase = phase
        self.priority = 0
        self.requires: tuple[str, ...] = ()
        self._value = value

    def on_tick(self, ctx: RunnerContext) -> None:
        ctx.action_writer.write_native_joint_position_target(
            None,
            ARTICULATION_NAME,
            JOINT_NAMES,
            np.full((ctx.backend.settings.num_envs, len(JOINT_NAMES)), self._value),
        )

    def after_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


class _SubstepWriter(_Writer):
    """A before_step component that writes one target before each substep."""

    def __init__(
        self,
        name: str,
        value: float,
        *,
        phase: ComponentPhase = "before_step",
    ) -> None:
        super().__init__(name, value, phase=phase)

    def on_tick(self, ctx: RunnerContext) -> None:
        del ctx

    def before_substep(self, ctx: RunnerContext) -> None:
        ctx.action_writer.write_native_joint_position_target(
            None,
            ARTICULATION_NAME,
            JOINT_NAMES,
            np.full((ctx.backend.settings.num_envs, len(JOINT_NAMES)), self._value),
        )


def test_two_before_step_writers_last_wins_and_trace_records_both() -> None:
    """Independent writers forward in order; the later target is effective."""
    backend = _RecordingBackend()
    runner = ComponentRunner(
        backend,
        [_Writer("first", 0.1), _Writer("second", 0.9)],
        total_steps=1,
        trace_limit=8,
    )

    runner.tick()

    assert [target[0, 0] for target in backend.position_targets] == [0.1, 0.9]
    assert runner.action_trace is not None
    stamps = runner.action_trace.stamps
    assert [stamp.component for stamp in stamps] == ["first", "second"]
    assert [stamp.result for stamp in stamps] == ["ok", "ok"]


def test_strict_policy_rejects_the_second_component_without_forwarding() -> None:
    """A strict conflict fails the tick before any part of the second call."""
    backend = _RecordingBackend()
    runner = ComponentRunner(
        backend,
        [_Writer("first", 0.1), _Writer("second", 0.9)],
        total_steps=1,
        trace_limit=8,
        action_write_policy="strict_disjoint",
    )

    with pytest.raises(ActionConflictError, match="first"):
        runner.tick()

    assert len(backend.position_targets) == 1
    assert runner.ticks_done == 0
    assert runner.action_trace is not None
    assert [stamp.result for stamp in runner.action_trace.stamps] == ["ok", "conflict"]


def test_after_step_writer_is_phase_rejected() -> None:
    """An after_step component cannot write an effective target."""
    backend = _RecordingBackend()
    runner = ComponentRunner(
        backend,
        [_Writer("late", 0.1, phase="after_step")],
        total_steps=1,
        trace_limit=8,
    )

    with pytest.raises(ActionWritePhaseError, match="late"):
        runner.tick()

    assert backend.position_targets == []
    assert runner.action_trace is not None
    assert [stamp.result for stamp in runner.action_trace.stamps] == ["phase_rejected"]


def test_external_substep_writer_is_traced_with_its_hook() -> None:
    """An external before_substep write is traced with its component and hook."""
    backend = _RecordingBackend()
    runner = ComponentRunner(
        backend,
        [_SubstepWriter("acme.substep", 0.5)],
        total_steps=1,
        trace_limit=8,
    )

    runner.tick()

    assert [target[0, 0] for target in backend.position_targets] == [0.5]
    assert runner.action_trace is not None
    stamps = runner.action_trace.stamps
    assert [(stamp.component, stamp.hook, stamp.result) for stamp in stamps] == [
        ("acme.substep", "before_substep", "ok")
    ]


def test_strict_policy_detects_canonical_and_external_substep_conflict() -> None:
    """strict_disjoint catches an external substep write over the canonical one."""
    backend = _RecordingBackend()
    runner = ComponentRunner(
        backend,
        [_Writer("canonical.action", 0.1), _SubstepWriter("acme.substep", 0.9)],
        total_steps=1,
        trace_limit=8,
        action_write_policy="strict_disjoint",
    )

    with pytest.raises(ActionConflictError, match="canonical.action"):
        runner.tick()

    assert len(backend.position_targets) == 1
    assert runner.ticks_done == 0
    assert runner.action_trace is not None
    stamps = runner.action_trace.stamps
    assert [(stamp.component, stamp.hook, stamp.result) for stamp in stamps] == [
        ("canonical.action", "on_tick", "ok"),
        ("acme.substep", "before_substep", "conflict"),
    ]
