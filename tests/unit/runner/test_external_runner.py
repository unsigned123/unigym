"""The external runner owns a component loop with no policy/output stack."""

from __future__ import annotations

import pytest
import torch

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from unigym.components.observation import BackendObservationComponent
from unigym.components.base import RunnerContext
from unigym.observation import ObservationConfig, build_observation_schema
from unigym.run._build.components import build_external_pipeline
from unigym.runner.base import ComponentStepResult
from unigym.runner.external import ExternalRunner
from unigym.runner.sync import ComponentRunner
from unigym.runtime.actions import NamedAction
from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime


def _runner(backend: FakeSceneBackend | None = None, **kwargs) -> ExternalRunner:
    backend = FakeSceneBackend() if backend is None else backend
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=tuple(0.0 for _ in JOINT_NAMES),
        drive="position_servo",
        target="position",
        required=True,
        role="body",
    )
    runtime = ArticulationRuntime(
        name=ARTICULATION_NAME,
        root="fixed",
        joint_names=JOINT_NAMES,
        q0=torch.zeros(len(JOINT_NAMES)),
        foot_bodies=(),
    )
    observations = ObservationConfig(robot=(ARTICULATION_NAME,), command=True)
    schema = build_observation_schema(
        observations,
        full_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        policy_joint_names={ARTICULATION_NAME: JOINT_NAMES},
    )
    components, action = build_external_pipeline(
        articulations={ARTICULATION_NAME: runtime},
        controls=(control,),
        action_groups=(),
        observation_component=BackendObservationComponent(
            observations=observations,
            schema=schema,
            num_envs=backend.settings.num_envs,
            device="cpu",
        ),
        decimation=1,
        pd_gains={},
    )
    return ExternalRunner(backend, components, action_component=action, **kwargs)


def _actions(value: float = 0.0, num_envs: int = 1) -> tuple[NamedAction, ...]:
    return (
        NamedAction(
            ARTICULATION_NAME,
            torch.full((num_envs, len(JOINT_NAMES)), value, dtype=torch.float32),
            JOINT_NAMES,
            "position",
        ),
    )


def test_external_runner_is_not_the_component_runner_class() -> None:
    """The driver wraps the component loop behind its own public class."""
    runner = _runner()
    try:
        assert not isinstance(runner, ComponentRunner)
    finally:
        runner.close()


def test_external_runner_has_no_policy_or_output_stack() -> None:
    """Adapter/termination/writer/recorder/value/replay state is absent."""
    runner = _runner()
    try:
        for forbidden in (
            "adapter",
            "sampler",
            "term_group",
            "sink",
            "writer",
            "logger",
            "recorder",
            "values",
            "replay",
            "stop_when",
        ):
            assert not hasattr(runner, forbidden), forbidden
    finally:
        runner.close()


def test_external_runner_requires_the_caller_action_component() -> None:
    """The constructor rejects any other component type for action_component."""
    backend = FakeSceneBackend()
    with pytest.raises(TypeError, match="action_component"):
        ExternalRunner(backend, (), action_component=backend)


def test_step_publishes_the_caller_command() -> None:
    """The caller's command reaches the action-owned value envelope."""
    command = torch.tensor([[0.25]], dtype=torch.float32)
    runner = _runner()
    try:
        result = runner.step(_actions(0.1), command=command)
        assert result.t == 0
        envelope = result.values.get("action/command")
        assert envelope is not None
        assert torch.equal(envelope.payload, command)
    finally:
        runner.close()


def test_step_does_not_auto_reset_a_due_row() -> None:
    """A backend due row is reported, never reset by the runner."""
    runner = _runner()
    try:
        result = runner.step(_actions(0.1))
        assert result.reset_env_ids == ()
        assert runner.ticks_done == 1
    finally:
        runner.close()


def test_tick_requires_explicit_actions() -> None:
    """There is no adapter clock: ``tick(None)`` is a teaching error."""
    runner = _runner()
    try:
        with pytest.raises(RuntimeError, match="actions"):
            runner.tick()
        with pytest.raises(RuntimeError, match="actions"):
            runner.tick(None)
        assert runner.ticks_done == 0
    finally:
        runner.close()


def test_reset_returns_a_step_result_without_advancing_the_clock() -> None:
    """Reset runs the reset phase and reports ids; it is not a tick."""
    backend = FakeSceneBackend(num_envs=2)
    runner = _runner(backend)
    try:
        result = runner.reset([1])

        assert isinstance(result, ComponentStepResult)
        assert result.reset_env_ids == (1,)
        assert runner.ticks_done == 0

        runner.step(_actions(0.1, num_envs=2))
        assert runner.ticks_done == 1
        all_rows = runner.reset()
        assert all_rows.reset_env_ids == (0, 1)
        assert runner.ticks_done == 1
    finally:
        runner.close()


def test_close_closes_the_owned_backend() -> None:
    """The runner owns the backend it was built with."""
    runner = _runner()
    runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.step(_actions(0.1))


def test_external_runner_does_not_auto_reset() -> None:
    """The caller owns reset; stepping never triggers an implicit reset."""

    class _ResetRecorder(FakeSceneBackend):
        def __init__(self) -> None:
            super().__init__()
            self.resets: list[tuple[int, ...]] = []

        def on_reset(self, env_ids) -> None:
            self.resets.append(tuple(int(env_id) for env_id in env_ids))
            super().on_reset(env_ids)

    backend = _ResetRecorder()
    runner = _runner(backend)
    try:
        runner.step(_actions(0.1))
        assert backend.resets == []

        runner.reset([0])
        assert backend.resets == [(0,)]
    finally:
        runner.close()


def test_run_requires_action_fn() -> None:
    """A manual runner has no rollout source without ``action_fn``."""
    runner = _runner()
    try:
        with pytest.raises(RuntimeError, match="action_fn"):
            runner.run(stop_when=lambda: True)
    finally:
        runner.close()


def test_run_requires_an_explicit_stop_when() -> None:
    """With an action_fn, ``run`` still refuses a hidden step budget."""
    runner = _runner(action_fn=lambda _t: _actions(0.1))
    try:
        with pytest.raises(RuntimeError, match="stop_when"):
            runner.run()
    finally:
        runner.close()


def test_run_drives_action_fn_until_stop_and_has_no_output_summary() -> None:
    """The loop calls ``action_fn(t)`` and returns an empty mapping."""
    seen: list[int] = []

    def action_fn(t: int) -> tuple[NamedAction, ...]:
        seen.append(t)
        return _actions(0.1 * (t + 1))

    def stop_when() -> bool:
        return len(seen) >= 3

    runner = _runner(action_fn=action_fn)
    try:
        summary = runner.run(stop_when=stop_when)

        assert summary == {}
        assert seen == [0, 1, 2]
        assert runner.ticks_done == 3
    finally:
        runner.close()


def test_tick_sets_and_clears_the_caller_component() -> None:
    """A one-shot tick action does not leak into a later tick."""
    runner = _runner()
    try:
        runner.tick(_actions(0.2))
        assert runner.ticks_done == 1
        with pytest.raises(RuntimeError, match="actions"):
            runner.tick()
    finally:
        runner.close()


class _CapabilityProbe:
    """An advanced external component allowed in component API v2."""

    name = "acme.capability_probe"
    phase = "before_step"
    priority = 0
    requires: tuple[str, ...] = ()
    may_request_reset = True

    def __init__(self) -> None:
        self.substeps = 0
        self.before_resets = 0
        self.after_resets = 0

    def on_tick(self, ctx: RunnerContext) -> None:
        ctx.control_requests.request_reset((0,))

    def before_substep(self, ctx: RunnerContext) -> None:
        self.substeps += 1

    def before_reset(self, ctx: RunnerContext) -> None:
        self.before_resets += 1

    def after_reset(self, ctx: RunnerContext) -> None:
        self.after_resets += 1

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


def test_external_v2_control_capabilities_run_through_the_caller_component() -> None:
    """Substep/reset hooks and typed requests are available to external v2 code."""
    backend = FakeSceneBackend()
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=tuple(0.0 for _ in JOINT_NAMES),
        drive="position_servo",
        target="position",
        required=True,
        role="body",
    )
    runtime = ArticulationRuntime(
        name=ARTICULATION_NAME,
        root="fixed",
        joint_names=JOINT_NAMES,
        q0=torch.zeros(len(JOINT_NAMES)),
        foot_bodies=(),
    )
    observations = ObservationConfig(robot=(ARTICULATION_NAME,), command=True)
    schema = build_observation_schema(
        observations,
        full_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        policy_joint_names={ARTICULATION_NAME: JOINT_NAMES},
    )
    probe = _CapabilityProbe()
    components, action = build_external_pipeline(
        articulations={ARTICULATION_NAME: runtime},
        controls=(control,),
        action_groups=(),
        observation_component=BackendObservationComponent(
            observations=observations,
            schema=schema,
            num_envs=1,
            device="cpu",
        ),
        decimation=1,
        pd_gains={},
        external_components=(probe,),
    )
    runner = ExternalRunner(backend, components, action_component=action)
    try:
        result = runner.step(_actions(0.1))
        assert result.reset_env_ids == (0,)
        assert probe.substeps == 1
        runner.reset([0])
        assert probe.before_resets == 1
        assert probe.after_resets == 1
    finally:
        runner.close()
