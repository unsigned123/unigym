"""ComponentRunner phase order, priority, substep, error, reset and empty cases."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from unigym.backend_contract import BackendClosedError
from unigym.components import RESET_DUE_VALUE, RunnerContext
from unigym.components.reset import ResetComponent
from unigym.runner.base import ComponentStepResult
from unigym.runtime.actions import NamedAction
from unigym.runner.sync import ComponentRunner

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend

_ResetLogEntry = tuple[str, int | tuple[int, ...] | None]


class _Probe:
    """A real structural component that records its lifecycle calls."""

    def __init__(self, name: str, phase: str = "before_step", priority: int = 0) -> None:
        self.name = name
        self.phase = phase
        self.priority = priority
        self.ticks: list[int] = []
        self.resets: list[tuple[int, ...]] = []
        self.before_resets: list[tuple[int, ...]] = []
        self.closes = 0

    def on_tick(self, ctx: RunnerContext) -> None:
        self.ticks.append(ctx.tick)

    def before_reset(self, ctx: RunnerContext) -> None:
        self.before_resets.append(ctx.env_ids)

    def on_reset(self, ctx: RunnerContext) -> None:
        self.resets.append(ctx.env_ids)

    def on_close(self, ctx: RunnerContext) -> None:
        self.closes += 1


class _LogProbe(_Probe):
    """A probe that appends ``<phase>:<name>`` to a shared log."""

    def __init__(
        self,
        name: str,
        phase: str,
        priority: int,
        log: list[str],
    ) -> None:
        super().__init__(name, phase, priority)
        self._log = log

    def on_tick(self, ctx: RunnerContext) -> None:
        super().on_tick(ctx)
        self._log.append(f"{self.phase}:{self.name}")


class _SubstepProbe(_Probe):
    """The single component that owns the optional engine-substep hook."""

    def __init__(self, name: str, log: list[str]) -> None:
        super().__init__(name)
        self._log = log
        self.substeps = 0

    def on_tick(self, ctx: RunnerContext) -> None:
        super().on_tick(ctx)
        self._log.append(f"before_step:{self.name}")

    def before_substep(self, ctx: RunnerContext) -> None:
        self.substeps += 1
        self._log.append(f"before_substep:{self.name}")


class _WritingProbe(_Probe):
    """A before_step component that writes one guarded action target."""

    def on_tick(self, ctx: RunnerContext) -> None:
        super().on_tick(ctx)
        ctx.action_writer.write_native_joint_position_target(
            None,
            ARTICULATION_NAME,
            JOINT_NAMES,
            np.zeros((ctx.backend.settings.num_envs, len(JOINT_NAMES)), dtype=np.float64),
        )


class _BoomProbe(_Probe):
    """A probe that raises from its tick hook."""

    def __init__(self, name: str, phase: str) -> None:
        super().__init__(name, phase)
        self.failed = False

    def on_tick(self, ctx: RunnerContext) -> None:
        self.failed = True
        raise RuntimeError(f"{self.name} failed")


class _ResetOrderProbe(_Probe):
    """A probe that records the due event and the reset-phase backend state."""

    def __init__(self, log: list[_ResetLogEntry], backend: FakeSceneBackend) -> None:
        super().__init__("reset-order", phase="after_step", priority=-500)
        self._log = log
        self._backend = backend

    def on_tick(self, ctx: RunnerContext) -> None:
        envelope = ctx.value_store.latest(RESET_DUE_VALUE)
        if envelope is None:
            self._log.append(("due", None))
            return
        payload = envelope.payload
        if not isinstance(payload, Mapping):
            raise AssertionError("reset due payload must be a JSON object")
        raw_ids = payload["env_ids"]
        if not isinstance(raw_ids, (list, tuple)):
            raise AssertionError("reset due env_ids must be a JSON list")
        self._log.append(("due", tuple(raw_ids)))

    def before_reset(self, ctx: RunnerContext) -> None:
        super().before_reset(ctx)
        self._log.append(("before_reset", self._backend.contact_cache_epoch))

    def on_reset(self, ctx: RunnerContext) -> None:
        super().on_reset(ctx)
        self._log.append(("on_reset", self._backend.contact_cache_epoch))


class _CloseProbe(_Probe):
    """A probe that records close order and can fail the close hook."""

    def __init__(self, name: str, log: list[str], *, fail: bool = False) -> None:
        super().__init__(name)
        self._log = log
        self._fail = fail

    def on_close(self, ctx: RunnerContext) -> None:
        super().on_close(ctx)
        self._log.append(f"close:{self.name}")
        if self._fail:
            raise RuntimeError(f"close {self.name} failed")


class _ReentrantProbe(_Probe):
    """A probe that tries to tick the runner again from inside a hook."""

    def __init__(self) -> None:
        super().__init__("reentrant")
        self.runner: ComponentRunner | None = None

    def on_tick(self, ctx: RunnerContext) -> None:
        if self.runner is None:
            raise AssertionError("runner not bound")
        self.runner.tick()


class _OverrideProbe(_Probe):
    """The action owner that accepts caller-supplied tick actions."""

    def __init__(self, actions: list[tuple[NamedAction, ...]]) -> None:
        super().__init__("override")
        self.actions = actions

    def before_substep(self, ctx: RunnerContext) -> None:
        del ctx

    def on_tick_override(
        self,
        ctx: RunnerContext,
        actions: Sequence[NamedAction],
        command=None,
    ) -> None:
        del command
        self.ticks.append(ctx.tick)
        self.actions.append(tuple(actions))


class _DueProbe(_Probe):
    """A component that requests one extra due id after after_step."""

    def __init__(self) -> None:
        super().__init__("due", phase="after_step")
        self.requests = 0

    def on_tick(self, ctx: RunnerContext) -> None:
        super().on_tick(ctx)
        self.requests += 1

    def due_requests(self) -> tuple[int, ...]:
        return (1,) if self.requests else ()


class _MultiDueProbe(_Probe):
    """A component that requests a multi-env due selection once per tick."""

    def __init__(self, env_ids: tuple[int, ...]) -> None:
        super().__init__("multi-due", phase="after_step")
        self._env_ids = env_ids
        self._pending = False

    def on_tick(self, ctx: RunnerContext) -> None:
        super().on_tick(ctx)
        self._pending = True

    def due_requests(self) -> tuple[int, ...]:
        if not self._pending:
            return ()
        self._pending = False
        return self._env_ids


def test_tick_runs_before_step_then_backend_then_after_step_by_priority() -> None:
    """Higher priority runs first; the engine step sits between the phases."""
    log: list[str] = []
    backend = FakeSceneBackend(num_envs=2, step_hook=lambda: log.append("backend.step"))
    before_low = _LogProbe("before-low", "before_step", 0, log)
    before_high = _LogProbe("before-high", "before_step", 10, log)
    after_low = _LogProbe("after-low", "after_step", 0, log)
    after_high = _LogProbe("after-high", "after_step", 1000, log)
    runner = ComponentRunner(
        backend,
        [before_low, after_low, after_high, before_high],
        total_steps=1,
    )

    result = runner.tick()

    assert log == [
        "before_step:before-high",
        "before_step:before-low",
        "backend.step",
        "after_step:after-high",
        "after_step:after-low",
    ]
    assert isinstance(result, ComponentStepResult)
    assert result.t == 0
    assert result.reset_env_ids == ()
    assert runner.ticks_done == 1


def test_before_substep_runs_before_each_decimation_step() -> None:
    """The single substep owner runs before every engine substep."""
    log: list[str] = []
    backend = FakeSceneBackend(num_envs=1, step_hook=lambda: log.append("backend.step"))
    control = _SubstepProbe("control", log)
    runner = ComponentRunner(backend, [control], total_steps=1, decimation=3)

    runner.tick()

    assert log == [
        "before_step:control",
        "before_substep:control",
        "backend.step",
        "before_substep:control",
        "backend.step",
        "before_substep:control",
        "backend.step",
    ]
    assert control.substeps == 3
    assert backend.step_count == 3


def test_before_step_error_propagates_without_stepping_or_after_step() -> None:
    """A before_step failure stops the tick before the engine and after_step."""
    backend = FakeSceneBackend(num_envs=1)
    boom = _BoomProbe("boom", "before_step")
    after = _Probe("after", "after_step")
    runner = ComponentRunner(backend, [boom, after], total_steps=1)

    with pytest.raises(RuntimeError, match="boom failed"):
        runner.tick()

    assert boom.failed is True
    assert backend.step_count == 0
    assert after.ticks == []
    assert runner.ticks_done == 0


def test_after_step_error_propagates_before_the_reset_chain() -> None:
    """An after_step failure skips the due reset and does not advance the tick."""
    backend = FakeSceneBackend(num_envs=1, step_hook=lambda: None)
    boom = _BoomProbe("after-boom", "after_step")
    reset_probe = _Probe("reset-probe", "before_step")
    runner = ComponentRunner(
        backend,
        [reset_probe, boom, _DueProbe(), ResetComponent()],
        total_steps=1,
    )
    runner.start()
    reset_probe.resets.clear()

    with pytest.raises(RuntimeError, match="after-boom failed"):
        runner.tick()

    assert backend.step_count == 1
    assert backend.contact_cache_epoch == 1
    assert reset_probe.resets == []
    assert runner.ticks_done == 0


def test_due_reset_orders_before_reset_backend_reset_on_reset_then_clear() -> None:
    """The auto reset follows due -> before_reset -> backend -> on_reset -> clear."""
    log: list[_ResetLogEntry] = []
    backend = FakeSceneBackend(num_envs=2, step_hook=lambda: None)
    probe = _ResetOrderProbe(log, backend)
    runner = ComponentRunner(
        backend,
        [probe, _DueProbe(), ResetComponent()],
        total_steps=1,
    )
    runner.start()
    log.clear()

    result = runner.tick()

    assert result.reset_env_ids == (1,)
    assert log == [
        ("due", (1,)),
        ("before_reset", 1),
        ("on_reset", 0),
    ]
    assert backend.contact_cache_epoch == 0
    assert runner.values.latest(RESET_DUE_VALUE) is None


def test_due_reset_selection_is_sorted_multi_env_and_backend_scoped() -> None:
    """A multi-env due request resets exactly those rows through ResetComponent."""
    log: list[_ResetLogEntry] = []
    backend = FakeSceneBackend(num_envs=3, step_hook=lambda: None)
    probe = _ResetOrderProbe(log, backend)
    runner = ComponentRunner(
        backend,
        [probe, _MultiDueProbe((2, 0)), ResetComponent()],
        total_steps=1,
    )
    runner.start()
    log.clear()

    result = runner.tick()

    assert result.reset_env_ids == (0, 2)
    assert log == [
        ("due", (0, 2)),
        ("before_reset", 1),
        ("on_reset", 0),
    ]
    assert backend.contact_cache_epoch == 0


def test_explicit_reset_normalizes_ids_and_does_not_advance_ticks() -> None:
    """Explicit reset sorts ids, scopes hooks, and keeps the tick clock."""
    log: list[_ResetLogEntry] = []
    backend = FakeSceneBackend(num_envs=3)
    probe = _ResetOrderProbe(log, backend)
    runner = ComponentRunner(backend, [probe, ResetComponent()], total_steps=1)
    runner.start()
    log.clear()
    probe.before_resets.clear()
    probe.resets.clear()

    result = runner.reset([2, 0])

    assert result.reset_env_ids == (0, 2)
    assert result.t == 0
    assert runner.ticks_done == 0
    assert probe.before_resets == [(0, 2)]
    assert probe.resets == [(0, 2)]
    assert log == [
        ("before_reset", 0),
        ("on_reset", 0),
    ]


@pytest.mark.parametrize(
    ("env_ids", "message"),
    [
        ([0, 0], "duplicate"),
        ([3], "outside"),
        (True, "bool"),
    ],
)
def test_reset_rejects_invalid_id_selections(env_ids: int | list[int], message: str) -> None:
    """Reset ids are normalized through the backend env-id domain."""
    backend = FakeSceneBackend(num_envs=3)
    runner = ComponentRunner(backend, [], total_steps=1)

    with pytest.raises((TypeError, ValueError), match=message):
        runner.reset(env_ids)


def test_no_component_runner_steps_and_resets_without_hooks() -> None:
    """An empty registry still advances the engine, tick and reset lifecycle."""
    backend = FakeSceneBackend(num_envs=2)
    runner = ComponentRunner(backend, [], total_steps=2, decimation=2)

    first = runner.tick()

    assert backend.step_count == 2
    assert first.reset_env_ids == ()
    assert first.t == 0
    assert len(first.values) == 0
    assert runner.ticks_done == 1

    runner.run()

    assert runner.ticks_done == 2
    assert backend.step_count == 4


def test_close_calls_every_component_then_backend_and_raises_first_error() -> None:
    """Close attempts every hook and the backend, then re-raises the first error."""
    log: list[str] = []
    backend = FakeSceneBackend(num_envs=1)
    first = _CloseProbe("first", log, fail=True)
    second = _CloseProbe("second", log)
    runner = ComponentRunner(backend, [second, first], total_steps=1)
    runner.start()

    with pytest.raises(RuntimeError, match="close first failed"):
        runner.close()

    assert log == ["close:second", "close:first"]
    assert second.closes == 1
    assert first.closes == 1
    with pytest.raises(BackendClosedError):
        backend.step(1)
    runner.close()


def test_close_closes_dependents_before_dependencies() -> None:
    """A dependent component closes before the component it requires."""
    log: list[str] = []
    backend = FakeSceneBackend(num_envs=1)
    base = _CloseProbe("base", log)
    dependent = _CloseProbe("dependent", log)
    dependent.requires = ("base",)
    runner = ComponentRunner(backend, [base, dependent], total_steps=1)
    runner.start()

    runner.close()

    assert log == ["close:dependent", "close:base"]


def test_reentrant_tick_is_rejected() -> None:
    """A hook may not re-enter the runner's tick lifecycle."""
    backend = FakeSceneBackend(num_envs=1)
    probe = _ReentrantProbe()
    runner = ComponentRunner(backend, [probe], total_steps=1)
    probe.runner = runner

    with pytest.raises(RuntimeError, match="re-entrant"):
        runner.tick()

    assert runner.ticks_done == 0


def test_tick_actions_override_replaces_the_action_owner_hook() -> None:
    """An explicit action sequence goes through the action owner's override hook."""
    backend = FakeSceneBackend(num_envs=1)
    actions: list[tuple[NamedAction, ...]] = []
    owner = _OverrideProbe(actions)
    runner = ComponentRunner(backend, [owner], total_steps=1)
    supplied = (NamedAction.zeros(1, ARTICULATION_NAME, JOINT_NAMES, "torque"),)

    result = runner.tick(actions_override=supplied)

    assert result.t == 0
    assert owner.ticks == [0]
    assert actions == [supplied]


def test_due_requests_merge_into_the_tick_reset_selection() -> None:
    """A component's post-step due request resets the named envs this tick."""
    backend = FakeSceneBackend(num_envs=2)
    probe = _DueProbe()
    runner = ComponentRunner(backend, [probe, ResetComponent()], total_steps=1)

    result = runner.tick()

    assert result.reset_env_ids == (1,)
    assert backend.contact_cache_epoch == 0


def test_runner_binds_the_action_writer_and_records_the_trace() -> None:
    """A component write goes through the runner-bound guarded writer."""
    backend = FakeSceneBackend(num_envs=1)
    probe = _WritingProbe("writer")
    runner = ComponentRunner(backend, [probe], total_steps=1, trace_limit=8)

    runner.tick()

    assert runner.action_trace is not None
    stamps = runner.action_trace.stamps
    assert len(stamps) == 1
    assert stamps[0].component == "writer"
    assert stamps[0].result == "ok"


def test_multiple_substep_components_run_in_priority_order_before_each_step() -> None:
    """Every substep writer runs in execution order before each engine step."""
    log: list[str] = []
    backend = FakeSceneBackend(num_envs=1, step_hook=lambda: log.append("backend.step"))
    low = _SubstepProbe("low", log)
    high = _SubstepProbe("high", log)
    high.priority = 10
    runner = ComponentRunner(backend, [low, high], total_steps=1, decimation=2)

    runner.tick()

    assert log == [
        "before_step:high",
        "before_step:low",
        "before_substep:high",
        "before_substep:low",
        "backend.step",
        "before_substep:high",
        "before_substep:low",
        "backend.step",
    ]
    assert low.substeps == 2
    assert high.substeps == 2
