"""External ``on_terminate`` notification on the explicit terminate boundary."""

from __future__ import annotations

import numpy as np
import pytest

from unigym.components.action_write import ActionWriteContextError
from unigym.components.control import ControlRequestError
from unigym.core.episode_termination import (
    EpisodeOutcome,
    Termination,
    TerminationSource,
)
from unigym.runner.sync import ComponentRunner

from tests._support.fakes.backend_contract import FakeSceneBackend


def _termination(outcome: EpisodeOutcome, code: str) -> Termination:
    return Termination(outcome=outcome, code=code, source=TerminationSource.CUSTOM)


class _OutputFinalizer:
    """A stand-in output component with the one-argument finalize hook."""

    name = "probe.output"
    phase = "after_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(self, log: list[tuple[str, object]]) -> None:
        self._log = log

    def on_tick(self, ctx) -> None:
        del ctx

    def after_reset(self, ctx) -> None:
        del ctx

    def on_close(self, ctx) -> None:
        del ctx

    def on_terminate(self, ctx) -> None:
        self._log.append(("output", ctx.env_ids))


class _ResetProbe:
    """Record the post-reset hook so the notification order is observable."""

    name = "probe.reset"
    phase = "after_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(self, log: list[tuple[str, object]]) -> None:
        self._log = log

    def on_tick(self, ctx) -> None:
        del ctx

    def after_reset(self, ctx) -> None:
        self._log.append(("reset", ctx.env_ids))

    def on_close(self, ctx) -> None:
        del ctx


class _Observer:
    """An external component that records the read-only notification."""

    name = "acme.observer"
    phase = "after_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(self, log: list[tuple[str, object]]) -> None:
        self._log = log

    def on_tick(self, ctx) -> None:
        del ctx

    def after_reset(self, ctx) -> None:
        del ctx

    def on_close(self, ctx) -> None:
        del ctx

    def on_terminate(self, ctx, env_ids, reason) -> None:
        self._log.append(("observer", (ctx.env_ids, env_ids, dict(reason))))


def _runner(components, observers) -> ComponentRunner:
    return ComponentRunner(
        FakeSceneBackend(num_envs=2),
        components,
        total_steps=0,
        initial_reset=False,
        terminate_observers=observers,
    )


def test_observer_runs_after_output_and_before_reset_with_reason() -> None:
    """Order and payload are fixed: output finalize, observer, then reset."""
    log: list[tuple[str, object]] = []
    output = _OutputFinalizer(log)
    observer = _Observer(log)
    reset = _ResetProbe(log)
    runner = _runner([observer, output, reset], [observer])
    first = _termination(EpisodeOutcome.SUCCESS, "task.success")
    second = _termination(EpisodeOutcome.FAILURE, "task.failure")

    runner.terminate([0, 1], {0: first, 1: second}, reset=True)

    assert [entry[0] for entry in log] == ["output", "observer", "reset"]
    assert log[0][1] == (0, 1)
    ctx_ids, env_ids, reason = log[1][1]
    assert ctx_ids == (0, 1)
    assert env_ids == (0, 1)
    assert reason == {0: first, 1: second}
    assert log[2][1] == (0, 1)


def test_observer_runs_without_reset_and_then_the_env_is_closed() -> None:
    """``reset=False`` still notifies, then rejects a second terminate."""
    log: list[tuple[str, object]] = []
    observer = _Observer(log)
    runner = _runner([observer], [observer])

    runner.terminate(
        [1],
        {1: _termination(EpisodeOutcome.MANUAL, "manual.stop")},
        reset=False,
    )

    assert [entry[0] for entry in log] == ["observer"]
    with pytest.raises(ValueError, match="already closed"):
        runner.terminate(
            [1],
            {1: _termination(EpisodeOutcome.MANUAL, "manual.stop")},
            reset=False,
        )


class _ControlMisuseObserver(_Observer):
    def on_terminate(self, ctx, env_ids, reason) -> None:
        ctx.control_requests.request_terminal(env_ids)


class _ActionMisuseObserver(_Observer):
    def on_terminate(self, ctx, env_ids, reason) -> None:
        ctx.action_writer.write_native_joint_position_target(
            list(env_ids), "arm", ["shoulder"], np.zeros((len(env_ids), 1))
        )


def test_control_request_from_a_notification_is_rejected() -> None:
    """The notification window cannot request a control change."""
    observer = _ControlMisuseObserver([])
    runner = _runner([observer], [observer])

    with pytest.raises(ControlRequestError, match="only valid during"):
        runner.terminate(
            [0],
            {0: _termination(EpisodeOutcome.MANUAL, "manual.stop")},
            reset=False,
        )


def test_action_write_from_a_notification_is_rejected() -> None:
    """The notification window cannot mutate control targets."""
    observer = _ActionMisuseObserver([])
    runner = _runner([observer], [observer])

    with pytest.raises(ActionWriteContextError, match="unbound"):
        runner.terminate(
            [0],
            {0: _termination(EpisodeOutcome.MANUAL, "manual.stop")},
            reset=False,
        )


def test_reason_mapping_is_read_only() -> None:
    """The notification cannot mutate the caller's termination mapping."""

    class _MutatingObserver(_Observer):
        def on_terminate(self, ctx, env_ids, reason) -> None:
            reason[99] = _termination(EpisodeOutcome.MANUAL, "manual.stop")

    observer = _MutatingObserver([])
    runner = _runner([observer], [observer])

    with pytest.raises(TypeError):
        runner.terminate(
            [0],
            {0: _termination(EpisodeOutcome.MANUAL, "manual.stop")},
            reset=False,
        )


def test_observer_must_be_one_of_the_registered_components() -> None:
    """A notification observer cannot be an unregistered object."""
    observer = _Observer([])

    with pytest.raises(ValueError, match="registered components"):
        ComponentRunner(
            FakeSceneBackend(num_envs=1),
            [],
            total_steps=0,
            terminate_observers=[observer],
        )
