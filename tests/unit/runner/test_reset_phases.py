"""Locked reset order: before_reset writers -> runner backend reset -> after_reset."""

from __future__ import annotations

import pytest

from unigym.components import RESET_DUE_VALUE, RunnerContext
from unigym.components.base import ComponentPhase
from unigym.components.output import TERMINATION_DUE_VALUE
from unigym.components.reset import ResetComponent
from unigym.runner.sync import ComponentRunner

from tests._support.fakes.backend_contract import FakeSceneBackend


class _ResetLogBackend(FakeSceneBackend):
    """Fake backend that records every canonical reset call."""

    def __init__(self, log: list[str], *, num_envs: int = 1) -> None:
        super().__init__(num_envs=num_envs)
        self._log = log
        self.resets: list[tuple[int, ...]] = []

    def on_reset(self, env_ids) -> None:
        self.resets.append(tuple(int(env_id) for env_id in env_ids))
        self._log.append("backend.on_reset")
        super().on_reset(env_ids)


class _PhaseProbe:
    """A component that records both reset phases and can fail before reset."""

    def __init__(
        self,
        log: list[str],
        *,
        phase: ComponentPhase = "before_step",
        fail_before: bool = False,
    ) -> None:
        self.name = "probe"
        self.phase = phase
        self.priority = 0
        self.requires: tuple[str, ...] = ()
        self.may_request_terminal = True
        self._log = log
        self._fail_before = fail_before

    def on_tick(self, ctx: RunnerContext) -> None:
        ctx.control_requests.request_terminal((0,))

    def before_reset(self, ctx: RunnerContext) -> None:
        self._log.append("before_reset")
        if self._fail_before:
            raise RuntimeError("before_reset failed")

    def after_reset(self, ctx: RunnerContext) -> None:
        self._log.append("after_reset")

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


def test_reset_runs_writers_then_one_backend_reset_then_after_reset() -> None:
    """The runner is the sole backend.on_reset caller and clears due facts after."""
    log: list[str] = []
    backend = _ResetLogBackend(log)
    probe = _PhaseProbe(log, phase="after_step")
    runner = ComponentRunner(
        backend,
        [probe, ResetComponent()],
        total_steps=1,
    )
    runner.start()
    log.clear()
    backend.resets.clear()

    result = runner.tick()

    assert result.reset_env_ids == (0,)
    assert log == ["before_reset", "backend.on_reset", "after_reset"]
    assert backend.resets == [(0,)]
    assert runner.values.latest(RESET_DUE_VALUE) is None
    assert runner.values.latest(TERMINATION_DUE_VALUE) is None


def test_before_reset_failure_leaves_the_backend_unreset() -> None:
    """A before_reset error aborts before the runner's canonical reset."""
    log: list[str] = []
    backend = _ResetLogBackend(log)
    probe = _PhaseProbe(log, phase="after_step", fail_before=True)
    runner = ComponentRunner(backend, [probe, ResetComponent()], total_steps=1)

    with pytest.raises(RuntimeError, match="before_reset failed"):
        runner.tick()

    assert log == ["before_reset"]
    assert backend.resets == []
    assert runner.ticks_done == 0


def test_explicit_reset_uses_the_same_backend_ownership() -> None:
    """An explicit reset normalizes ids and calls the backend once."""
    log: list[str] = []
    backend = _ResetLogBackend(log, num_envs=3)
    runner = ComponentRunner(backend, [ResetComponent()], total_steps=1)
    runner.start()
    log.clear()
    backend.resets.clear()

    result = runner.reset([2, 0])

    assert result.reset_env_ids == (0, 2)
    assert log == ["backend.on_reset"]
    assert backend.resets == [(0, 2)]
