"""The external runner is a standalone env driver: no policy/output stack."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
import torch

from tests._support.fakes.backend import ARTICULATION_NAME, FakeBackend
from unigym.runner.base import StepResult
from unigym.runner.external import ExternalRunner
from unigym.runner.sync import SyncRunner
from unigym.runtime.actions import NamedAction


def _actions(value: float = 0.0, num_envs: int = 1) -> tuple[NamedAction, ...]:
    return (
        NamedAction(
            ARTICULATION_NAME,
            torch.full((num_envs, 1), value, dtype=torch.float32),
            ("shoulder",),
            "position",
        ),
    )


class _CommandRecorder(FakeBackend):
    """FakeBackend that records the exact ``cmd`` argument handed to ``step``."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.commands: list[torch.Tensor | None] = []

    def step(
        self,
        actions: Sequence[NamedAction],
        raw_action: torch.Tensor | None = None,
        cmd: torch.Tensor | None = None,
    ):
        self.commands.append(cmd)
        return super().step(actions, raw_action=raw_action, cmd=cmd)


def test_external_runner_is_not_a_sync_runner() -> None:
    """The driver shares the structural protocol only, not the class tree."""
    env = FakeBackend()
    try:
        runner = ExternalRunner(env)
        assert not isinstance(runner, SyncRunner)
    finally:
        env.close()


def test_external_runner_has_no_policy_or_output_stack() -> None:
    """Adapter/termination/sink/writer/recorder/value/replay state is gone."""
    env = FakeBackend()
    try:
        runner = ExternalRunner(env)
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
            "rewind_providers",
            "stop_when",
        ):
            assert not hasattr(runner, forbidden), forbidden
    finally:
        env.close()


def test_step_forwards_the_command_to_env_step() -> None:
    """The caller's command tensor reaches ``env.step(..., cmd=...)`` verbatim."""
    env = _CommandRecorder()
    command = torch.tensor([[0.25]], dtype=torch.float32)
    try:
        result = ExternalRunner(env).step(_actions(0.1), command=command)
        assert env.commands == [command]
        assert result.t == 0
        assert result.terminated is None
    finally:
        env.close()


def test_step_does_not_auto_reset_a_due_row() -> None:
    """A backend-prepared due row is reported, never reset by the runner."""
    env = FakeBackend(due_rows=(0,))
    try:
        runner = ExternalRunner(env)
        result = runner.step(_actions(0.1))

        assert result.reset_env_ids.tolist() == [0]
        assert result.terminated is None
        assert env.record()["episode_id"].tolist() == [0]
        assert env.record()["time_in_episode"].tolist() == [1.0]
        assert runner.ticks_done == 1
    finally:
        env.close()


def test_tick_requires_explicit_actions() -> None:
    """There is no adapter clock: ``tick(None)`` is a teaching error."""
    env = FakeBackend()
    try:
        runner = ExternalRunner(env)
        with pytest.raises(RuntimeError, match="actions"):
            runner.tick()
        with pytest.raises(RuntimeError, match="actions"):
            runner.tick(None)
        assert runner.ticks_done == 0
    finally:
        env.close()


def test_reset_returns_a_step_result_without_advancing_the_clock() -> None:
    """Reset runs the env chain and reports ids; it is not a tick."""
    env = FakeBackend(num_envs=2)
    try:
        runner = ExternalRunner(env)
        result = runner.reset([1])

        assert isinstance(result, StepResult)
        assert result.reset_env_ids.tolist() == [1]
        assert result.terminated is None
        assert env.record()["episode_id"].tolist() == [0, 1]
        assert runner.ticks_done == 0

        runner.step(_actions(0.1, num_envs=2))
        assert runner.ticks_done == 1
        all_rows = runner.reset()
        assert all_rows.reset_env_ids.tolist() == [0, 1]
        assert runner.ticks_done == 1
    finally:
        env.close()


def test_close_is_a_noop_and_the_env_stays_usable() -> None:
    """The env is borrowed by the runner and owned by ``Run``."""
    env = FakeBackend()
    try:
        runner = ExternalRunner(env)
        runner.close()
        runner.step(_actions(0.1))
        assert runner.ticks_done == 1
    finally:
        env.close()


def test_run_requires_action_fn() -> None:
    """A manual runner has no rollout source without ``action_fn``."""
    env = FakeBackend()
    try:
        with pytest.raises(RuntimeError, match="action_fn"):
            ExternalRunner(env).run(stop_when=lambda: True)
    finally:
        env.close()


def test_run_requires_an_explicit_stop_when() -> None:
    """With an action_fn, ``run`` still refuses a hidden step budget."""
    env = FakeBackend()
    try:
        runner = ExternalRunner(env, action_fn=lambda _t: _actions(0.1))
        with pytest.raises(RuntimeError, match="stop_when"):
            runner.run()
    finally:
        env.close()


def test_run_drives_action_fn_until_stop_and_has_no_sink_summary() -> None:
    """The loop calls ``action_fn(t)`` and returns an empty mapping."""
    env = FakeBackend()
    seen: list[int] = []

    def action_fn(t: int) -> tuple[NamedAction, ...]:
        seen.append(t)
        return _actions(0.1 * (t + 1))

    def stop_when() -> bool:
        return len(seen) >= 3

    try:
        runner = ExternalRunner(env, action_fn=action_fn)
        summary = runner.run(stop_when=stop_when)

        assert summary == {}
        assert seen == [0, 1, 2]
        assert runner.ticks_done == 3
    finally:
        env.close()
