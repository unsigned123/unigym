"""SyncRunner owns the sync output stack; the instance shell only forwards."""

from __future__ import annotations

from types import SimpleNamespace

from tests._support.fakes.backend import FakeBackend
from tests._support.fakes.closing import RecordingClose
from unigym.adapters.manual import ManualAdapter
from unigym.run.instance import RunInstance
from unigym.runner.sync import SyncRunner
from unigym.terminations import TerminationGroup


def _runner(
    env: FakeBackend,
    *,
    sink=None,
    writer=None,
    logger=None,
    recorder=None,
    rewind_providers=None,
    stop_when=None,
) -> SyncRunner:
    return SyncRunner(
        cfg={"collect": {"steps": 1}},
        adapter=ManualAdapter(),
        sampler=None,
        term_group=TerminationGroup(),
        env=env,
        sink=sink,
        writer=writer,
        logger=logger,
        recorder=recorder,
        rewind_providers=rewind_providers,
        stop_when=stop_when,
        reset_on_termination=True,
    )


def _instance(env: FakeBackend, runner: SyncRunner) -> RunInstance:
    return RunInstance(
        spec=SimpleNamespace(backend="mujoco"),
        env=env,
        bridge=None,
        runner=runner,
    )


def test_instance_forwards_the_single_runner_output_stack() -> None:
    """Every compatibility property reads the runner-owned object, not a copy."""
    env = FakeBackend()
    sink = object()
    writer = object()
    logger = object()
    recorder = object()
    providers = [object()]

    def stop_when() -> bool:
        return False

    runner = _runner(
        env,
        sink=sink,
        writer=writer,
        logger=logger,
        recorder=recorder,
        rewind_providers=providers,
        stop_when=stop_when,
    )
    instance = _instance(env, runner)

    assert instance.adapter is runner.adapter
    assert instance.sampler is runner.sampler
    assert instance.term_group is runner.term_group
    assert runner.sink is instance.sink
    assert runner.writer is instance.writer
    assert runner.logger is instance.logger
    assert runner.recorder is instance.recorder
    assert runner.rewind_providers is instance.rewind_providers
    assert runner.stop_when is instance.stop_when
    assert instance.reset_on_termination is True


def test_close_closes_the_recorder_once_and_keeps_the_env_open() -> None:
    """Runner.close is recorder-only and idempotent; the borrowed env stays live."""
    env = FakeBackend()
    recorder = RecordingClose()
    runner = _runner(env, recorder=recorder)

    runner.close()
    runner.close()

    assert recorder.close_calls == 1
    # The env is borrowed: a closed FakeBackend would reject this reset.
    assert env.reset_all().numel() == env.num_envs
    env.close()
