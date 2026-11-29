"""SyncRunner owns the sync output stack; Run stores no second copy."""

from __future__ import annotations

from tests._support.fakes.backend import FakeBackend
from tests._support.fakes.closing import RecordingClose
from unigym.adapters.manual import ManualAdapter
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


def test_runner_owns_the_single_output_stack() -> None:
    """Every output/control face lives on the one runner, not a Run copy."""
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
    assert runner.adapter is not None
    assert runner.sampler is None
    assert runner.term_group is not None
    assert runner.sink is sink
    assert runner.writer is writer
    assert runner.logger is logger
    assert runner.recorder is recorder
    assert runner.rewind_providers is providers
    assert runner.stop_when is stop_when
    assert runner.reset_on_termination is True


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
