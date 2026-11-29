"""Runner layer: SyncRunner + external/gym drivers + sinks (consumers).

The runner owns the rollout control flow; sinks own everything
consumer-side (collection recording, scoring, reporting).
See docs/contracts/runner_contract.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from unigym.sink import ResetAwareSink, RewindAwareSink, Sink, StoppingSink, TerminalSink

from .base import Runner, StepResult
from .external import ExternalRunner
from .gym import GymEnvRunner, GymRunner, GymVectorRunner
from .sinks import CollectSink
from .sync import SyncRunner

if TYPE_CHECKING:
    from unigym.run.instance import RunInstance

_RUNNER_KINDS: dict[
    str,
    type[SyncRunner] | type[GymEnvRunner] | type[GymVectorRunner],
] = {
    "sync": SyncRunner,
    "external": ExternalRunner,
    "gym": GymEnvRunner,
    "gym_vector": GymVectorRunner,
}


def make_runner(
    # Driver options are genuinely heterogeneous (each runner kind forwards
    # its own set to a different factory), so the channel is intentionally
    # arbitrary.
    instance: RunInstance,
    kind: str = "sync",
    **kwargs: Any,
) -> Runner:
    """Build a :class:`Runner` for one live :class:`RunInstance` (v097).

    ``kind`` selects the driver: ``sync`` (adapter-driven rollout),
    ``external`` (user-driven ``step``, ``action_fn`` optional), ``gym``
    (single-env Gymnasium ``Env``: ``reset``/``step``; ``reward_fn`` /
    ``action_fn`` / ``max_steps`` forwarded) or ``gym_vector`` (batched
    Gymnasium ``VectorEnv`` with SameStep autoreset; ``reward_fn`` /
    ``action_fn`` forwarded).  Unknown kinds fail fast and name the known
    set.
    """
    if kind not in _RUNNER_KINDS:
        known = ", ".join(sorted(_RUNNER_KINDS))
        raise ValueError(f"unknown runner kind {kind!r} (known: {known})")
    if kind == "sync":
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"runner kind {kind!r} takes no options (got: {unknown})")
        runner = instance.runner
        if runner is None:
            raise RuntimeError("the RunInstance has no build-owned sync runner")
        return runner
    if kind == "external":
        return ExternalRunner.from_instance(instance, **kwargs)
    if kind == "gym":
        return GymEnvRunner.from_instance(instance, **kwargs)
    return GymVectorRunner.from_instance(instance, **kwargs)


__all__ = [
    "CollectSink",
    "ExternalRunner",
    "GymEnvRunner",
    "GymRunner",
    "GymVectorRunner",
    "ResetAwareSink",
    "RewindAwareSink",
    "Runner",
    "Sink",
    "StepResult",
    "StoppingSink",
    "SyncRunner",
    "TerminalSink",
    "make_runner",
]
