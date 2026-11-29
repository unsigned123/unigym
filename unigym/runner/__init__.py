"""Runner layer: SyncRunner + external/gym drivers + sinks (consumers).

The runner owns the rollout control flow; sinks own everything
consumer-side (collection recording, scoring, reporting).
See docs/contracts/runner_contract.md.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, TypeGuard

from unigym._typing import JsonValue
from unigym.sink import ResetAwareSink, RewindAwareSink, Sink, StoppingSink, TerminalSink

from .base import Runner, StepResult
from .external import ActionFn, ExternalRunner
from .gym import GymEnvRunner, GymRunner, GymVectorRunner
from .sinks import CollectSink
from .sync import SyncRunner

if TYPE_CHECKING:
    from unigym.env.backends.base import EnvBackend
    from unigym.run.instance import RunInstance

_RUNNER_KINDS: dict[
    str,
    type[SyncRunner] | type[ExternalRunner] | type[GymEnvRunner] | type[GymVectorRunner],
] = {
    "sync": SyncRunner,
    "external": ExternalRunner,
    "gym": GymEnvRunner,
    "gym_vector": GymVectorRunner,
}


def _is_callable(value: object) -> TypeGuard[Callable[..., object]]:
    """Narrow one option value to a callable at the runner boundary."""
    return callable(value)


def _callable_option(options: dict[str, JsonValue], key: str) -> Callable[..., object] | None:
    """Pop one optional callable option and fail fast on a wrong type."""
    value = options.pop(key, None)
    if value is None:
        return None
    if not _is_callable(value):
        raise TypeError(f"runner option {key!r} must be callable, got {type(value).__name__}")
    return value


def _max_steps_option(options: dict[str, JsonValue]) -> int | None:
    """Pop the optional gym step budget and fail fast on a wrong type."""
    value = options.pop("max_steps", None)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"runner option 'max_steps' must be an int, got {type(value).__name__}")
    return value


def _reject_unknown_options(kind: str, options: Mapping[str, JsonValue]) -> None:
    if options:
        unknown = ", ".join(sorted(options))
        raise TypeError(f"runner kind {kind!r} takes no option(s) {unknown}")


def make_runner(
    env: EnvBackend,
    kind: str = "sync",
    *,
    sync_runner: SyncRunner | None = None,
    action_fn: ActionFn | None = None,
    instance: RunInstance | None = None,
    options: Mapping[str, JsonValue] | None = None,
) -> Runner:
    """Build a :class:`Runner` over one live env.

    ``kind`` selects the driver: ``sync`` (adapter-driven rollout) returns the
    build-owned ``sync_runner`` unchanged, ``external`` (caller-driven
    ``step``) builds a standalone :class:`ExternalRunner` over ``env``, and
    the transitional ``gym`` / ``gym_vector`` facades still need the live
    ``instance``.  ``options`` carries the gym-only ``reward_fn`` /
    ``max_steps``; unknown kinds and options fail fast.
    """
    if kind not in _RUNNER_KINDS:
        known = ", ".join(sorted(_RUNNER_KINDS))
        raise ValueError(f"unknown runner kind {kind!r} (known: {known})")
    extra = {} if options is None else dict(options)
    if kind == "sync":
        _reject_unknown_options(kind, extra)
        if action_fn is not None or instance is not None:
            raise TypeError(f"runner kind {kind!r} takes no action_fn/instance")
        if sync_runner is None:
            raise RuntimeError(
                "runner kind 'sync' needs the build-owned sync_runner; a run has "
                "exactly one sync runner over its env"
            )
        return sync_runner
    if kind == "external":
        _reject_unknown_options(kind, extra)
        if sync_runner is not None or instance is not None:
            raise TypeError(f"runner kind {kind!r} takes no sync_runner/instance")
        return ExternalRunner(env, action_fn=action_fn)
    if instance is None:
        raise RuntimeError(
            f"runner kind {kind!r} needs the transitional instance=... input; "
            "the gym facades are removed in the next phase"
        )
    reward_fn = _callable_option(extra, "reward_fn")
    max_steps = _max_steps_option(extra)
    _reject_unknown_options(kind, extra)
    if kind == "gym":
        return GymEnvRunner.from_instance(
            instance, reward_fn=reward_fn, action_fn=action_fn, max_steps=max_steps
        )
    return GymVectorRunner.from_instance(instance, reward_fn=reward_fn, action_fn=action_fn)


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
