"""Runner layer: SyncRunner + external driver + sinks (consumers).

The runner owns the rollout control flow; sinks own everything
consumer-side (collection recording, scoring, reporting).
See docs/contracts/runner_contract.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from unigym._typing import JsonValue
from unigym.sink import ResetAwareSink, Sink, StoppingSink, TerminalSink

from .base import ComponentStepResult, Runner, StepResult

if TYPE_CHECKING:
    from unigym.env.backends.base import EnvBackend

    from .external import ActionFn, ExternalRunner
    from .sinks import CollectSink
    from .sync import ComponentRunner, SyncRunner


def __getattr__(
    name: str,
) -> type[SyncRunner] | type[ComponentRunner] | type[ExternalRunner] | type[CollectSink]:
    """Resolve the concrete runner/sink classes on first access (PEP 562).

    Keeping ``SyncRunner``, ``ComponentRunner``, ``ExternalRunner`` and
    ``CollectSink`` lazy means importing a runner declaration does not execute
    ``runner.sync`` or the torch-backed collect sink at package import time.
    """
    if name == "SyncRunner":
        from .sync import SyncRunner

        return SyncRunner
    if name == "ComponentRunner":
        from .sync import ComponentRunner

        return ComponentRunner
    if name == "ExternalRunner":
        from .external import ExternalRunner

        return ExternalRunner
    if name == "CollectSink":
        from .sinks import CollectSink

        return CollectSink
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _reject_unknown_options(kind: str, options: Mapping[str, JsonValue]) -> None:
    if options:
        unknown = ", ".join(sorted(options))
        raise TypeError(f"runner kind {kind!r} takes no option(s) {unknown}")


def make_runner(
    env: EnvBackend,
    kind: str,
    *,
    sync_runner: SyncRunner | None = None,
    action_fn: ActionFn | None = None,
    options: Mapping[str, JsonValue] | None = None,
) -> Runner:
    """Build a :class:`Runner` over one live env.

    ``kind`` selects the driver: ``sync`` (adapter-driven rollout) returns the
    build-owned ``sync_runner`` unchanged and ``external`` (caller-driven
    ``step``) builds a standalone :class:`ExternalRunner` over ``env``.
    ``options`` is reserved for kind-specific settings; unknown kinds and
    options fail fast.
    """
    from .external import ExternalRunner
    from .sync import SyncRunner

    runner_kinds: dict[str, type[SyncRunner] | type[ExternalRunner]] = {
        "sync": SyncRunner,
        "external": ExternalRunner,
    }
    if kind not in runner_kinds:
        known = ", ".join(sorted(runner_kinds))
        raise ValueError(f"unknown runner kind {kind!r} (known: {known})")
    extra = {} if options is None else dict(options)
    if kind == "sync":
        _reject_unknown_options(kind, extra)
        if action_fn is not None:
            raise TypeError(f"runner kind {kind!r} takes no action_fn")
        if sync_runner is None:
            raise RuntimeError(
                "runner kind 'sync' needs the build-owned sync_runner; a run has "
                "exactly one sync runner over its env"
            )
        return sync_runner
    _reject_unknown_options(kind, extra)
    if sync_runner is not None:
        raise TypeError(f"runner kind {kind!r} takes no sync_runner")
    return ExternalRunner(env, action_fn=action_fn)


__all__ = [
    "CollectSink",
    "ComponentRunner",
    "ComponentStepResult",
    "ExternalRunner",
    "ResetAwareSink",
    "Runner",
    "Sink",
    "StepResult",
    "StoppingSink",
    "SyncRunner",
    "TerminalSink",
    "make_runner",
]
