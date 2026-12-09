"""Runner layer: the component runner, external driver and sink consumers.

The runner owns rollout control flow and the backend lifecycle; sinks own
consumer-side collection recording, scoring and reporting.
See docs/contracts/runner_contract.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from unigym.sink import ResetAwareSink, Sink, StoppingSink, TerminalSink

from .base import ComponentStepResult, Runner

if TYPE_CHECKING:
    from .external import ExternalRunner
    from .sinks import CollectSink
    from .sync import ComponentRunner


def __getattr__(
    name: str,
) -> type[ComponentRunner] | type[ExternalRunner] | type[CollectSink]:
    """Resolve the concrete runner/sink classes on first access (PEP 562).

    Keeping ``ComponentRunner``, ``ExternalRunner`` and ``CollectSink`` lazy
    means importing a runner declaration does not execute ``runner.sync`` or the
    torch-backed collect sink at package import time.
    """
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


__all__ = [
    "CollectSink",
    "ComponentRunner",
    "ComponentStepResult",
    "ExternalRunner",
    "ResetAwareSink",
    "Runner",
    "Sink",
    "StoppingSink",
    "TerminalSink",
]
