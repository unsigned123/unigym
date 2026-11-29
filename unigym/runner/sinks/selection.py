"""Sink stop/metric capability helpers.

These are pure capability probes over a built sink; they never construct a
sink and never depend on the run layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from unigym.sink import Sink, StoppingSink

if TYPE_CHECKING:
    from collections.abc import Callable

    from unigym.runtime.bridge import MetricsSource

__all__ = ["combine_stop", "metrics_source_for", "sink_stop_when"]


def sink_stop_when(sink: Sink | None) -> Callable[[], bool] | None:
    """Return a sink's read-only stop predicate, or ``None`` when absent."""
    if isinstance(sink, StoppingSink) and callable(sink.stop_when):
        return sink.stop_when
    return None


def combine_stop(
    first: Callable[[], bool] | None,
    second: Callable[[], bool] | None,
) -> Callable[[], bool] | None:
    """OR two optional stop predicates, preserving the single-predicate object.

    Polling is read-only and short-circuits in argument order, so the first
    predicate's stop decision wins without calling the second.
    """
    if first is None:
        return second
    if second is None:
        return first
    return lambda: bool(first() or second())


def metrics_source_for(sink: Sink | None) -> MetricsSource | None:
    """Return the sink's bridge telemetry feed when it structurally declares one."""
    if sink is None:
        return None
    required = ("metrics_drain", "metrics_task", "metrics_progress")
    if not all(callable(getattr(sink, member, None)) for member in required):
        return None
    from unigym.runtime.bridge import MetricsSource

    if isinstance(sink, MetricsSource):
        return sink
    return None
