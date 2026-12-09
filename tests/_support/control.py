"""Shared test helper for a bound control-request channel."""

from __future__ import annotations

from unigym.components import BoundControlRequestChannel, ControlRequestKind
from unigym.values import ValueStore


def bound_control_requests(
    store: ValueStore,
    *,
    component: str = "test",
    capabilities: frozenset[ControlRequestKind] = frozenset(),
) -> BoundControlRequestChannel:
    """Return a channel bound to one test component."""
    return BoundControlRequestChannel(store, component, capabilities)
