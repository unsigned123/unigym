"""Shared test helper for a bound guarded action writer."""

from __future__ import annotations

from unigym.components import (
    ActionTrace,
    ActionWriteHook,
    ActionWritePolicy,
    ActionWriteRecorder,
    ActionWriter,
    BoundActionWriter,
)
from unigym.components.base import ComponentPhase

from tests._support.fakes.backend_contract import FakeSceneBackend


def bound_action_writer(
    backend: FakeSceneBackend,
    *,
    component: str = "action",
    tick: int = 0,
    hook: ActionWriteHook = "on_tick",
    phase: ComponentPhase = "before_step",
    trace: ActionTrace | None = None,
    policy: ActionWritePolicy = "last_wins",
) -> ActionWriter:
    """Return a facade already bound to one writing hook for direct hook tests."""
    recorder = ActionWriteRecorder(backend, policy=policy, trace=trace)
    recorder.begin_tick()
    recorder.bind(component, tick, hook, phase)
    return BoundActionWriter(recorder)
