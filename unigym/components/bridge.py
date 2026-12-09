"""Bridge output component: mount the runtime bridge as an output component.

The bridge is a build-owned runtime resource (SHM status, frame slots, command
serving and the debug console).  This component gives it the same
``on_tick``/``on_reset``/``on_close`` lifecycle as every other output
component, translating the collect record and the run's due facts from the
value store into the bridge's per-step document.

The component owns no physics and never writes the backend.  It reads the
record assembled by the collect output component in the same phase (the
collect component has a higher priority) and the shared runtime facts published
by the termination/runtime-facts component.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import torch

from unigym._typing import JsonValue
from unigym.components.base import ComponentPhase, RunnerContext
from unigym.components.output import (
    RUNTIME_TERM_METRICS_VALUE,
    CollectOutputComponent,
    read_due_ids,
)
from unigym.values import ValueStore

__all__ = ["BridgeOutputComponent", "BridgeRuntime"]


@runtime_checkable
class BridgeRuntime(Protocol):
    """The build-owned bridge surface the output component drives."""

    shutdown_requested: bool

    def on_step(self, t: int, bundle: Mapping[str, object]) -> None:
        """Publish one step into the bridge."""
        ...

    def on_episode_end(self, env_ids: torch.Tensor, bundle: Mapping[str, object]) -> None:
        """Publish the ending episode facts into the bridge."""
        ...

    def on_run_end(self) -> dict[str, JsonValue]:
        """Flush the bridge and return its close summary."""
        ...


def _term_metrics(store: ValueStore) -> dict[str, JsonValue] | None:
    """Read the optional per-step term metric mapping."""
    payload = store.get(RUNTIME_TERM_METRICS_VALUE)
    if payload is None:
        return None
    if isinstance(payload, torch.Tensor) or not isinstance(payload, Mapping):
        raise TypeError(
            f"value {RUNTIME_TERM_METRICS_VALUE!r} must carry a JSON object, got "
            f"{type(payload).__name__}"
        )
    return dict(payload)


class BridgeOutputComponent:
    """Drive the runtime bridge from the collect output and runtime facts.

    ``on_tick`` runs after the collect component (lower priority), so
    ``collect.last_record`` is the current tick's just-appended record.  The
    bridge receives only borrowed step data; it owns its SHM resources and
    closes them exactly once through ``on_run_end``.
    """

    name: str = "output:bridge"
    phase: ComponentPhase = "after_step"
    priority: int = -1000
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        bridge: BridgeRuntime,
        collect: CollectOutputComponent,
        num_envs: int,
        device: str | torch.device,
    ) -> None:
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError(f"bridge output num_envs must be a positive int, got {num_envs!r}")
        if not isinstance(bridge, BridgeRuntime):
            raise TypeError(
                "bridge output requires a BridgeRuntime, got " f"{type(bridge).__name__}"
            )
        if not isinstance(collect, CollectOutputComponent):
            raise TypeError(
                "bridge output requires a CollectOutputComponent, got " f"{type(collect).__name__}"
            )
        self._bridge = bridge
        self._collect = collect
        self._num_envs = num_envs
        self._device = torch.device(device)
        self._last_bundle: dict[str, object] | None = None
        self._closed = False

    def on_tick(self, ctx: RunnerContext) -> None:
        """Publish the current tick and finalize any due episode."""
        bundle = self._bundle(ctx)
        self._bridge.on_step(int(ctx.tick), bundle)
        due = read_due_ids(ctx.value_store, num_envs=self._num_envs)
        if due:
            self._bridge.on_episode_end(
                torch.tensor(due, dtype=torch.int64, device=self._device),
                bundle,
            )
        self._last_bundle = bundle

    def on_terminate(self, ctx: RunnerContext) -> None:
        """Forward an explicit terminate boundary to the bridge."""
        ids = tuple(ctx.env_ids)
        if not ids:
            return
        bundle = self._last_bundle
        if bundle is None:
            bundle = self._bundle(ctx)
        self._bridge.on_episode_end(
            torch.tensor(ids, dtype=torch.int64, device=self._device),
            bundle,
        )

    def on_reset(self, ctx: RunnerContext) -> None:
        """The bridge keeps no per-episode state that a reset must clear."""
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        """Flush and close the bridge exactly once."""
        del ctx
        if self._closed:
            return
        self._closed = True
        self._bridge.on_run_end()

    def stop_when(self) -> bool:
        """Treat a bridge shutdown request as the runner's early stop."""
        return bool(self._bridge.shutdown_requested)

    def _bundle(self, ctx: RunnerContext) -> dict[str, object]:
        """Build the bridge's borrowed per-step document."""
        record = self._collect.last_record
        bundle: dict[str, object] = {
            "t": int(ctx.tick),
            "record": dict(record) if record is not None else {},
        }
        metrics = _term_metrics(ctx.value_store)
        if metrics is not None:
            bundle["term_metrics"] = metrics
        return bundle
