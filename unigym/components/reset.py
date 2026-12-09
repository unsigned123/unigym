"""Reset component: compose the declared baseline episode state writes.

``ResetComponent`` owns only the state-writing half of the reset phase.  It
writes each declared articulation's spawn root and ``q0`` joint state and runs
any additional :class:`ResetStateWriter` rows in declaration order.  The runner
owns the reset/terminate decision and the sole ``backend.on_reset`` call, which
runs after every ``before_reset`` writer and before every ``after_reset`` hook.

The component's priority is deliberately very high so the declared baseline is
written first and custom writers ordered later can override it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from unigym.components.base import ComponentPhase, RunnerContext
from unigym.runtime.controllers import ArticulationRuntime
from unigym.scenes.articulation import resolve_spawn_quat

__all__ = [
    "ResetComponent",
    "ResetStateWriter",
]


@runtime_checkable
class ResetStateWriter(Protocol):
    """One additional episode-state writer composed by :class:`ResetComponent`."""

    def write_reset_state(self, ctx: RunnerContext) -> None:
        """Write this writer's state for ``ctx.env_ids`` before the backend reset."""
        ...


class ResetComponent:
    """Write spawn/joint reset state and call the canonical backend reset."""

    name = "reset"
    phase: ComponentPhase = "before_step"
    priority = 1_000_000_000
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        articulations: Mapping[str, ArticulationRuntime] | None = None,
        writers: Sequence[ResetStateWriter] = (),
    ) -> None:
        table: dict[str, ArticulationRuntime] = {}
        for name, articulation in (articulations or {}).items():
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"ResetComponent articulation names must be non-empty, got {name!r}"
                )
            if not isinstance(articulation, ArticulationRuntime):
                raise TypeError(
                    f"ResetComponent articulation {name!r} must be an "
                    f"ArticulationRuntime, got {type(articulation).__name__}"
                )
            table[name] = articulation
        if isinstance(writers, (str, bytes)) or not isinstance(writers, Sequence):
            raise TypeError(
                "ResetComponent writers must be a sequence of ResetStateWriter, "
                f"got {type(writers).__name__}"
            )
        checked: list[ResetStateWriter] = []
        for writer in writers:
            if not isinstance(writer, ResetStateWriter):
                raise TypeError(
                    "ResetComponent writers entries must expose "
                    f"write_reset_state(ctx), got {type(writer).__name__}"
                )
            checked.append(writer)
        self._articulations = table
        self._writers = tuple(checked)

    def on_tick(self, ctx: RunnerContext) -> None:
        """The reset component has no per-tick work."""
        del ctx

    def before_reset(self, ctx: RunnerContext) -> None:
        """Write the declared baseline state for the selected rows."""
        ids = np.asarray(ctx.env_ids, dtype=np.int64)
        if ids.size == 0:
            return
        self._write_articulations(ctx, ids)
        for writer in self._writers:
            writer.write_reset_state(ctx)

    def after_reset(self, ctx: RunnerContext) -> None:
        """The runner owns the canonical backend reset; no post-reset work."""
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        """The component owns no external resources."""
        del ctx

    def _write_articulations(
        self,
        ctx: RunnerContext,
        ids: np.ndarray,
    ) -> None:
        """Write every declared articulation's spawn pose and ``q0`` state."""
        zeros = np.zeros((ids.size, 3), dtype=np.float64)
        for name, articulation in self._articulations.items():
            spawn = articulation.spawn or {}
            raw_pos = spawn.get("pos", (0.0, 0.0, 0.0))
            pos = np.asarray(raw_pos, dtype=np.float64)
            if pos.shape != (3,):
                raise ValueError(f"articulation {name!r} spawn.pos must be a 3-vector, got {pos!r}")
            spawn_quat = np.asarray(resolve_spawn_quat(spawn, default_yaw=0.0), dtype=np.float64)
            if articulation.root == "free":
                ctx.backend.write_root_state(
                    ids,
                    name,
                    np.repeat(pos[None, :], ids.size, axis=0),
                    np.repeat(spawn_quat[None, :], ids.size, axis=0),
                    zeros,
                    zeros,
                )
            q0 = articulation.q0
            if q0 is None:  # pragma: no cover - construction invariant
                raise RuntimeError(f"articulation {name!r} has no q0")
            q0_values = q0.detach().to("cpu", torch.float64).numpy()
            ctx.backend.write_articulation_joint_state(
                ids,
                name,
                articulation.joint_names,
                np.repeat(q0_values[None, :], ids.size, axis=0),
                np.zeros((ids.size, len(articulation.joint_names)), dtype=np.float64),
            )
