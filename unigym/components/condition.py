"""Condition component: evaluate live predicates and publish runtime facts.

The component runs in ``after_step`` with ``priority = 500``: after the
observation component has published the current record values and before the
output components consume them.  It evaluates the configured
:class:`~unigym.terminations.TerminationGroup` against an
:class:`~unigym.evaluation.EnvView` built from the value store's
``runtime/record/<key>`` envelopes, so it has no direct reference to the
observation component.

Results are published through :class:`~unigym.values.ValueStore` only:

* ``runtime/alive`` -- the per-env finite/alive float mask used by the record;
* ``runtime/term_metrics`` -- the per-tick termination ratio mapping;
* ``runtime/reset_state`` -- the neutral per-env reset rows;
* ``condition/<name>`` -- a one-tick event for each predicate that fired;
* ``runtime/termination_due`` -- the reset-on-termination selection.

The component never resets, steps or closes the backend.  It exposes the
``DueRequest`` capability when ``reset_on_termination`` is enabled; the runner
retains the final due decision and the reset schedule.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import torch

from unigym._typing import JsonValue
from unigym.components.base import ComponentPhase, RunnerContext
from unigym.components.output import RUNTIME_RECORD_PREFIX, TERMINATION_DUE_VALUE
from unigym.evaluation import EnvView, EvalContext
from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime, ControlKey
from unigym.terminations import TerminationGroup
from unigym.values import ValuePayload

__all__ = [
    "ConditionComponent",
    "ConditionFrameSource",
]


@runtime_checkable
class ConditionFrameSource(Protocol):
    """Optional source of the finite-mask frame for the alive metric."""

    @property
    def obs_frame(self) -> torch.Tensor | None:
        """Return the current policy observation frame, or ``None``."""
        ...


def _require_positive_int(value: int, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive int, got {value!r}")
    return value


class ConditionComponent:
    """Evaluate conditions from published record values and publish facts."""

    name = "condition"
    phase: ComponentPhase = "after_step"
    priority = 500
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        term_group: TerminationGroup | None,
        articulations: Mapping[str, ArticulationRuntime],
        controls: Sequence[ControlRuntime],
        reset_on_termination: bool,
        num_envs: int,
        frame_source: ConditionFrameSource | None = None,
    ) -> None:
        if term_group is not None and not isinstance(term_group, TerminationGroup):
            raise TypeError(
                "ConditionComponent term_group must be a TerminationGroup or None, "
                f"got {type(term_group).__name__}"
            )
        if not isinstance(articulations, Mapping):
            raise TypeError(
                "ConditionComponent articulations must be a mapping, "
                f"got {type(articulations).__name__}"
            )
        for name, articulation in articulations.items():
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"ConditionComponent articulation names must be non-empty, got {name!r}"
                )
            if not isinstance(articulation, ArticulationRuntime):
                raise TypeError(
                    f"ConditionComponent articulation {name!r} must be an "
                    f"ArticulationRuntime, got {type(articulation).__name__}"
                )
        if isinstance(controls, (str, bytes)) or not isinstance(controls, Sequence):
            raise TypeError(
                "ConditionComponent controls must be a sequence of ControlRuntime, "
                f"got {type(controls).__name__}"
            )
        control_table: dict[ControlKey, ControlRuntime] = {}
        for control in controls:
            if not isinstance(control, ControlRuntime):
                raise TypeError(
                    "ConditionComponent controls entries must be ControlRuntime, "
                    f"got {type(control).__name__}"
                )
            key = (control.articulation, control.name)
            if key in control_table:
                raise ValueError(f"ConditionComponent control identity {key!r} is duplicated")
            control_table[key] = control
        if not isinstance(reset_on_termination, bool):
            raise TypeError(
                "ConditionComponent reset_on_termination must be a bool, "
                f"got {reset_on_termination!r}"
            )
        if frame_source is not None and not isinstance(frame_source, ConditionFrameSource):
            raise TypeError(
                "ConditionComponent frame_source must expose obs_frame or be None, "
                f"got {type(frame_source).__name__}"
            )
        self._term_group = term_group
        self._articulations = dict(articulations)
        self._controls = control_table
        self._reset_on_termination = reset_on_termination
        self._num_envs = _require_positive_int(num_envs, field="ConditionComponent num_envs")
        self._frame_source = frame_source
        self._pending_due: tuple[int, ...] = ()

    def on_tick(self, ctx: RunnerContext) -> None:
        """Evaluate this tick's conditions and publish the runtime facts."""
        num_envs = ctx.backend.settings.num_envs
        if num_envs != self._num_envs:
            raise ValueError(
                "ConditionComponent num_envs does not match the backend: "
                f"{self._num_envs} != {num_envs}"
            )
        record = self._read_record(ctx)
        terminated, detail = self._evaluate(ctx, record)
        alive = (~terminated) & self._finite_rows(record)
        term_metrics: dict[str, JsonValue] = {
            "terminated": float(terminated.float().mean().item()),
            "fallen": float(terminated.float().mean().item()),
        }
        if len(detail) > 1:
            for name, mask in detail.items():
                term_metrics[f"term_{name}"] = float(mask.float().mean().item())
        publisher = ctx.value_store.publisher(self.name)
        publisher.publish("runtime/alive", alive.to(torch.float32))
        publisher.publish("runtime/term_metrics", term_metrics)
        publisher.publish(
            "runtime/reset_state",
            [
                {"reset_index": 0, "reset_valid": None, "reset_reason": None}
                for _ in range(self._num_envs)
            ],
        )
        self._emit_condition_events(ctx, detail)
        due: tuple[int, ...] = ()
        if self._reset_on_termination:
            due = tuple(env_id for env_id in range(self._num_envs) if bool(terminated[env_id]))
            if due:
                ctx.value_store.emit(
                    self.name,
                    TERMINATION_DUE_VALUE,
                    {"env_ids": list(due), "tick": int(ctx.tick)},
                    env_ids=due,
                )
        self._pending_due = due

    def due_requests(self) -> Sequence[int]:
        """Return this tick's reset-on-termination ids once, then clear them."""
        due = self._pending_due
        self._pending_due = ()
        return due

    def on_reset(self, ctx: RunnerContext) -> None:
        """The component keeps no per-episode state to clear."""
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        """The component owns no external resources."""
        del ctx

    def _read_record(self, ctx: RunnerContext) -> dict[str, ValuePayload]:
        """Build the evaluation record from the published record envelopes."""
        record: dict[str, ValuePayload] = {}
        for name, payload in ctx.value_store.snapshot().items():
            if name.startswith(RUNTIME_RECORD_PREFIX):
                record[name[len(RUNTIME_RECORD_PREFIX) :]] = payload
        return record

    def _evaluate(
        self,
        ctx: RunnerContext,
        record: Mapping[str, ValuePayload],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate the termination group over one vector evaluation view."""
        detail: dict[str, torch.Tensor] = {}
        terminated = torch.zeros(self._num_envs, dtype=torch.bool)
        if self._term_group is None:
            return terminated, detail
        view = EnvView(
            record=record,
            obs=None,
            env_id=None,
            num_envs=self._num_envs,
            device=ctx.value_store.device,
            backend=str(ctx.backend.settings.name),
            articulations=self._articulations,
            controls=self._controls,
        )
        try:
            eval_ctx = EvalContext(env=view, t=ctx.tick)
            detail = self._term_group.check_detail(eval_ctx)
            combined = self._term_group.combine(detail)
            if combined is not None:
                terminated = combined
        finally:
            view.close()
        return terminated, detail

    def _finite_rows(self, record: Mapping[str, ValuePayload]) -> torch.Tensor:
        """Return the per-env finite mask from the adapter frame or record."""
        frame = None if self._frame_source is None else self._frame_source.obs_frame
        if frame is None:
            for payload in record.values():
                if isinstance(payload, torch.Tensor):
                    frame = payload
                    break
        if frame is None:
            return torch.ones(self._num_envs, dtype=torch.bool)
        if frame.ndim == 0:
            return torch.full(
                (self._num_envs,),
                bool(torch.isfinite(frame).all().item()),
                dtype=torch.bool,
            )
        return torch.isfinite(frame).all(dim=-1)

    def _emit_condition_events(
        self,
        ctx: RunnerContext,
        detail: Mapping[str, torch.Tensor],
    ) -> None:
        """Emit one scoped event per condition that fired for at least one env."""
        for name, mask in detail.items():
            fired = torch.nonzero(mask, as_tuple=False).reshape(-1).tolist()
            if not fired:
                continue
            ids = tuple(int(env_id) for env_id in fired)
            ctx.value_store.emit(
                self.name,
                f"condition/{name}",
                {"env_ids": list(ids), "tick": int(ctx.tick)},
                env_ids=ids,
            )
