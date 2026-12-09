"""Observation component: backend reads to canonical observation envelopes.

The component runs in the ``after_step`` phase with ``priority = 1000`` so the
observation values are published before output components read them.  It reads
only through :class:`~unigym.backend_contract.Backend` and maintains the
existing typed :class:`~unigym.observation.ObservationRegistry` semantics for the
N1 robot/base leaves plus the selected ``command``/``prev_action`` slots.

Only explicitly selected ``observations.values`` are published, under
``obs/<canonical key>`` with owner ``"observation"``.  ``command`` reads the
``action/command`` value owned by the action component; a missing command is a
missing observation, not a stale one.  ``prev_action`` reads ``action/raw``.
Camera, depth, contact, object and site sources are not served by this
component; a declaration that asks for one fails at construction instead of
silently dropping it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

import torch

from unigym.backend_contract import BackendArticulation
from unigym.components.base import ComponentPhase, RunnerContext
from unigym.components.output import RUNTIME_RECORD_PREFIX
from unigym.core import quat
from unigym.observation import (
    ObservationConfig,
    ObservationRegistry,
    ObservationSchema,
)

__all__ = [
    "BackendObservationComponent",
    "ObservationComponent",
]

_UNSUPPORTED_SECTIONS = ("contact", "object", "camera", "site")


def _require_positive_int(value: int, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive int, got {value!r}")
    return value


def _selected_values(
    observations: ObservationConfig,
    values: Sequence[str] | None,
) -> tuple[str, ...]:
    if values is None:
        return observations.values
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(
            "ObservationComponent values must be a sequence of observation keys, "
            f"got {type(values).__name__}"
        )
    selected: list[str] = []
    for key in values:
        if not isinstance(key, str) or not key:
            raise ValueError(
                f"ObservationComponent values entries must be non-empty strings, got {key!r}"
            )
        selected.append(key)
    return tuple(selected)


def _store_tensor(ctx: RunnerContext, name: str) -> torch.Tensor | None:
    """Read one optional tensor value from the store, failing on non-tensors."""
    payload = ctx.value_store.get(name)
    if payload is None:
        return None
    if not isinstance(payload, torch.Tensor):
        raise TypeError(
            f"value {name!r} must carry a torch.Tensor payload, got {type(payload).__name__}"
        )
    return payload


class BackendObservationComponent:
    """Typed backend reads -> canonical ``obs/<key>`` value envelopes."""

    name = "observation"
    phase: ComponentPhase = "after_step"
    priority = 1000
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        observations: ObservationConfig,
        schema: ObservationSchema,
        num_envs: int,
        device: str | torch.device,
        values: Sequence[str] | None = None,
    ) -> None:
        if not isinstance(observations, ObservationConfig):
            raise TypeError(
                "ObservationComponent observations must be an ObservationConfig, "
                f"got {type(observations).__name__}"
            )
        if not isinstance(schema, ObservationSchema):
            raise TypeError(
                "ObservationComponent schema must be an ObservationSchema, "
                f"got {type(schema).__name__}"
            )
        for section in _UNSUPPORTED_SECTIONS:
            names = getattr(observations, section)
            if names:
                raise NotImplementedError(
                    f"ObservationComponent does not serve observations.{section}: " f"{list(names)}"
                )
        selected = _selected_values(observations, values)
        self._observations = replace(observations, values=selected)
        self._schema = schema
        self._num_envs = _require_positive_int(num_envs, field="ObservationComponent num_envs")
        self._device = torch.device(device)
        self._registry = self._new_registry()
        self._q0: dict[str, torch.Tensor] = {}

    @property
    def obs(self) -> ObservationRegistry:
        """The latest observation registry refreshed by this component."""
        return self._registry

    def _new_registry(self) -> ObservationRegistry:
        return ObservationRegistry(
            self._observations,
            self._schema,
            num_envs=self._num_envs,
            device=self._device,
        )

    def on_tick(self, ctx: RunnerContext) -> None:
        """Refresh observations from the backend and publish selected values."""
        self._refresh(ctx)
        self._publish(ctx)

    def after_reset(self, ctx: RunnerContext) -> None:
        """Refresh post-reset observations after the canonical backend reset."""
        self._refresh(ctx)
        self._publish(ctx)

    def _publish(self, ctx: RunnerContext) -> None:
        """Publish selected values plus the internal record columns."""
        publisher = ctx.value_store.publisher("observation")
        self._registry.publish_values(publisher)
        for key, value in self._registry.record().items():
            publisher.publish(f"{RUNTIME_RECORD_PREFIX}{key}", value)

    def on_close(self, ctx: RunnerContext) -> None:
        """Release no external resources; the registry is run-owned state."""
        del ctx

    def _refresh(self, ctx: RunnerContext) -> None:
        num_envs = ctx.backend.settings.num_envs
        if num_envs != self._num_envs:
            raise ValueError(
                "ObservationComponent num_envs does not match the backend: "
                f"{self._num_envs} != {num_envs}"
            )
        registry = self._new_registry()
        registry.t = int(ctx.tick)
        for name in self._observations.robot:
            self._refresh_robot(ctx, registry, name)
        # The action component owns both names; an absent value means "no
        # command/raw action this tick", and publish_values clears the selected
        # observation instead of reusing a previous tick's payload.
        if self._observations.command:
            registry.set_command(_store_tensor(ctx, "action/command"))
        if self._observations.prev_action:
            registry.set_prev_action(_store_tensor(ctx, "action/raw"))
        self._registry = registry

    def _refresh_robot(
        self,
        ctx: RunnerContext,
        registry: ObservationRegistry,
        name: str,
    ) -> None:
        descriptor = ctx.backend.articulations.get(name)
        if descriptor is None:
            raise ValueError(
                f"ObservationComponent robot {name!r} is not a backend articulation; "
                f"declared: {sorted(ctx.backend.articulations)}"
            )
        full_order = tuple(descriptor.joint_names)
        index = {joint: position for position, joint in enumerate(full_order)}
        full_names = self._schema.joint_names(f"articulation/{name}/joint_pos_rel")
        policy_names = self._schema.joint_names(f"articulation/{name}/joint_pos")
        full = full_order if full_names is None else tuple(full_names)
        policy = full if policy_names is None else tuple(policy_names)
        full_columns = self._columns(index, full, name=name, leaf="joint_pos_rel")
        policy_columns = self._columns(index, policy, name=name, leaf="joint_pos")

        positions, velocities = ctx.backend.read_articulation_joint_state(None, name)
        q = torch.as_tensor(positions, dtype=torch.float32, device=self._device)
        v = torch.as_tensor(velocities, dtype=torch.float32, device=self._device)
        q_full = q.index_select(-1, full_columns)
        v_full = v.index_select(-1, full_columns)
        q0_full = self._q0_for(name, descriptor).index_select(-1, full_columns)
        registry.set_robot(name, "joint_pos", q.index_select(-1, policy_columns))
        registry.set_robot(name, "joint_pos_rel", q_full - q0_full)
        registry.set_robot(name, "joint_vel", v.index_select(-1, policy_columns))
        registry.set_robot(name, "joint_vel_full", v_full)

        position, orientation, linear, angular = ctx.backend.read_root_state(None, name)
        base_pos = torch.as_tensor(position, dtype=torch.float32, device=self._device)
        base_quat = torch.as_tensor(orientation, dtype=torch.float32, device=self._device)
        lin = torch.as_tensor(linear, dtype=torch.float32, device=self._device)
        ang = torch.as_tensor(angular, dtype=torch.float32, device=self._device)
        rot = quat.to_rotmat(base_quat)
        rot_t = rot.transpose(-1, -2)
        registry.set_robot(name, "base_pos_w", base_pos)
        registry.set_robot(name, "base_quat_w", base_quat)
        registry.set_robot(name, "base_lin_vel_w", lin)
        registry.set_robot(name, "base_ang_vel_w", ang)
        registry.set_robot(name, "base_lin_vel_b", (rot_t @ lin.unsqueeze(-1)).squeeze(-1))
        registry.set_robot(name, "base_ang_vel_b", (rot_t @ ang.unsqueeze(-1)).squeeze(-1))
        gravity = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self._device)
        registry.set_robot(name, "gravity_b", rot_t @ gravity)
        registry.set_robot(
            name,
            "base_yaw",
            torch.atan2(rot[..., 1, 0], rot[..., 0, 0]).unsqueeze(-1),
        )

    def _columns(
        self,
        index: Mapping[str, int],
        names: tuple[str, ...],
        *,
        name: str,
        leaf: str,
    ) -> torch.Tensor:
        missing = [joint for joint in names if joint not in index]
        if missing:
            raise ValueError(
                f"observation articulation {name!r} {leaf} names unknown joints "
                f"{missing}; backend declares {list(index)}"
            )
        return torch.tensor(
            [index[joint] for joint in names], dtype=torch.int64, device=self._device
        )

    def _q0_for(self, name: str, descriptor: BackendArticulation) -> torch.Tensor:
        cached = self._q0.get(name)
        if cached is not None:
            return cached
        defaults = descriptor.default_joint_positions
        q0 = torch.as_tensor(defaults, dtype=torch.float32, device=self._device)
        self._q0[name] = q0
        return q0


#: The short name used by the component architecture plan.
ObservationComponent = BackendObservationComponent
