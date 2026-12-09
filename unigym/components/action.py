"""Action components: lower joint-addressed actions to backend control writes.

The runtime action producers share one internal lowering collaborator,
:class:`ActionLowering`.  It routes each self-describing
:class:`~unigym.runtime.actions.NamedAction` column to the physical control that
owns its ``(articulation, joint)`` pair and writes only through
``ctx.action_writer``:

* native position targets for ``position_servo`` controls;
* native torque targets for ``torque`` controls;
* software PD torque through ``write_soft_joint_torque`` for ``position_pd``
  controls, both once per policy tick and again before each engine substep.

It also publishes ``action/raw``, optional ``action/command`` and one
``action/group/<articulation>/<group>`` tensor per declared authoring group so
observation/output components can consume them from the ``ValueStore``.  The
action plan and observation plan stay build-time component state; they never
enter :class:`~unigym.components.base.RunnerContext`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from unigym.backend_contract import Backend, CapabilityNotSupported, EnvIds
from unigym.components.base import ComponentPhase, RunnerContext
from unigym.runtime.action_routing import JointActionIndex
from unigym.runtime.actions import (
    NamedAction,
    OrderedActionConfig,
    OrderedActionGroup,
)
from unigym.runtime.controllers import ControlRuntime, ControlKey

__all__ = [
    "ActionComponent",
    "ActionLowering",
    "ActionSource",
    "CallerActionComponent",
    "CommandSource",
    "ControlActionComponent",
]


@runtime_checkable
class ActionSource(Protocol):
    """The build-time action source the component pulls actions from.

    ``act`` produces the raw adapter tensor (``None`` before a policy has a
    frame), ``postprocess`` turns it into joint-addressed actions, and the
    lifecycle hooks mirror the component ``on_reset``/``on_close`` phases.
    """

    def act(self, ctx: RunnerContext) -> torch.Tensor | None:
        """Return the raw action tensor for this tick, or ``None``."""
        ...

    def postprocess(
        self,
        raw: torch.Tensor | None,
        ctx: RunnerContext,
    ) -> Sequence[NamedAction]:
        """Turn the raw action into self-describing joint batches."""
        ...

    def on_reset(self, ctx: RunnerContext) -> None:
        """Clear action-source history for the reset env selection."""
        ...

    def on_close(self, ctx: RunnerContext) -> None:
        """Release action-source resources exactly once."""
        ...


@runtime_checkable
class CommandSource(Protocol):
    """The explicit command producer for ``action/command``.

    The action component owns the published name; this source owns the command
    value (for example a sampler or an adapter's self-generated command).  A
    ``None`` return means this tick has no command and the value must be
    cleared.
    """

    def command(self, ctx: RunnerContext) -> torch.Tensor | None:
        """Return the command tensor for this tick, or ``None``."""
        ...


def require_payload_tensor(
    value: torch.Tensor | None,
    *,
    field: str,
    num_envs: int,
) -> torch.Tensor | None:
    """Validate one action/command payload before any backend write."""
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{field} must be a torch.Tensor or None, got {type(value).__name__}")
    if value.ndim != 2:
        raise ValueError(f"{field} must be (num_envs, dim), got shape {tuple(value.shape)}")
    if value.shape[0] != num_envs:
        raise ValueError(
            f"{field} must have {num_envs} env rows, got {value.shape[0]} "
            f"(shape {tuple(value.shape)})"
        )
    return value


def _require_positive_int(value: int, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive int, got {value!r}")
    return value


def _require_pd_gains(
    pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None,
) -> dict[tuple[str, str], tuple[float, float]]:
    gains: dict[tuple[str, str], tuple[float, float]] = {}
    for key, value in (pd_gains or {}).items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"pd_gains key must be (articulation, joint), got {key!r}")
        articulation, joint = key
        if not isinstance(articulation, str) or not articulation:
            raise ValueError(f"pd_gains articulation must be non-empty, got {articulation!r}")
        if not isinstance(joint, str) or not joint:
            raise ValueError(f"pd_gains joint must be non-empty, got {joint!r}")
        if not isinstance(value, tuple) or len(value) != 2:
            raise ValueError(f"pd_gains[{key!r}] must be a (kp, kd) pair, got {value!r}")
        kp, kd = float(value[0]), float(value[1])
        if not math.isfinite(kp) or kp < 0.0:
            raise ValueError(f"pd_gains[{key!r}] kp must be finite and >= 0, got {kp}")
        if not math.isfinite(kd) or kd < 0.0:
            raise ValueError(f"pd_gains[{key!r}] kd must be finite and >= 0, got {kd}")
        gains[(articulation, joint)] = (kp, kd)
    return gains


def _validate_controls(
    controls: Mapping[ControlKey, ControlRuntime],
) -> dict[ControlKey, ControlRuntime]:
    if not isinstance(controls, Mapping):
        raise TypeError(
            "ActionLowering controls must be a mapping of (articulation, name) to "
            f"ControlRuntime, got {type(controls).__name__}"
        )
    table: dict[ControlKey, ControlRuntime] = {}
    for key, control in controls.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(f"control key must be (articulation, name), got {key!r}")
        articulation, name = key
        if not isinstance(articulation, str) or not articulation:
            raise ValueError(f"control articulation must be non-empty, got {articulation!r}")
        if not isinstance(name, str) or not name:
            raise ValueError(f"control name must be non-empty, got {name!r}")
        if not isinstance(control, ControlRuntime):
            raise TypeError(
                f"control {key!r} must be a ControlRuntime, got {type(control).__name__}"
            )
        if (control.articulation, control.name) != key:
            raise ValueError(
                f"control key {key!r} does not match its identity "
                f"{(control.articulation, control.name)!r}"
            )
        if control.drive not in ("position_servo", "torque", "position_pd"):
            raise NotImplementedError(
                f"control {key!r} drive {control.drive!r} is not served by ActionLowering; "
                "supported drives are ('position_servo', 'torque', 'position_pd')"
            )
        table[key] = control
    if not table:
        raise ValueError("ActionLowering requires at least one control row")
    return table


def _validate_action_groups(
    action_groups: Sequence[OrderedActionGroup],
) -> OrderedActionConfig | None:
    if isinstance(action_groups, (str, bytes)) or not isinstance(action_groups, Sequence):
        raise TypeError(
            "ActionLowering action_groups must be a sequence of OrderedActionGroup, "
            f"got {type(action_groups).__name__}"
        )
    groups = tuple(action_groups)
    for group in groups:
        if not isinstance(group, OrderedActionGroup):
            raise TypeError(
                "ActionLowering action_groups entries must be OrderedActionGroup, "
                f"got {type(group).__name__}"
            )
    if not groups:
        return None
    return OrderedActionConfig(groups)


class ActionLowering:
    """The one lowering/write/publication collaborator for action components.

    It owns control validation, joint-addressed routing, native/PD target
    lowering, guarded writes through ``ctx.action_writer`` and canonical action
    value publication.  It owns no adapter, caller, clock or backend lifecycle.
    """

    def __init__(
        self,
        *,
        controls: Mapping[ControlKey, ControlRuntime],
        action_groups: Sequence[OrderedActionGroup] = (),
        decimation: int = 1,
        pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None = None,
    ) -> None:
        """Validate controls/groups/gains once and build the joint index."""
        self._controls = _validate_controls(controls)
        self._projector = _validate_action_groups(action_groups)
        self._decimation = _require_positive_int(decimation, field="ActionLowering decimation")
        self._pd_gains = _require_pd_gains(pd_gains)
        self._joint_index = JointActionIndex.from_controls(self._controls, label="ActionLowering")
        self._owner_keys: dict[int, ControlKey] = {
            id(control): key for key, control in self._controls.items()
        }
        self._has_native_position = any(
            control.drive == "position_servo" for control in self._controls.values()
        )
        self._has_native_torque = any(
            control.drive == "torque" for control in self._controls.values()
        )
        self._has_software_pd = any(
            control.drive == "position_pd" for control in self._controls.values()
        )
        for key, control in self._controls.items():
            if control.drive != "position_pd":
                continue
            missing = [
                joint
                for joint in control.joint_names
                if (control.articulation, joint) not in self._pd_gains
            ]
            if missing:
                raise ValueError(
                    f"control {key!r} drive 'position_pd' requires explicit pd_gains "
                    f"for joints {missing}"
                )
        self._targets: dict[ControlKey, np.ndarray] | None = None
        self._actions: Sequence[NamedAction] | None = None

    @property
    def last_targets(self) -> Mapping[ControlKey, np.ndarray] | None:
        """The lowered native targets of the most recent tick, if any."""
        return self._targets

    @property
    def last_actions(self) -> Sequence[NamedAction] | None:
        """The joint-addressed actions of the most recent tick, if any."""
        return self._actions

    def require_capabilities(self, backend: Backend) -> None:
        """Fail before the producer runs when a required drive is unsupported."""
        if self._has_native_position and not backend.capabilities.native_position_control:
            raise CapabilityNotSupported(
                backend=backend.settings.name,
                capability="native_position_control",
                kind="action_component",
            )
        if self._has_native_torque and not backend.capabilities.native_torque_control:
            raise CapabilityNotSupported(
                backend=backend.settings.name,
                capability="native_torque_control",
                kind="action_component",
            )
        if self._has_software_pd and not backend.capabilities.soft_torque_control:
            raise CapabilityNotSupported(
                backend=backend.settings.name,
                capability="soft_torque_control",
                kind="action_component",
            )

    def apply(
        self,
        ctx: RunnerContext,
        *,
        raw: torch.Tensor | None,
        command: torch.Tensor | None,
        actions: Sequence[NamedAction],
        publish_command: bool,
    ) -> None:
        """Lower one tick's actions, write targets and publish canonical values.

        ``raw`` is validated before routing.  ``command`` is validated only
        when supplied.  When ``publish_command`` is false the component must
        not own ``action/command`` for this run.
        """
        targets = self._lower(ctx, actions)
        self._targets = targets
        self._actions = tuple(actions)
        self._write_native_targets(ctx, targets)
        if self._has_software_pd:
            self._write_software_pd(ctx, targets)
        self._publish(ctx, raw, command, actions, publish_command=publish_command)

    def before_substep(self, ctx: RunnerContext) -> None:
        """Rewrite software-PD torque before one engine substep."""
        if not self._has_software_pd:
            return
        targets = self._targets
        if targets is None:
            raise RuntimeError(
                "ActionLowering.before_substep requires apply to lower targets first"
            )
        self.require_capabilities(ctx.backend)
        self._write_software_pd(ctx, targets)

    def reset(self) -> None:
        """Drop the last tick's derived targets and actions."""
        self._targets = None
        self._actions = None

    def _lower(
        self,
        ctx: RunnerContext,
        actions: Sequence[NamedAction],
    ) -> dict[ControlKey, np.ndarray]:
        num_envs = ctx.backend.settings.num_envs
        routed = self._joint_index.route(actions, num_envs)
        targets = {
            key: np.zeros((num_envs, len(control.joint_names)), dtype=np.float64)
            for key, control in self._controls.items()
        }
        for column in routed:
            key = self._owner_keys.get(id(column.slot.owner))
            if key is None:
                raise RuntimeError("routed action slot has no owning control")
            values = column.entry.values.detach().to("cpu", torch.float64).numpy()
            targets[key][:, column.slot.column] = values[:, column.source_index]
        return targets

    def _scoped_rows(
        self,
        ctx: RunnerContext,
        values: np.ndarray,
    ) -> tuple[np.ndarray, EnvIds | None]:
        """Return the selected rows of a full-vector target and its write ids."""
        all_ids = tuple(range(values.shape[0]))
        if ctx.env_ids == all_ids:
            return values, None
        rows = np.asarray(ctx.env_ids, dtype=np.int64)
        selected = np.ascontiguousarray(values[rows], dtype=np.float64)
        return selected, rows

    def _write_native_targets(
        self,
        ctx: RunnerContext,
        targets: dict[ControlKey, np.ndarray],
    ) -> None:
        for key, control in self._controls.items():
            target, ids = self._scoped_rows(ctx, targets[key])
            if control.drive == "position_servo":
                ctx.action_writer.write_native_joint_position_target(
                    ids, control.articulation, control.joint_names, target
                )
            elif control.drive == "torque":
                ctx.action_writer.write_native_joint_torque_target(
                    ids, control.articulation, control.joint_names, target
                )

    def _write_software_pd(
        self,
        ctx: RunnerContext,
        targets: dict[ControlKey, np.ndarray],
    ) -> None:
        for key, control in self._controls.items():
            if control.drive != "position_pd":
                continue
            target, ids = self._scoped_rows(ctx, targets[key])
            q, qd = ctx.backend.read_articulation_joint_state(
                ids,
                control.articulation,
                joint_names=control.joint_names,
            )
            kp = np.asarray(
                [self._pd_gains[(control.articulation, joint)][0] for joint in control.joint_names],
                dtype=np.float64,
            )
            kd = np.asarray(
                [self._pd_gains[(control.articulation, joint)][1] for joint in control.joint_names],
                dtype=np.float64,
            )
            tau = kp[None, :] * (target - q) - kd[None, :] * qd
            ctx.action_writer.write_soft_joint_torque(
                ids, control.articulation, control.joint_names, tau
            )

    def _publish(
        self,
        ctx: RunnerContext,
        raw: torch.Tensor | None,
        command: torch.Tensor | None,
        actions: Sequence[NamedAction],
        *,
        publish_command: bool,
    ) -> None:
        publisher = ctx.value_store.publisher("action")
        if raw is None:
            publisher.clear("action/raw")
        else:
            publisher.publish("action/raw", raw)
        if publish_command:
            if command is None:
                publisher.clear("action/command")
            else:
                publisher.publish("action/command", command)
        if self._projector is None:
            return
        for projected in self._projector.project_groups(actions):
            group = projected.group
            publisher.publish(
                f"action/group/{group.articulation}/{group.name}",
                projected.values,
            )


class ControlActionComponent:
    """Default action component: action values -> backend control writes.

    ``on_tick`` runs in the ``before_step`` phase with ``priority = 0`` (low, so
    other pre-step adjusters may run first) and is the last control word before
    the runner's engine step.  ``before_substep`` is the structural software-PD
    substep hook; it writes only when this build has a ``position_pd`` control.
    """

    name = "action"
    phase: ComponentPhase = "before_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        controls: Mapping[ControlKey, ControlRuntime],
        action_groups: Sequence[OrderedActionGroup] = (),
        source: ActionSource,
        command_source: CommandSource | None = None,
        decimation: int = 1,
        pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None = None,
    ) -> None:
        if not isinstance(source, ActionSource):
            raise TypeError(
                "ActionComponent source must expose act/postprocess/on_reset/on_close, "
                f"got {type(source).__name__}"
            )
        if command_source is not None and not isinstance(command_source, CommandSource):
            raise TypeError(
                "ActionComponent command_source must expose command(ctx) or be None, "
                f"got {type(command_source).__name__}"
            )
        self._source = source
        self._command_source = command_source
        self._lowering = ActionLowering(
            controls=controls,
            action_groups=action_groups,
            decimation=decimation,
            pd_gains=pd_gains,
        )

    @property
    def last_targets(self) -> Mapping[ControlKey, np.ndarray] | None:
        """The lowered native targets of the most recent tick, if any."""
        return self._lowering.last_targets

    @property
    def last_actions(self) -> Sequence[NamedAction] | None:
        """The joint-addressed actions of the most recent tick, if any."""
        return self._lowering.last_actions

    def on_tick(self, ctx: RunnerContext) -> None:
        """Lower this tick's actions, write targets and publish action values."""
        self._lowering.require_capabilities(ctx.backend)
        num_envs = ctx.backend.settings.num_envs
        raw = require_payload_tensor(
            self._source.act(ctx),
            field="ActionSource.act return",
            num_envs=num_envs,
        )
        command = None
        if self._command_source is not None:
            command = require_payload_tensor(
                self._command_source.command(ctx),
                field="CommandSource.command return",
                num_envs=num_envs,
            )
        actions = self._source.postprocess(raw, ctx)
        self._lowering.apply(
            ctx,
            raw=raw,
            command=command,
            actions=actions,
            publish_command=self._command_source is not None,
        )

    def before_substep(self, ctx: RunnerContext) -> None:
        """Rewrite software-PD torque before one engine substep."""
        self._lowering.before_substep(ctx)

    def after_reset(self, ctx: RunnerContext) -> None:
        """Clear the source's per-episode action state."""
        self._lowering.reset()
        self._source.on_reset(ctx)

    def on_close(self, ctx: RunnerContext) -> None:
        """Release source-owned resources exactly once."""
        self._source.on_close(ctx)


class CallerActionComponent:
    """One-tick caller actions -> guarded backend control writes.

    ``on_tick`` runs in ``before_step`` with ``priority = 0``.  The component
    owns exactly the caller's current actions/command; it does not own the
    clock, reset policy, output or termination.  The external driver sets the
    tick's actions, calls the component runner, then clears them in a
    ``finally``.
    """

    name = "action"
    phase: ComponentPhase = "before_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        controls: Mapping[ControlKey, ControlRuntime],
        action_groups: Sequence[OrderedActionGroup] = (),
        decimation: int = 1,
        pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None = None,
    ) -> None:
        """Build the lowering collaborator for the external action component."""
        self._lowering = ActionLowering(
            controls=controls,
            action_groups=action_groups,
            decimation=decimation,
            pd_gains=pd_gains,
        )
        self._actions: tuple[NamedAction, ...] | None = None
        self._command: torch.Tensor | None = None

    def set(
        self,
        actions: Sequence[NamedAction],
        command: torch.Tensor | None = None,
    ) -> None:
        """Set the current caller tick after sequence/type validation."""
        if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
            raise TypeError(
                "CallerActionComponent actions must be a Sequence[NamedAction], got "
                f"{type(actions).__name__}"
            )
        checked: list[NamedAction] = []
        for entry in actions:
            if not isinstance(entry, NamedAction):
                raise TypeError(
                    "CallerActionComponent actions entries must be NamedAction, got "
                    f"{type(entry).__name__}"
                )
            checked.append(entry)
        if command is not None and not isinstance(command, torch.Tensor):
            raise TypeError(
                "CallerActionComponent command must be a torch.Tensor or None, got "
                f"{type(command).__name__}"
            )
        self._actions = tuple(checked)
        self._command = command

    def clear(self) -> None:
        """Clear the current caller tick."""
        self._actions = None
        self._command = None

    def on_tick(self, ctx: RunnerContext) -> None:
        """Lower and write the current caller tick; fail if none was set."""
        actions = self._actions
        if actions is None:
            raise RuntimeError("CallerActionComponent has no actions for this tick")
        self._lowering.require_capabilities(ctx.backend)
        num_envs = ctx.backend.settings.num_envs
        command = require_payload_tensor(
            self._command,
            field="CallerActionComponent command",
            num_envs=num_envs,
        )
        self._lowering.apply(
            ctx,
            raw=None,
            command=command,
            actions=actions,
            publish_command=True,
        )

    def before_substep(self, ctx: RunnerContext) -> None:
        """Rewrite software-PD torque before one engine substep."""
        self._lowering.before_substep(ctx)

    def after_reset(self, ctx: RunnerContext) -> None:
        """Clear the caller tick on reset."""
        del ctx
        self._lowering.reset()
        self.clear()

    def on_close(self, ctx: RunnerContext) -> None:
        """Clear the caller tick on close."""
        del ctx
        self._lowering.reset()
        self.clear()


#: The short name used by the component architecture plan.
ActionComponent = ControlActionComponent
