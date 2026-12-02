"""NeutralEnv: the minimal ``EnvBackend`` over the neutral ``Backend``.

NeutralEnv is a thin adapter.  It owns policy timing, action routing, the
observation registry and episode bookkeeping.  Every engine fact is read or
written through :class:`unigym.backend_contract.Backend`; no MuJoCo object,
compiled address or legacy ``mjData`` reaches this module.

N1 scope is one articulation with joint/root state, explicit position/torque
control and base/joint observations.  Everything outside that scope fails fast
at construction instead of degrading silently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import torch

from unigym.backend_contract import (
    Backend,
    BackendCapabilities,
    normalize_env_ids,
)
from unigym.core import quat
from unigym.env.backends.base import (
    EnvStep,
    Record,
    normalize_state_env_ids,
    normalize_state_quat,
    validate_state_tensor,
)
from unigym.env.obs import (
    ObservationConfig,
    ObservationRegistry,
    build_observation_schema,
)
from unigym.runtime.action_routing import JointActionIndex
from unigym.runtime.actions import NamedAction, OrderedActionGroup
from unigym.runtime.controllers import (
    ArticulationRuntime,
    ControlRuntime,
    ControlSet,
)
from unigym.runtime.controls import CONTROL_DRIVES, target_for_drive
from unigym.scenes.articulation import resolve_spawn_quat

__all__ = ["NeutralEnv"]


def _require_decimation(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"decimation must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"decimation must be >= 1, got {value}")
    return value


def _vec3(value: object, field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,):
        raise ValueError(f"{field} must be a 3-vector, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{field} must be finite, got {array!r}")
    return array


def _cpu_env_ids(
    env_ids: Sequence[int] | torch.Tensor | None,
) -> Sequence[int] | np.ndarray | None:
    """Bridge torch env selections to the engine-free numpy contract."""
    if env_ids is None:
        return None
    if isinstance(env_ids, torch.Tensor):
        return env_ids.detach().to("cpu").numpy()
    return env_ids


class NeutralEnv:
    """Minimal engine-neutral environment over one ``Backend``."""

    def __init__(
        self,
        backend: Backend,
        *,
        articulations: Mapping[str, ArticulationRuntime],
        controls: Sequence[ControlRuntime],
        observations: ObservationConfig,
        decimation: int,
        pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None = None,
        device: str = "cpu",
        action_groups: Sequence[OrderedActionGroup] = (),
        control_plan: ControlSet | None = None,
    ) -> None:
        if not isinstance(backend, Backend):
            raise TypeError(f"NeutralEnv requires a Backend, got {type(backend).__name__}")
        if torch.device(device).type != "cpu":
            raise NotImplementedError(
                f"NeutralEnv serves the CPU backend contract only, got device {device!r}"
            )
        self._backend = backend
        self.device = "cpu"
        self.num_envs = backend.settings.num_envs
        if self.num_envs <= 0:
            raise ValueError(f"backend num_envs must be positive, got {self.num_envs}")
        if not backend.capabilities.state_write:
            raise NotImplementedError(
                "NeutralEnv requires backend state_write for reset and state writes"
            )
        if self.num_envs > 1 and not backend.capabilities.multi_env:
            raise NotImplementedError(
                "NeutralEnv requires backend multi_env for num_envs > 1 "
                f"(got num_envs={self.num_envs})"
            )
        self._decimation = _require_decimation(decimation)
        self.step_dt = self._decimation * backend.settings.physics_dt
        if not math.isfinite(self.step_dt) or self.step_dt <= 0.0:
            raise ValueError(f"step_dt must be finite and positive, got {self.step_dt!r}")

        if len(articulations) != 1:
            raise NotImplementedError(
                "NeutralEnv N1 supports exactly one articulation; got " f"{sorted(articulations)}"
            )
        authored = next(iter(articulations.values()))
        descriptor = backend.articulations.get(authored.name)
        if descriptor is None:
            raise ValueError(
                f"backend has no articulation {authored.name!r}; "
                f"declared: {sorted(backend.articulations)}"
            )
        self._full_joint_names = tuple(descriptor.joint_names)

        self.controls, self._body_control = self._validate_controls(
            controls,
            articulation=authored.name,
            full_joint_names=self._full_joint_names,
            capabilities=backend.capabilities,
            pd_gains=pd_gains,
        )
        self._policy_joint_names = tuple(self._body_control.joint_names)
        self._policy_columns = self._resolve_policy_columns(
            self._policy_joint_names, self._full_joint_names
        )
        self.perm_il2pol = self._policy_columns
        self.perm_pol2il = torch.argsort(self._policy_columns)

        joint_limits = descriptor.joint_limits
        if joint_limits is None:
            token_limits: tuple[torch.Tensor, torch.Tensor] | None = None
        else:
            lower = torch.as_tensor(joint_limits[0], dtype=torch.float32)[self._policy_columns]
            upper = torch.as_tensor(joint_limits[1], dtype=torch.float32)[self._policy_columns]
            token_limits = (
                lower.unsqueeze(0).expand(self.num_envs, -1).clone(),
                upper.unsqueeze(0).expand(self.num_envs, -1).clone(),
            )
        self.policy_joint_pos_limits = token_limits
        self.articulations: dict[str, ArticulationRuntime] = {
            authored.name: replace(
                authored,
                joint_names=self._full_joint_names,
                q0=torch.as_tensor(descriptor.default_joint_positions, dtype=torch.float32),
                root="free" if descriptor.root_body is not None else "fixed",
                base_body=descriptor.root_body or "",
                joint_pos_limits=token_limits,
            )
        }
        self._articulation = self.articulations[authored.name]

        self._validate_observations(observations, articulation=authored.name)
        self.observations = observations
        self.obs = ObservationRegistry(
            observations,
            build_observation_schema(
                observations,
                full_joint_names={authored.name: self._full_joint_names},
                policy_joint_names={authored.name: self._policy_joint_names},
                include_applied_torque=False,
            ),
            num_envs=self.num_envs,
            device=self.device,
        )

        self._joint_index = JointActionIndex.from_controls(self.controls, label="NeutralEnv")
        self._owner_keys = {
            id(control): (control.articulation, control.name) for control in self.controls.values()
        }
        self.action_groups = tuple(action_groups)
        self.control_plan = control_plan
        self._pd_gains = self._normalize_pd_gains(pd_gains)
        self._has_native_position = any(
            control.drive == "position_servo" for control in self.controls.values()
        )
        self._has_native_torque = any(
            control.drive == "torque" for control in self.controls.values()
        )
        self._has_software_pd = any(
            control.drive == "position_pd" for control in self.controls.values()
        )
        self.capabilities = BackendCapabilities(
            multi_env=backend.capabilities.multi_env,
            state_write=True,
            native_position_control=self._has_native_position,
            native_velocity_control=False,
            native_torque_control=self._has_native_torque,
            soft_torque_control=self._has_software_pd,
            camera_read=False,
            camera_rgb=False,
            camera_depth=False,
            contact_body_read=False,
            contact_read=False,
            contact_detail_read=False,
            contact_moment_read=False,
            contact_constraint_read=False,
            contact_wrench_read=False,
            jacobian_read=False,
            geometry_read=False,
            props=False,
            model_edit=False,
            native_handle=False,
        )

        spawn = authored.spawn or {}
        raw_pos = spawn.get("pos", (0.0, 0.0, 0.0))
        self._spawn_pos = _vec3(raw_pos, "articulation spawn.pos")
        self._spawn_quat = np.asarray(resolve_spawn_quat(spawn, default_yaw=0.0), dtype=np.float64)

        self._t = 0
        self._episode_id = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)
        self._time_in_episode = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._closed = False
        self._stepping = False

        self.reset_all()

    # ------------------------------------------------------------------ #
    # construction validation
    # ------------------------------------------------------------------ #
    def _validate_controls(
        self,
        controls: Sequence[ControlRuntime],
        *,
        articulation: str,
        full_joint_names: tuple[str, ...],
        capabilities: BackendCapabilities,
        pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None,
    ) -> tuple[dict[tuple[str, str], ControlRuntime], ControlRuntime]:
        table: dict[tuple[str, str], ControlRuntime] = {}
        full = set(full_joint_names)
        for control in controls:
            if not isinstance(control, ControlRuntime):
                raise TypeError(
                    "controls entries must be ControlRuntime, got " f"{type(control).__name__}"
                )
            key = (control.articulation, control.name)
            if key in table:
                raise ValueError(f"control identity {key!r} is declared more than once")
            if control.articulation != articulation:
                raise NotImplementedError(
                    f"control {key!r} names articulation {control.articulation!r}; "
                    f"N1 supports only {articulation!r}"
                )
            joints = tuple(control.joint_names)
            unknown = sorted(set(joints) - full)
            if unknown:
                raise ValueError(
                    f"control {key!r} addresses joints {unknown} that are not in "
                    f"articulation {articulation!r}: {list(full_joint_names)}"
                )
            expected = target_for_drive(control.drive)
            if control.target != expected:
                raise ValueError(
                    f"control {key!r} drive {control.drive!r} requires target "
                    f"{expected!r}, got {control.target!r}"
                )
            if not control.required:
                raise NotImplementedError(
                    f"control {key!r} is not required; N1 controls must own every joint"
                )
            if control.drive == "position_servo":
                if not capabilities.native_position_control:
                    raise NotImplementedError(
                        f"control {key!r} needs native position control, which the "
                        "backend does not declare"
                    )
            elif control.drive == "torque":
                if not capabilities.native_torque_control:
                    raise NotImplementedError(
                        f"control {key!r} needs native torque control, which the "
                        "backend does not declare"
                    )
            elif control.drive == "position_pd":
                if not capabilities.soft_torque_control:
                    raise NotImplementedError(
                        f"control {key!r} needs soft torque control, which the "
                        "backend does not declare"
                    )
            elif control.drive in CONTROL_DRIVES:
                raise NotImplementedError(
                    f"NeutralEnv does not implement control drive {control.drive!r}"
                )
            table[key] = control
        body = [control for control in table.values() if control.role == "body"]
        if len(body) != 1:
            raise NotImplementedError(
                "NeutralEnv N1 requires exactly one body control group; got "
                f"{[(c.articulation, c.name) for c in body]}"
            )
        self._pd_gains = self._normalize_pd_gains(pd_gains)
        for control in table.values():
            if control.drive != "position_pd":
                continue
            missing = [
                joint
                for joint in control.joint_names
                if (control.articulation, joint) not in self._pd_gains
            ]
            if missing:
                raise ValueError(
                    f"control {control.name!r} drive 'position_pd' requires explicit "
                    f"pd_gains for joints {missing}"
                )
        return table, body[0]

    def _normalize_pd_gains(
        self,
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

    def _resolve_policy_columns(
        self,
        policy_joint_names: tuple[str, ...],
        full_joint_names: tuple[str, ...],
    ) -> torch.Tensor:
        index = {name: position for position, name in enumerate(full_joint_names)}
        missing = sorted(set(policy_joint_names) - set(index))
        if missing:
            raise ValueError(
                f"policy joints {missing} are not articulation joints: {list(full_joint_names)}"
            )
        return torch.tensor(
            [index[name] for name in policy_joint_names], dtype=torch.int64, device=self.device
        )

    def _validate_observations(self, observations: ObservationConfig, *, articulation: str) -> None:
        if observations.robot != (articulation,):
            raise NotImplementedError(
                "NeutralEnv N1 requires observations.robot == "
                f"({articulation!r},), got {observations.robot!r}"
            )
        for section in ("contact", "object", "camera", "site"):
            names = getattr(observations, section)
            if names:
                raise NotImplementedError(
                    f"NeutralEnv does not serve observations.{section}: {list(names)}"
                )

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("NeutralEnv is closed")

    def close(self) -> None:
        """Release the backend exactly once (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._backend.close()

    # ------------------------------------------------------------------ #
    # permutations
    # ------------------------------------------------------------------ #
    def to_policy_order(self, x_il: torch.Tensor) -> torch.Tensor:
        """Gather full asset joint order into policy order."""
        return x_il.index_select(-1, self.perm_il2pol.to(x_il.device))

    def to_il_order(self, x_pol: torch.Tensor) -> torch.Tensor:
        """Gather policy order back to the policy subset of asset order."""
        return x_pol.index_select(-1, self.perm_pol2il.to(x_pol.device))

    # ------------------------------------------------------------------ #
    # state writes
    # ------------------------------------------------------------------ #
    def set_root_state(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
        *,
        name: str,
        pos_w: torch.Tensor,
        quat_wxyz: torch.Tensor,
        lin_vel_w: torch.Tensor,
        ang_vel_w: torch.Tensor,
    ) -> torch.Tensor:
        """Write a world-frame root pose/velocity for the selected envs."""
        self._ensure_open()
        ids = normalize_state_env_ids(env_ids, self.num_envs, device=self.device)
        rows = int(ids.numel())
        position = validate_state_tensor(
            pos_w, field="pos_w", rows=rows, cols=3, device=self.device
        )
        orientation = normalize_state_quat(quat_wxyz, rows=rows, device=self.device)
        linear = validate_state_tensor(
            lin_vel_w, field="lin_vel_w", rows=rows, cols=3, device=self.device
        )
        angular = validate_state_tensor(
            ang_vel_w, field="ang_vel_w", rows=rows, cols=3, device=self.device
        )
        self._backend.write_root_state(
            ids.numpy(),
            name,
            position.detach().to("cpu", torch.float64).numpy(),
            orientation.detach().to("cpu", torch.float64).numpy(),
            linear.detach().to("cpu", torch.float64).numpy(),
            angular.detach().to("cpu", torch.float64).numpy(),
        )
        return ids

    def set_joint_state(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
        *,
        articulation: str,
        joint_names: Sequence[str],
        position: torch.Tensor,
        velocity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write absolute joint position/velocity for the selected envs."""
        self._ensure_open()
        if articulation not in self.articulations:
            raise ValueError(
                f"unknown articulation {articulation!r}; declared: {sorted(self.articulations)}"
            )
        names = tuple(joint_names)
        unknown = sorted(set(names) - set(self._full_joint_names))
        if unknown:
            raise ValueError(
                f"joint states name unknown joints {unknown}; articulation "
                f"{articulation!r} declares {list(self._full_joint_names)}"
            )
        ids = normalize_state_env_ids(env_ids, self.num_envs, device=self.device)
        rows = int(ids.numel())
        pos = validate_state_tensor(
            position, field="position", rows=rows, cols=len(names), device=self.device
        )
        vel: torch.Tensor | None = None
        if velocity is not None:
            vel = validate_state_tensor(
                velocity, field="velocity", rows=rows, cols=len(names), device=self.device
            )
        self._backend.write_articulation_joint_state(
            ids.numpy(),
            articulation,
            names,
            pos.detach().to("cpu", torch.float64).numpy(),
            None if vel is None else vel.detach().to("cpu", torch.float64).numpy(),
        )
        return ids

    def settle(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
    ) -> torch.Tensor:
        """Recompute derived state after a state write (no held control survives)."""
        self._ensure_open()
        ids = normalize_env_ids(
            _cpu_env_ids(env_ids),
            self.num_envs,
            multi_env=self._backend.capabilities.multi_env,
        )
        self._backend.on_reset(ids)
        self._refresh_obs()
        return torch.from_numpy(ids)

    # ------------------------------------------------------------------ #
    # reset
    # ------------------------------------------------------------------ #
    def reset_envs(self, env_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """Reset the selected envs to the declared spawn and q0."""
        self._ensure_open()
        ids = normalize_env_ids(
            _cpu_env_ids(env_ids),
            self.num_envs,
            multi_env=self._backend.capabilities.multi_env,
        )
        if ids.size == 0:
            return torch.from_numpy(ids)
        zeros = np.zeros((ids.size, 3), dtype=np.float64)
        for name, articulation in self.articulations.items():
            if articulation.root == "free":
                self._backend.write_root_state(
                    ids,
                    name,
                    np.repeat(self._spawn_pos[None, :], ids.size, axis=0),
                    np.repeat(self._spawn_quat[None, :], ids.size, axis=0),
                    zeros,
                    zeros,
                )
            q0_t = articulation.q0
            if q0_t is None:  # pragma: no cover - construction invariant
                raise RuntimeError(f"articulation {name!r} has no q0")
            q0 = q0_t.detach().to("cpu", torch.float64).numpy()
            self._backend.write_articulation_joint_state(
                ids,
                name,
                articulation.joint_names,
                np.repeat(q0[None, :], ids.size, axis=0),
                np.zeros((ids.size, len(articulation.joint_names)), dtype=np.float64),
            )
        self._backend.on_reset(ids)
        rows = torch.from_numpy(ids)
        self._episode_id[rows] += 1
        self._time_in_episode[rows] = 0.0
        self._refresh_obs()
        return rows

    def reset_all(self) -> torch.Tensor:
        """Reset every env row."""
        return self.reset_envs(torch.arange(self.num_envs, dtype=torch.int64))

    # ------------------------------------------------------------------ #
    # step
    # ------------------------------------------------------------------ #
    def step(
        self,
        actions: Sequence[NamedAction],
        raw_action: torch.Tensor | None = None,
        cmd: torch.Tensor | None = None,
    ) -> EnvStep:
        """Advance one policy tick."""
        self._ensure_open()
        if self._stepping:
            raise RuntimeError("NeutralEnv.step is not re-entrant")
        self._stepping = True
        try:
            targets = self._lower_actions(actions)
            self._write_native_targets(targets)
            if self._has_software_pd:
                for _ in range(self._decimation):
                    self._write_software_pd(targets)
                    self._backend.step(1)
            else:
                self._backend.step(self._decimation)
            self._time_in_episode += self.step_dt
            self._refresh_obs(raw_action, cmd)
            due = torch.empty(0, dtype=torch.int64, device=self.device)
            step = EnvStep(
                t=self._t,
                obs=self.obs.snapshot(),
                record=self.record(),
                reset_env_ids=due,
                should_reset=False,
            )
            self._t += 1
            return step
        finally:
            self._stepping = False

    def _lower_actions(
        self,
        actions: Sequence[NamedAction],
    ) -> dict[tuple[str, str], np.ndarray]:
        routed = self._joint_index.route(actions, self.num_envs)
        targets = {
            key: np.zeros((self.num_envs, len(control.joint_names)), dtype=np.float64)
            for key, control in self.controls.items()
        }
        for column in routed:
            key = self._owner_keys.get(id(column.slot.owner))
            if key is None:
                raise RuntimeError("routed action slot has no owning control")
            values = column.entry.values.detach().to("cpu", torch.float64).numpy()
            targets[key][:, column.slot.column] = values[:, column.source_index]
        return targets

    def _write_native_targets(self, targets: dict[tuple[str, str], np.ndarray]) -> None:
        for key, control in self.controls.items():
            target = targets[key]
            if control.drive == "position_servo":
                self._backend.write_native_joint_position_target(
                    None, control.articulation, control.joint_names, target
                )
            elif control.drive == "torque":
                self._backend.write_native_joint_torque_target(
                    None, control.articulation, control.joint_names, target
                )

    def _write_software_pd(self, targets: dict[tuple[str, str], np.ndarray]) -> None:
        for key, control in self.controls.items():
            if control.drive != "position_pd":
                continue
            q, qd = self._backend.read_articulation_joint_state(
                None,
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
            tau = kp[None, :] * (targets[key] - q) - kd[None, :] * qd
            self._backend.write_soft_joint_torque(
                None,
                control.articulation,
                control.joint_names,
                tau,
            )

    def record(self) -> Record:
        """Return the canonical record plus episode bookkeeping."""
        record: dict[str, torch.Tensor] = dict(self.obs.record())
        record["time_in_episode"] = self._time_in_episode.clone()
        record["episode_id"] = self._episode_id.clone()
        return record

    def _refresh_obs(
        self,
        raw_action: torch.Tensor | None = None,
        cmd: torch.Tensor | None = None,
    ) -> None:
        self.obs.t = int(self._t)
        for name in self.observations.robot:
            positions, velocities = self._backend.read_articulation_joint_state(None, name)
            q = torch.as_tensor(positions, dtype=torch.float32, device=self.device)
            v = torch.as_tensor(velocities, dtype=torch.float32, device=self.device)
            columns = self._policy_columns.to(self.device)
            self.obs.set_robot(name, "joint_pos", q.index_select(-1, columns))
            q0_t = self._articulation.q0
            if q0_t is None:  # pragma: no cover - construction invariant
                raise RuntimeError(f"articulation {name!r} has no q0")
            self.obs.set_robot(name, "joint_pos_rel", q - q0_t[None, :])
            self.obs.set_robot(name, "joint_vel", v.index_select(-1, columns))
            self.obs.set_robot(name, "joint_vel_full", v)

            position, orientation, linear, angular = self._backend.read_root_state(None, name)
            p = torch.as_tensor(position, dtype=torch.float32, device=self.device)
            base_quat = torch.as_tensor(orientation, dtype=torch.float32, device=self.device)
            lin = torch.as_tensor(linear, dtype=torch.float32, device=self.device)
            ang = torch.as_tensor(angular, dtype=torch.float32, device=self.device)
            rot = quat.to_rotmat(base_quat)
            rot_t = rot.transpose(-1, -2)
            self.obs.set_robot(name, "base_pos_w", p)
            self.obs.set_robot(name, "base_quat_w", base_quat)
            self.obs.set_robot(name, "base_lin_vel_w", lin)
            self.obs.set_robot(name, "base_ang_vel_w", ang)
            self.obs.set_robot(name, "base_lin_vel_b", (rot_t @ lin.unsqueeze(-1)).squeeze(-1))
            self.obs.set_robot(name, "base_ang_vel_b", (rot_t @ ang.unsqueeze(-1)).squeeze(-1))
            gravity = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
            self.obs.set_robot(name, "gravity_b", rot_t @ gravity)
            self.obs.set_robot(
                name,
                "base_yaw",
                torch.atan2(rot[..., 1, 0], rot[..., 0, 0]).unsqueeze(-1),
            )
        if self.observations.command:
            self.obs.set_command(cmd)
        if self.observations.prev_action:
            self.obs.set_prev_action(raw_action)
