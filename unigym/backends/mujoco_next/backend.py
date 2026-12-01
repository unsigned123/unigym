"""Minimal MuJoCo backend implementation of the neutral backend contract.

The backend owns one ``MujocoScene`` (the compiled ``MjModel`` plus pure
articulation/prop descriptors and the scene owner map) and one ``MjData`` per
backend instance.  It never interprets an arbitrary ``MjModel`` on the main
path: construction takes a scene produced by
:meth:`MujocoScene.from_descriptions`, and every read/write resolves through the
scene's explicit per-articulation/per-prop maps.

Frames and conventions:

* positions are world-frame metres, quaternions are ``wxyz`` and normalized by
  MuJoCo; every returned array is CPU ``float64`` C-contiguous;
* the free-joint state ``qvel[0:3]`` is MuJoCo's world-frame linear velocity at
  the root body origin, while ``qvel[3:6]`` is the **body-frame** angular
  velocity.  ``read_root_state`` rotates the angular part by the root
  orientation so the contract's angular velocity is world-frame, matching
  ``mj_objectVelocity(..., local=0)``;
* articulation/prop joint-state writes write raw ``qpos``/``qvel``; they never call
  ``mj_forward`` and never steps.  Derived state is stale until ``on_reset``;
* ``write_root_state`` writes the free root as raw ``qpos``/``qvel`` and never
  forwards.  A fixed-root articulation or prop is rejected;
* native joint position/velocity/torque writes resolve a matching compiled
  actuator by joint name and target kind from the articulation's native map and
  write its ``ctrl``.  The target is joint-space: position/velocity are scaled
  by the actuator gear and torque is divided by it.  A control range, when
  compiled, is enforced.  A model with no native actuators exposes no native
  path, so only soft torque is valid;
* ``write_soft_joint_torque`` writes joint-space torques into
  ``qfrc_applied`` for the named joints.  Both native ``ctrl`` writes and soft
  ``qfrc_applied`` writes persist until rewritten; ``on_reset`` clears them, so
  the runner must write each control tick;
* ``step`` advances physics only and then refreshes body kinematics, because
  ``mj_step`` forwards before integrating and would otherwise leave pose reads
  one substep stale.  There is no action application, observation, query, reset
  policy or policy timing in the backend.

The scene builder validates the supported topology: every articulation is one
MJCF subtree with a free or fixed root and scalar hinge/slide joints; props are
single-root file assets.  Actuator activation dynamics, non-joint
transmissions and unnamed addressable entities are rejected at build time.

The scene owns the compiled model; the backend owns its ``MjData`` and releases
it on ``close``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NoReturn

import mujoco
import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import (
    Backend,
    BackendArticulation,
    BackendCapabilities,
    BackendClosedError,
    BackendInvariantError,
    BackendProp,
    BackendScene,
    BackendSettings,
    CameraFrame,
    CapabilityNotSupported,
    ContactManifold,
    EnvIds,
    InvalidBackendRequest,
    UnknownEntityError,
    normalize_env_ids,
)
from unigym.backend_contract._validation import (
    require_matrix,
    require_model_fields,
    require_name,
    require_names,
    require_optional_names,
    require_quaternion_rows,
)
from unigym.backends.mujoco_next.articulation import MujocoArticulation
from unigym.backends.mujoco_next.native_actuator import (
    MujocoNativeActuatorConfig,
    NativeTargetKind,
)
from unigym.backends.mujoco_next.prop import MujocoProp
from unigym.backends.mujoco_next.scene import MujocoScene

__all__ = ["MujocoBackend"]


def _replicate_rows(values: NDArray[np.float64], rows: int) -> NDArray[np.float64]:
    """Repeat one environment's vector for every requested (duplicate) env row."""
    return np.ascontiguousarray(np.broadcast_to(values, (rows, values.shape[0])), dtype=np.float64)


class MujocoBackend(Backend):
    """One-environment MuJoCo backend (``mujoco_next``) for the neutral contract."""

    def __init__(self, scene: MujocoScene) -> None:
        if not isinstance(scene, MujocoScene):
            raise BackendInvariantError(
                f"MujocoBackend requires a MujocoScene, got {type(scene).__name__}"
            )
        self._scene = scene
        self._model = scene.model
        self._data: mujoco.MjData | None = mujoco.MjData(self._model)
        # The backend owns a single MjData, so its runtime env count is one;
        # the physics step is the compiled model's timestep.
        self._settings = BackendSettings(
            scene.name,
            1,
            float(self._model.opt.timestep),
        )
        self._articulations: Mapping[str, BackendArticulation] = scene.articulation_descriptors()
        self._props: Mapping[str, BackendProp] = scene.prop_descriptors()
        native_kinds: set[NativeTargetKind] = set()
        for articulation in scene.articulation_descriptors().values():
            native = articulation.native_actuators
            if native is not None:
                native_kinds.update(config.target_kind for config in native.values())
        self._native_kinds = frozenset(native_kinds)
        self._capabilities = BackendCapabilities(
            state_write=True,
            native_position_control="position" in native_kinds,
            native_velocity_control="velocity" in native_kinds,
            native_torque_control="torque" in native_kinds,
            soft_torque_control=True,
            props=bool(self._props),
        )
        self._closed = False
        self._stepping = False
        # Prime derived xpos/xquat so the first reads observe qpos0, not zeros.
        mujoco.mj_forward(self._model, self._require_data())

    @property
    def capabilities(self) -> BackendCapabilities:
        """The capability set: state writes, soft torque and present native kinds."""
        return self._capabilities

    @property
    def settings(self) -> BackendSettings:
        """Immutable backend identity, env shape and MuJoCo physics step."""
        return self._settings

    @property
    def scene(self) -> BackendScene:
        """The pure scene inventory."""
        return self._scene

    @property
    def articulations(self) -> Mapping[str, BackendArticulation]:
        """The articulation descriptors keyed by their names."""
        return self._articulations

    @property
    def props(self) -> Mapping[str, BackendProp]:
        """The prop descriptors keyed by their names."""
        return self._props

    def _require_data(self) -> mujoco.MjData:
        if self._closed or self._data is None:
            raise BackendClosedError(self._settings.name)
        return self._data

    def _normalize_env_ids(self, env_ids: EnvIds | Sequence[int] | None) -> EnvIds:
        """Normalize one request against this backend's env mode."""
        return normalize_env_ids(
            env_ids,
            self._settings.num_envs,
            multi_env=self._capabilities.multi_env,
        )

    def _require_articulation(self, name: str) -> MujocoArticulation:
        require_name(name, field="articulation")
        return self._scene.get_articulation(name)

    def _require_prop(self, name: str) -> MujocoProp:
        require_name(name, field="prop")
        return self._scene.get_prop(name)

    def _require_owner(self, name: str) -> MujocoArticulation | MujocoProp:
        require_name(name, field="name")
        articulation = self._scene.articulation_descriptors().get(name)
        if articulation is not None:
            return articulation
        prop = self._scene.prop_descriptors().get(name)
        if prop is not None:
            return prop
        raise UnknownEntityError(
            entity_kind="articulation or prop",
            name=name,
            available=tuple(self._scene.articulation_descriptors())
            + tuple(self._scene.prop_descriptors()),
        )

    def _body_id(self, owner: MujocoArticulation | MujocoProp, body: str) -> int:
        require_name(body, field="body")
        body_id = owner.body_ids.get(body)
        if body_id is None:
            raise UnknownEntityError(
                entity_kind="body",
                name=body,
                available=owner.body_names,
            )
        return body_id

    def _unsupported(self, capability: str, kind: str) -> NoReturn:
        raise CapabilityNotSupported(
            backend=self._settings.name,
            capability=capability,
            kind=kind,
        )

    def _quat_to_matrix(self, quaternion: NDArray[np.float64]) -> NDArray[np.float64]:
        matrix = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(matrix, np.ascontiguousarray(quaternion, dtype=np.float64))
        return matrix.reshape(3, 3)

    def read_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return raw articulation ``qpos``/``qvel``, request order."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_articulation(articulation)
        return self._read_joint_state(data, ids, descriptor, joint_names)

    def read_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return raw prop scalar-joint ``qpos``/``qvel``, request order."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_prop(prop)
        return self._read_joint_state(data, ids, descriptor, joint_names)

    def _read_joint_state(
        self,
        data: mujoco.MjData,
        ids: EnvIds,
        descriptor: MujocoArticulation | MujocoProp,
        joint_names: Sequence[str] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Read one descriptor's scalar joints without owning a root."""
        names = require_optional_names(joint_names, field="joint_names")
        if names is None:
            indices = np.arange(len(descriptor.joint_names), dtype=np.int64)
        else:
            indices = descriptor.resolve_joint_indices(names)
        qpos_addresses = descriptor.joint_qpos_addr[indices]
        dof_addresses = descriptor.joint_dof_addr[indices]
        rows = int(ids.shape[0])
        position = _replicate_rows(np.asarray(data.qpos[qpos_addresses], dtype=np.float64), rows)
        velocity = _replicate_rows(np.asarray(data.qvel[dof_addresses], dtype=np.float64), rows)
        return position, velocity

    def read_root_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return world root pose plus world linear/angular velocity."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        rows = int(ids.shape[0])
        position = _replicate_rows(
            np.asarray(data.xpos[descriptor.root_body_id], dtype=np.float64), rows
        )
        quaternion = _replicate_rows(
            np.asarray(data.xquat[descriptor.root_body_id], dtype=np.float64), rows
        )
        if descriptor.free_joint_id is None:
            linear = np.zeros((rows, 3), dtype=np.float64)
            angular = np.zeros((rows, 3), dtype=np.float64)
            return position, quaternion, linear, angular
        dof = int(self._model.jnt_dofadr[descriptor.free_joint_id])
        linear_world = np.array(data.qvel[dof : dof + 3], dtype=np.float64, copy=True)
        angular_body = np.array(data.qvel[dof + 3 : dof + 6], dtype=np.float64, copy=True)
        linear = _replicate_rows(linear_world, rows)
        angular = np.empty((rows, 3), dtype=np.float64)
        for row in range(rows):
            angular[row] = self._quat_to_matrix(quaternion[row]) @ angular_body
        return position, quaternion, linear, np.ascontiguousarray(angular)

    def read_body_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        body: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return one body's world ``(position, quaternion_wxyz)``."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        body_id = self._body_id(descriptor, body)
        rows = int(ids.shape[0])
        position = _replicate_rows(np.asarray(data.xpos[body_id], dtype=np.float64), rows)
        quaternion = _replicate_rows(np.asarray(data.xquat[body_id], dtype=np.float64), rows)
        return position, quaternion

    def read_site_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        site: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Reject site reads: this slice only exposes joint/root/body reads."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        self._require_owner(name)
        require_name(site, field="site")
        raise NotImplementedError(f"{type(self).__name__}.read_site_pose is not implemented")

    def read_com_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Reject centre-of-mass reads: this slice only exposes joint/root/body reads."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        require_name(name, field="name")
        raise NotImplementedError(f"{type(self).__name__}.read_com_state is not implemented")

    def write_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute articulation ``qpos``/``qvel``; no forward."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_articulation(articulation)
        self._write_joint_state(data, ids, descriptor, joint_names, position, velocity)

    def write_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute prop scalar-joint ``qpos``/``qvel``; no forward."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_prop(prop)
        self._write_joint_state(data, ids, descriptor, joint_names, position, velocity)

    def _write_joint_state(
        self,
        data: mujoco.MjData,
        ids: EnvIds,
        descriptor: MujocoArticulation | MujocoProp,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None,
    ) -> None:
        """Write one descriptor's scalar joints after shape validation."""
        names = require_names(joint_names, field="joint_names")
        indices = descriptor.resolve_joint_indices(names)
        rows = int(ids.shape[0])
        require_matrix(position, field="position", rows=rows, columns=len(names))
        if velocity is not None:
            require_matrix(velocity, field="velocity", rows=rows, columns=len(names))
        qpos_addresses = descriptor.joint_qpos_addr[indices]
        dof_addresses = descriptor.joint_dof_addr[indices]
        for row, _env in enumerate(ids.tolist()):
            data.qpos[qpos_addresses] = position[row]
            if velocity is not None:
                data.qvel[dof_addresses] = velocity[row]

    def write_root_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        position: NDArray[np.float64],
        quaternion_wxyz: NDArray[np.float64],
        linear_velocity: NDArray[np.float64],
        angular_velocity: NDArray[np.float64],
    ) -> None:
        """Write the free root's raw ``qpos``/``qvel``; no forward or step."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        rows = int(ids.shape[0])
        require_matrix(position, field="position", rows=rows, columns=3)
        require_matrix(quaternion_wxyz, field="quaternion_wxyz", rows=rows, columns=4)
        require_quaternion_rows(quaternion_wxyz, field="quaternion_wxyz")
        require_matrix(linear_velocity, field="linear_velocity", rows=rows, columns=3)
        require_matrix(angular_velocity, field="angular_velocity", rows=rows, columns=3)
        if descriptor.free_joint_id is None:
            raise InvalidBackendRequest(
                field="name",
                expected="an articulation or prop with a free root",
                actual=f"fixed-root entity {name!r}",
            )
        qpos_address = int(self._model.jnt_qposadr[descriptor.free_joint_id])
        dof_address = int(self._model.jnt_dofadr[descriptor.free_joint_id])
        for row, _env in enumerate(ids.tolist()):
            quaternion = np.asarray(quaternion_wxyz[row], dtype=np.float64)
            normalized = quaternion / np.linalg.norm(quaternion)
            rotation = self._quat_to_matrix(normalized)
            data.qpos[qpos_address : qpos_address + 3] = position[row]
            data.qpos[qpos_address + 3 : qpos_address + 7] = normalized
            data.qvel[dof_address : dof_address + 3] = linear_velocity[row]
            data.qvel[dof_address + 3 : dof_address + 6] = rotation.T @ angular_velocity[row]

    def _prepare_joint_target_write(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        values: NDArray[np.float64],
        *,
        field: str,
    ) -> tuple[
        mujoco.MjData,
        EnvIds,
        tuple[str, ...],
        int,
    ]:
        """Validate a joint-addressed control write before touching the engine."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        self._require_articulation(articulation)
        names = require_names(joint_names, field="joint_names")
        rows = int(ids.shape[0])
        require_matrix(values, field=field, rows=rows, columns=len(names))
        return data, ids, names, rows

    def _native_config(
        self, descriptor: MujocoArticulation, joint_name: str, kind: NativeTargetKind
    ) -> MujocoNativeActuatorConfig:
        """Return the unique native actuator for a joint and target kind."""
        native = descriptor.native_actuators
        if native is None:
            raise InvalidBackendRequest(
                field="joint_names",
                expected=f"a joint with a native {kind} target",
                actual=f"articulation {descriptor.name!r} has no native actuators",
            )
        for config in native.values():
            if config.joint_name == joint_name and config.target_kind == kind:
                return config
        raise InvalidBackendRequest(
            field="joint_names",
            expected=f"a joint with a native {kind} target",
            actual=f"joint {joint_name!r} has no native {kind} target",
        )

    def _joint_target_to_ctrl(
        self, value: float, config: MujocoNativeActuatorConfig, kind: NativeTargetKind
    ) -> float:
        """Map a joint-space target to the actuator's engine control value."""
        ctrl = value / config.gear if kind == "torque" else value * config.gear
        if config.ctrl_range is not None:
            lower, upper = config.ctrl_range
            if ctrl < lower or ctrl > upper:
                raise InvalidBackendRequest(
                    field="target",
                    expected=(
                        f"a joint-space {kind} target whose engine control for "
                        f"{config.name!r} stays in [{lower!r}, {upper!r}]"
                    ),
                    actual=f"{value!r} maps to control {ctrl!r}",
                )
        return ctrl

    def _write_native(
        self,
        data: mujoco.MjData,
        ids: EnvIds,
        descriptor: MujocoArticulation,
        names: tuple[str, ...],
        target: NDArray[np.float64],
        *,
        kind: NativeTargetKind,
        capability: str,
        request_kind: str,
    ) -> None:
        """Write a validated joint target through native actuators of one kind."""
        if kind not in self._native_kinds:
            self._unsupported(capability, request_kind)
        configs = [self._native_config(descriptor, name, kind) for name in names]
        for row, _env in enumerate(ids.tolist()):
            for column, config in enumerate(configs):
                data.ctrl[config.ctrl_index] = self._joint_target_to_ctrl(
                    float(target[row, column]), config, kind
                )

    def write_native_joint_position_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        """Write joint-position targets to matching native position actuators."""
        data, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        descriptor = self._require_articulation(articulation)
        self._write_native(
            data,
            ids,
            descriptor,
            names,
            target,
            kind="position",
            capability="native_position_control",
            request_kind="joint_position_target",
        )

    def write_native_joint_velocity_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        """Write joint-velocity targets to matching native velocity actuators."""
        data, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        descriptor = self._require_articulation(articulation)
        self._write_native(
            data,
            ids,
            descriptor,
            names,
            target,
            kind="velocity",
            capability="native_velocity_control",
            request_kind="joint_velocity_target",
        )

    def write_native_joint_torque_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        """Write joint-torque targets to matching native torque actuators."""
        data, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        descriptor = self._require_articulation(articulation)
        self._write_native(
            data,
            ids,
            descriptor,
            names,
            target,
            kind="torque",
            capability="native_torque_control",
            request_kind="joint_torque_target",
        )

    def write_soft_joint_torque(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: NDArray[np.float64],
    ) -> None:
        """Apply joint-space torques through ``qfrc_applied``."""
        data, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, torque, field="torque"
        )
        if not self._capabilities.soft_torque_control:
            self._unsupported("soft_torque_control", "joint_torque")
        descriptor = self._require_articulation(articulation)
        indices = descriptor.resolve_joint_indices(names)
        dof_addresses = descriptor.joint_dof_addr[indices]
        for row, _env in enumerate(ids.tolist()):
            data.qfrc_applied[dof_addresses] = torque[row]

    def read_camera_frame(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        camera: str,
    ) -> CameraFrame:
        """Reject camera reads: this slice declares ``camera_read=False``."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        require_name(camera, field="camera")
        self._unsupported("camera_read", "camera_frame")

    def read_contact_manifold(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        group: str,
    ) -> ContactManifold:
        """Reject contact reads: this slice declares ``contact_read=False``."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        require_name(group, field="group")
        self._unsupported("contact_read", "contact_manifold")

    def read_jacobian(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        name: str,
    ) -> NDArray[np.float64]:
        """Reject jacobian reads: this slice declares ``jacobian_read=False``."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        self._require_owner(articulation)
        require_name(name, field="name")
        self._unsupported("jacobian_read", "jacobian")

    def read_geometry_aabb(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> NDArray[np.float64]:
        """Reject geometry AABB reads: this slice declares ``geometry_read=False``."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        require_name(name, field="name")
        self._unsupported("geometry_read", "geometry_aabb")

    def read_geometry_distance(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        other: str,
    ) -> NDArray[np.float64]:
        """Reject geometry distance reads: this slice declares ``geometry_read=False``."""
        self._require_data()
        self._normalize_env_ids(env_ids)
        require_name(name, field="name")
        require_name(other, field="other")
        self._unsupported("geometry_read", "geometry_distance")

    def write_model_parameter(
        self,
        name: str,
        fields: Mapping[str, float | NDArray[np.float64]],
    ) -> None:
        """Reject model edits: this slice declares ``model_edit=False``."""
        self._require_data()
        require_name(name, field="name")
        require_model_fields(fields)
        self._unsupported("model_edit", "model_parameter")

    def step(self, steps: int = 1) -> None:
        """Advance physics by ``steps`` ``mj_step`` calls; no observation or reset."""
        data = self._require_data()
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise InvalidBackendRequest(
                field="steps",
                expected="a non-negative int",
                actual=repr(steps),
            )
        if steps == 0:
            return
        if self._stepping:
            raise BackendInvariantError(f"re-entrant step on backend {self._settings.name!r}")
        self._stepping = True
        try:
            for _ in range(steps):
                mujoco.mj_step(self._model, data)
            # mj_step forwards before integrating, so xpos/xquat still describe
            # the pre-step pose.  Refresh kinematics only (never the solver) so
            # post-step pose reads are honest without perturbing warmstart.
            mujoco.mj_kinematics(self._model, data)
        finally:
            self._stepping = False

    def on_reset(self, env_ids: EnvIds) -> None:
        """Clear the selected env's transients, then recompute derived state."""
        data = self._require_data()
        ids = self._normalize_env_ids(env_ids)
        if ids.size == 0:
            return
        data.ctrl[:] = 0.0
        data.qfrc_applied[:] = 0.0
        data.xfrc_applied[:] = 0.0
        data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(self._model, data)

    def close(self) -> None:
        """Release the owned ``MjData``; idempotent and a stale-use guard."""
        if self._closed:
            return
        self._closed = True
        self._data = None
