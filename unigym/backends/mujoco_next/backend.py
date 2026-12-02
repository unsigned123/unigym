"""Minimal MuJoCo backend implementation of the neutral backend contract.

The backend owns one ``MujocoScene`` (the compiled ``MjModel`` plus pure
articulation/prop descriptors and the scene owner map) and one independent
``MjData`` per environment.  It never interprets an arbitrary ``MjModel`` on the
main path: construction takes a scene produced by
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
  policy or policy timing in the backend;
* raw contact capture is opt-in through :class:`BackendContactConfig` at
  construction.  L0 ``read_contact_body`` returns per-body net world forces and
  L1 ``read_contact_points`` returns raw point rows; ``impulse_on_b`` is derived
  as ``force_on_b * physics_dt`` and ``net_moment`` is always ``None`` in C2.
  Snapshots are captured once at the end of ``step``, refreshed for selected
  envs after ``on_reset``, and invalidated by geometry-changing state writes.

The scene builder validates the supported topology: every articulation is one
MJCF subtree with a free or fixed root and scalar hinge/slide joints; props are
single-root file assets.  Actuator activation dynamics, non-joint
transmissions and unnamed addressable entities are rejected at build time.

The scene owns the compiled model; the backend owns one ``MjData`` per
environment and releases them on ``close``.  Every read is env-major for the
selected ``env_ids``, writes and ``on_reset`` touch only the selected env data,
and ``step`` advances every env.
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
    EnvIds,
    InvalidBackendRequest,
    UnknownEntityError,
    normalize_env_ids,
)
from unigym.camera_contract import CameraStream
from unigym.backend_contract._validation import (
    require_matrix,
    require_model_fields,
    require_name,
    require_names,
    require_optional_names,
    require_quaternion_rows,
)
from unigym.backends.mujoco_next.articulation import MujocoArticulation
from unigym.backends.mujoco_next.camera import (
    MujocoCameraDescriptor,
    MujocoRenderTarget,
    Renderer,
    _MujocoRenderer,
)
from unigym.backends.mujoco_next.contact import _MujocoContactSource
from unigym.backends.mujoco_next.native_actuator import (
    MujocoNativeActuatorConfig,
    NativeTargetKind,
)
from unigym.backends.mujoco_next.prop import MujocoProp
from unigym.backends.mujoco_next.scene import MujocoScene
from unigym.contact_contract import (
    BackendContactConfig,
    ContactBodyInfo,
    ContactPointInfo,
)

__all__ = ["MujocoBackend"]


def _require_frame_shape(frame: CameraFrame, descriptor: MujocoCameraDescriptor) -> None:
    """Reject a renderer frame that disagrees with the declared camera shape."""
    expected_rgb = (1, descriptor.height, descriptor.width, 3)
    if frame.rgb.dtype != np.dtype(np.uint8) or frame.rgb.shape != expected_rgb:
        raise BackendInvariantError(
            f"camera {descriptor.name!r} returned rgb dtype {frame.rgb.dtype!r} "
            f"shape {frame.rgb.shape!r}, expected uint8 {expected_rgb!r}"
        )
    if frame.depth is not None:
        expected_depth = (1, descriptor.height, descriptor.width)
        if frame.depth.dtype != np.dtype(np.float64) or frame.depth.shape != expected_depth:
            raise BackendInvariantError(
                f"camera {descriptor.name!r} returned depth dtype {frame.depth.dtype!r} "
                f"shape {frame.depth.shape!r}, expected float64 {expected_depth!r}"
            )


class MujocoBackend(Backend):
    """Multi-environment MuJoCo backend (``mujoco_next``) for the neutral contract."""

    def __init__(
        self,
        scene: MujocoScene,
        *,
        num_envs: int = 1,
        contact: BackendContactConfig | None = None,
    ) -> None:
        if not isinstance(scene, MujocoScene):
            raise BackendInvariantError(
                f"MujocoBackend requires a MujocoScene, got {type(scene).__name__}"
            )
        self._scene = scene
        self._model = scene.model
        # The runtime env count is owned by BackendSettings; the physics step is
        # the compiled model's timestep.  Each env gets an independent MjData
        # over the one shared compiled model.
        self._settings = BackendSettings(
            scene.name,
            num_envs,
            float(self._model.opt.timestep),
        )
        datas = tuple(mujoco.MjData(self._model) for _ in range(self._settings.num_envs))
        self._datas: tuple[mujoco.MjData, ...] = datas
        for data in datas:
            # Prime derived xpos/xquat so the first reads observe qpos0, not zeros.
            mujoco.mj_forward(self._model, data)
        contact_config = BackendContactConfig() if contact is None else contact
        if not isinstance(contact_config, BackendContactConfig):
            raise BackendInvariantError(
                f"MujocoBackend contact must be BackendContactConfig, got "
                f"{type(contact_config).__name__}"
            )
        self._contacts: _MujocoContactSource | None = (
            _MujocoContactSource(scene, contact_config, self._settings.physics_dt)
            if (contact_config.body_info or contact_config.point_info)
            else None
        )
        self._renderers: dict[tuple[str, int, int, tuple[CameraStream, ...]], Renderer] = {}
        declared_cameras = scene.camera_descriptors()
        self._articulations: Mapping[str, BackendArticulation] = scene.articulation_descriptors()
        self._props: Mapping[str, BackendProp] = scene.prop_descriptors()
        native_kinds: set[NativeTargetKind] = set()
        for articulation in scene.articulation_descriptors().values():
            native = articulation.native_actuators
            if native is not None:
                native_kinds.update(config.target_kind for config in native.values())
        self._native_kinds = frozenset(native_kinds)
        self._capabilities = BackendCapabilities(
            multi_env=True,
            state_write=True,
            native_position_control="position" in native_kinds,
            native_velocity_control="velocity" in native_kinds,
            native_torque_control="torque" in native_kinds,
            soft_torque_control=True,
            camera_read=bool(declared_cameras),
            camera_rgb=bool(declared_cameras),
            camera_depth=any(
                "depth" in descriptor.streams for descriptor in declared_cameras.values()
            ),
            contact_body_read=contact_config.body_info,
            contact_read=contact_config.point_info,
            contact_detail_read=contact_config.point_detail,
            contact_moment_read=False,
            jacobian_read=True,
            geometry_read=True,
            props=bool(self._props),
        )
        self._closed = False
        self._stepping = False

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

    def _require_datas(self) -> tuple[mujoco.MjData, ...]:
        if self._closed or not self._datas:
            raise BackendClosedError(self._settings.name)
        return self._datas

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

    def _site_id(self, owner: MujocoArticulation | MujocoProp, site: str) -> int:
        require_name(site, field="site")
        site_id = owner.site_ids.get(site)
        if site_id is None:
            raise UnknownEntityError(
                entity_kind="site",
                name=site,
                available=owner.site_names,
            )
        return site_id

    def _unsupported(self, capability: str, kind: str) -> NoReturn:
        raise CapabilityNotSupported(
            backend=self._settings.name,
            capability=capability,
            kind=kind,
        )

    def _require_camera(self, camera: str) -> MujocoCameraDescriptor:
        """Resolve a declared camera descriptor after request validation."""
        return self._scene.get_camera(camera)

    def _require_camera_streams(self, descriptor: MujocoCameraDescriptor) -> None:
        """Gate RGB/depth stream support against backend capabilities."""
        if "rgb" in descriptor.streams and not self._capabilities.camera_rgb:
            self._unsupported("camera_rgb", "camera_frame")
        if "depth" in descriptor.streams and not self._capabilities.camera_depth:
            self._unsupported("camera_depth", "camera_frame")

    def _renderer(self, descriptor: MujocoCameraDescriptor) -> Renderer:
        """Return the cached renderer for this camera/intrinsics/streams key."""
        key = (descriptor.name, descriptor.width, descriptor.height, descriptor.streams)
        renderer = self._renderers.get(key)
        if renderer is None:
            renderer = _MujocoRenderer(
                self._model,
                camera_name=descriptor.name,
                width=descriptor.width,
                height=descriptor.height,
            )
            if renderer.capabilities.backend != "mujoco":
                renderer.close()
                raise BackendInvariantError(
                    f"camera renderer backend mismatch for {descriptor.name!r}: "
                    f"got {renderer.capabilities.backend!r}, expected 'mujoco'"
                )
            self._renderers[key] = renderer
        return renderer

    def _close_renderers(self) -> None:
        """Close every cached renderer and clear the cache."""
        entries = tuple(self._renderers.items())
        self._renderers.clear()
        first_error: BackendInvariantError | None = None
        first_cause: Exception | None = None
        for (camera_name, _width, _height, _streams), renderer in entries:
            try:
                renderer.close()
            except Exception as exc:
                if first_error is None:
                    first_error = BackendInvariantError(
                        f"backend {self._settings.name!r} failed to close camera renderer "
                        f"{camera_name!r}: {exc}"
                    )
                    first_cause = exc
        if first_error is not None:
            raise first_error from first_cause

    def _quat_to_matrix(self, quaternion: NDArray[np.float64]) -> NDArray[np.float64]:
        matrix = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(matrix, np.ascontiguousarray(quaternion, dtype=np.float64))
        return matrix.reshape(3, 3)

    def _matrix_to_quat(self, matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        quaternion = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(
            quaternion,
            np.ascontiguousarray(matrix, dtype=np.float64).reshape(9),
        )
        return quaternion

    def read_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return raw articulation ``qpos``/``qvel``, request order."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_articulation(articulation)
        return self._read_joint_state(datas, ids, descriptor, joint_names)

    def read_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return raw prop scalar-joint ``qpos``/``qvel``, request order."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_prop(prop)
        return self._read_joint_state(datas, ids, descriptor, joint_names)

    def _read_joint_state(
        self,
        datas: tuple[mujoco.MjData, ...],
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
        position = np.empty((rows, len(indices)), dtype=np.float64)
        velocity = np.empty((rows, len(indices)), dtype=np.float64)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            position[row] = data.qpos[qpos_addresses]
            velocity[row] = data.qvel[dof_addresses]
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
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        rows = int(ids.shape[0])
        body_id = descriptor.root_body_id
        position = np.empty((rows, 3), dtype=np.float64)
        quaternion = np.empty((rows, 4), dtype=np.float64)
        linear = np.zeros((rows, 3), dtype=np.float64)
        angular = np.zeros((rows, 3), dtype=np.float64)
        if descriptor.free_joint_id is None:
            for row, env in enumerate(ids.tolist()):
                data = datas[env]
                position[row] = data.xpos[body_id]
                quaternion[row] = data.xquat[body_id]
            return position, quaternion, linear, angular
        dof = int(self._model.jnt_dofadr[descriptor.free_joint_id])
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            position[row] = data.xpos[body_id]
            quaternion[row] = data.xquat[body_id]
            linear[row] = data.qvel[dof : dof + 3]
            angular[row] = self._quat_to_matrix(quaternion[row]) @ data.qvel[dof + 3 : dof + 6]
        return position, quaternion, linear, angular

    def read_body_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        body: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return one body's world ``(position, quaternion_wxyz)``."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        body_id = self._body_id(descriptor, body)
        rows = int(ids.shape[0])
        position = np.empty((rows, 3), dtype=np.float64)
        quaternion = np.empty((rows, 4), dtype=np.float64)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            position[row] = data.xpos[body_id]
            quaternion[row] = data.xquat[body_id]
        return position, quaternion

    def read_site_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        site: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return one site's world ``(position, quaternion_wxyz)``."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        site_id = self._site_id(descriptor, site)
        rows = int(ids.shape[0])
        position = np.empty((rows, 3), dtype=np.float64)
        quaternion = np.empty((rows, 4), dtype=np.float64)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            position[row] = data.site_xpos[site_id]
            quaternion[row] = self._matrix_to_quat(data.site_xmat[site_id])
        return position, quaternion

    def read_com_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return an entity's world ``(subtree_com, linear_velocity)``."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_owner(name)
        root_body_id = descriptor.root_body_id
        rows = int(ids.shape[0])
        position = np.empty((rows, 3), dtype=np.float64)
        velocity = np.empty((rows, 3), dtype=np.float64)
        nv = int(self._model.nv)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            jacp = np.zeros((3, nv), dtype=np.float64)
            mujoco.mj_jacSubtreeCom(self._model, data, jacp, root_body_id)
            position[row] = data.subtree_com[root_body_id]
            velocity[row] = jacp @ data.qvel
        return position, velocity

    def read_contact_body(
        self,
        env_ids: EnvIds | Sequence[int] | None,
    ) -> ContactBodyInfo:
        """Return the L0 per-body snapshot; gated by ``contact_body_read``."""
        self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        if not self._capabilities.contact_body_read or self._contacts is None:
            self._unsupported("contact_body_read", "contact_body")
        return self._contacts.read_body(ids)

    def read_contact_points(
        self,
        env_ids: EnvIds | Sequence[int] | None,
    ) -> ContactPointInfo:
        """Return the L1 raw point snapshot; gated by ``contact_read``."""
        self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        if not self._capabilities.contact_read or self._contacts is None:
            self._unsupported("contact_read", "contact_points")
        return self._contacts.read_points(ids)

    def write_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute articulation ``qpos``/``qvel``; no forward."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_articulation(articulation)
        self._write_joint_state(datas, ids, descriptor, joint_names, position, velocity)
        if self._contacts is not None:
            self._contacts.invalidate(ids)

    def write_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute prop scalar-joint ``qpos``/``qvel``; no forward."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_prop(prop)
        self._write_joint_state(datas, ids, descriptor, joint_names, position, velocity)
        if self._contacts is not None:
            self._contacts.invalidate(ids)

    def _write_joint_state(
        self,
        datas: tuple[mujoco.MjData, ...],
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
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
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
        datas = self._require_datas()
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
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            quaternion = np.asarray(quaternion_wxyz[row], dtype=np.float64)
            normalized = quaternion / np.linalg.norm(quaternion)
            rotation = self._quat_to_matrix(normalized)
            data.qpos[qpos_address : qpos_address + 3] = position[row]
            data.qpos[qpos_address + 3 : qpos_address + 7] = normalized
            data.qvel[dof_address : dof_address + 3] = linear_velocity[row]
            data.qvel[dof_address + 3 : dof_address + 6] = rotation.T @ angular_velocity[row]
        if self._contacts is not None:
            self._contacts.invalidate(ids)

    def _prepare_joint_target_write(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        values: NDArray[np.float64],
        *,
        field: str,
    ) -> tuple[
        tuple[mujoco.MjData, ...],
        EnvIds,
        tuple[str, ...],
        int,
    ]:
        """Validate a joint-addressed control write before touching the engine."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        self._require_articulation(articulation)
        names = require_names(joint_names, field="joint_names")
        rows = int(ids.shape[0])
        require_matrix(values, field=field, rows=rows, columns=len(names))
        return datas, ids, names, rows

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
        datas: tuple[mujoco.MjData, ...],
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
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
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
        datas, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        descriptor = self._require_articulation(articulation)
        self._write_native(
            datas,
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
        datas, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        descriptor = self._require_articulation(articulation)
        self._write_native(
            datas,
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
        datas, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        descriptor = self._require_articulation(articulation)
        self._write_native(
            datas,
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
        datas, ids, names, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, torque, field="torque"
        )
        if not self._capabilities.soft_torque_control:
            self._unsupported("soft_torque_control", "joint_torque")
        descriptor = self._require_articulation(articulation)
        indices = descriptor.resolve_joint_indices(names)
        dof_addresses = descriptor.joint_dof_addr[indices]
        for row, env in enumerate(ids.tolist()):
            datas[env].qfrc_applied[dof_addresses] = torque[row]

    def read_camera_frame(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        camera: str,
    ) -> CameraFrame:
        """Return env-major RGB and optional depth for one declared camera."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        require_name(camera, field="camera")
        if not self._capabilities.camera_read:
            self._unsupported("camera_read", "camera_frame")
        descriptor = self._require_camera(camera)
        self._require_camera_streams(descriptor)
        rows = int(ids.shape[0])
        rgb = np.empty((rows, descriptor.height, descriptor.width, 3), dtype=np.uint8)
        depth: NDArray[np.float64] | None = (
            np.empty((rows, descriptor.height, descriptor.width), dtype=np.float64)
            if "depth" in descriptor.streams
            else None
        )
        if rows == 0:
            return CameraFrame(rgb=rgb, depth=depth)
        renderer = self._renderer(descriptor)
        for row, env in enumerate(ids.tolist()):
            frame = renderer.render(
                MujocoRenderTarget(self._model, datas[env]),
                descriptor.camera_id,
                width=descriptor.width,
                height=descriptor.height,
                streams=descriptor.streams,
            )
            _require_frame_shape(frame, descriptor)
            rgb[row] = frame.rgb[0]
            if depth is not None:
                if frame.depth is None:
                    raise BackendInvariantError(
                        f"camera {descriptor.name!r} requested depth but the renderer "
                        "returned no depth"
                    )
                block = frame.depth[0].copy()
                block[block > descriptor.far_clip] = np.inf
                depth[row] = block
        return CameraFrame(rgb=rgb, depth=depth)

    def read_jacobian(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        name: str,
    ) -> NDArray[np.float64]:
        """Return one body's joint-only world-frame ``(N, 6, J)`` Jacobian."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        descriptor = self._require_articulation(articulation)
        require_name(name, field="name")
        body_id = descriptor.body_ids.get(name)
        if body_id is None:
            raise UnknownEntityError(
                entity_kind="body",
                name=name,
                available=descriptor.body_names,
            )
        joint_count = len(descriptor.joint_names)
        dofs = descriptor.joint_dof_addr
        rows = int(ids.shape[0])
        jacobian = np.empty((rows, 6, joint_count), dtype=np.float64)
        nv = int(self._model.nv)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            jacp = np.zeros((3, nv), dtype=np.float64)
            jacr = np.zeros((3, nv), dtype=np.float64)
            mujoco.mj_jacBody(self._model, data, jacp, jacr, body_id)
            jacobian[row, 0:3, :] = jacp[:, dofs]
            jacobian[row, 3:6, :] = jacr[:, dofs]
        return jacobian

    def read_geometry_aabb(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> NDArray[np.float64]:
        """Return one geom's world axis-aligned box ``(N, 6)``."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        require_name(name, field="name")
        geom_id = self._scene.geom_id(name)
        local_center = np.asarray(self._model.geom_aabb[geom_id, 0:3], dtype=np.float64)
        local_half = np.asarray(self._model.geom_aabb[geom_id, 3:6], dtype=np.float64)
        rows = int(ids.shape[0])
        aabb = np.empty((rows, 6), dtype=np.float64)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
            center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64) + rotation @ local_center
            half = np.abs(rotation) @ local_half
            aabb[row, 0:3] = center - half
            aabb[row, 3:6] = center + half
        return aabb

    def read_geometry_distance(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        other: str,
    ) -> NDArray[np.float64]:
        """Return the non-negative surface distance between two distinct geoms."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        require_name(name, field="name")
        require_name(other, field="other")
        first = self._scene.geom_id(name)
        second = self._scene.geom_id(other)
        if first == second:
            raise InvalidBackendRequest(
                field="other",
                expected="a geom distinct from name",
                actual=repr(other),
            )
        rows = int(ids.shape[0])
        distance = np.empty((rows,), dtype=np.float64)
        fromto = np.zeros(6, dtype=np.float64)
        for row, env in enumerate(ids.tolist()):
            data = datas[env]
            raw = float(mujoco.mj_geomDistance(self._model, data, first, second, np.inf, fromto))
            distance[row] = max(0.0, raw)
        return distance

    def write_model_parameter(
        self,
        name: str,
        fields: Mapping[str, float | NDArray[np.float64]],
    ) -> None:
        """Reject model edits: this slice declares ``model_edit=False``."""
        self._require_datas()
        require_name(name, field="name")
        require_model_fields(fields)
        self._unsupported("model_edit", "model_parameter")

    def step(self, steps: int = 1) -> None:
        """Advance every env by ``steps`` ``mj_step`` calls; no observation or reset."""
        datas = self._require_datas()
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
            for data in datas:
                for _ in range(steps):
                    mujoco.mj_step(self._model, data)
                # mj_step forwards before integrating, so xpos/xquat still
                # describe the pre-step pose.  Refresh kinematics only (never
                # the solver) so post-step pose reads are honest without
                # perturbing warmstart.  mj_comPos refreshes the derived COM
                # and subtree Jacobian caches that mj_kinematics leaves stale.
                mujoco.mj_kinematics(self._model, data)
                mujoco.mj_comPos(self._model, data)
            if self._contacts is not None:
                self._contacts.capture(datas, steps=steps)
        finally:
            self._stepping = False

    def on_reset(self, env_ids: EnvIds) -> None:
        """Clear the selected envs' transients, then recompute derived state."""
        datas = self._require_datas()
        ids = self._normalize_env_ids(env_ids)
        if ids.size == 0:
            return
        for env in ids.tolist():
            data = datas[env]
            data.ctrl[:] = 0.0
            data.qfrc_applied[:] = 0.0
            data.xfrc_applied[:] = 0.0
            data.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(self._model, data)
        if self._contacts is not None:
            self._contacts.refresh(ids, datas)

    def close(self) -> None:
        """Release renderers then the owned ``MjData``; idempotent."""
        if self._closed:
            return
        self._closed = True
        try:
            self._close_renderers()
        finally:
            if self._contacts is not None:
                self._contacts.clear()
            self._datas = ()
