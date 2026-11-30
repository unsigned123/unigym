"""Minimal MuJoCo reference implementation of the neutral backend contract.

This backend proves that :mod:`unigym.backend_contract` can be expressed over a
real MuJoCo ``MjModel`` for one environment.  It models the model's single
kinematic tree as one articulation named after its root body and supports only
the B2a slice: joint/root/body reads, joint-state, root-state and native/soft
control writes, ``step``, ``on_reset`` and ``close``.

Frames and conventions:

* positions are world-frame metres, quaternions are ``wxyz`` and normalized by
  MuJoCo; every returned array is CPU ``float64`` C-contiguous;
* the free-joint state ``qvel[0:3]`` is MuJoCo's world-frame linear velocity at
  the root body origin, while ``qvel[3:6]`` is the **body-frame** angular
  velocity.  ``read_root_state`` rotates the angular part by the root
  orientation so the contract's angular velocity is world-frame, matching
  ``mj_objectVelocity(..., local=0)``;
* ``write_joint_state`` writes raw ``qpos``/``qvel``; it never calls
  ``mj_forward`` and never steps.  Derived state (``xpos``/``xquat``) is stale
  until ``on_reset``;
* ``write_root_state`` writes the free root as
  ``qpos[addr:addr+3] = position``, ``qpos[addr+3:addr+7] = normalized
  quaternion_wxyz``, ``qvel[dof:dof+3] = linear_velocity`` and
  ``qvel[dof+3:dof+6] = R.T @ angular_velocity`` (the engine stores
  body-frame angular velocity).  Like the joint write it never calls
  ``mj_forward``, so derived state is stale until ``on_reset``.  A fixed-root
  articulation has no writable free root and is rejected;
* native joint position/velocity/torque writes resolve a matching compiled
  actuator by joint name and target kind and write its ``ctrl``.  The target is
  joint-space: position/velocity are scaled by the actuator gear and torque is
  divided by it (torque actuators must have a unit fixed gain).  A control
  range, when compiled, is enforced.  A model with no actuators exposes no
  native path, so only soft torque is valid;
* ``write_soft_joint_torque`` writes joint-space torques into
  ``qfrc_applied`` for the named joints.  Both native ``ctrl`` writes and soft
  ``qfrc_applied`` writes persist until rewritten; ``on_reset`` clears them, so
  the runner must write each control tick;
* ``step`` advances physics only and then refreshes body kinematics, because
  ``mj_step`` forwards before integrating and would otherwise leave pose reads
  one substep stale.  There is no action application, observation, query, reset
  policy or policy timing in the backend.

Supported topology, validated once when the backend is constructed:

* exactly one top-level kinematic tree: one body is a direct child of the world
  body (``body_parentid == 0``);
* at most one free joint, and when present it must be attached to that root
  body (a free root); otherwise the root is fixed/welded;
* every other joint is a scalar hinge or slide joint, named and unique, and at
  least one such joint is required;
* every actuator, when present, uses a joint transmission targeting one of
  those scalar joints, is named and unique, and compiles as a native position,
  velocity or torque actuator (fixed gain; bias ``none`` or affine with a
  position/velocity signature).  Multiple actuators may target the same joint
  only with different target kinds;
* every actuator is stateless: the model declares no actuator activation
  state (``mj_model.na == 0``).  B2a writes ``ctrl``/``qfrc_applied`` only and
  never advances activation dynamics; a model may have zero actuators, in
  which case only ``write_soft_joint_torque`` is valid;
* the model describes a single environment (``num_envs == 1``).

Multiple free joints, multiple top-level trees, ball joints, non-joint
actuator transmissions, actuator activation dynamics (``dyntype``/``filter``),
and unnamed joints or actuators are rejected at construction with
:class:`BackendInvariantError` because they cannot be expressed by this
name-addressed scalar-joint descriptor without a contract change.

The caller owns the ``MjModel`` and must keep it alive for the backend's
lifetime; the backend owns its ``MjData`` and releases it on ``close``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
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
from unigym.backends.mujoco_reference.scene import (
    MujocoArticulation,
    MujocoNativeActuatorConfig,
    MjReferenceScene,
    NativeTargetKind,
)

__all__ = ["MujocoReferenceBackend"]

_SCENE_NAME = "mujoco_reference"


@dataclass(frozen=True, slots=True)
class _ModelLayout:
    """Engine-side layout resolved once from an ``MjModel``."""

    scene: MjReferenceScene
    articulation: MujocoArticulation
    root_body_id: int
    free_joint_id: int | None
    body_ids: Mapping[str, int]
    joint_qpos_addr: NDArray[np.int64]
    joint_dof_addr: NDArray[np.int64]


def _named_entity(model: mujoco.MjModel, objtype: int, index: int) -> str | None:
    """Return a MuJoCo object name, or ``None`` when it is unnamed."""
    return mujoco.mj_id2name(model, objtype, int(index))


def _required_name(model: mujoco.MjModel, objtype: int, index: int, kind: str) -> str:
    """Return a required MuJoCo object name, failing fast when it is unnamed."""
    name = _named_entity(model, objtype, index)
    if name is None:
        raise BackendInvariantError(
            f"MuJoCo {kind} id {index} is unnamed; the neutral contract is name-addressed"
        )
    return name


def _unique_names(names: Sequence[str], *, kind: str) -> tuple[str, ...]:
    if len(set(names)) != len(names):
        raise BackendInvariantError(f"MuJoCo {kind} names are not unique: {list(names)!r}")
    return tuple(names)


def _native_target_kind(model: mujoco.MjModel, actuator: int) -> NativeTargetKind:
    """Classify one compiled actuator's native control law as a joint target kind.

    MuJoCo does not retain the XML shortcut tag, so the compiled fixed-gain and
    bias coefficients are the authority: ``bias=none`` with unit gain is a
    torque/force actuator, and an affine bias is a position or velocity servo
    only when it is exactly a shortcut signature.  A position shortcut has
    ``biasprm[0] == 0``, ``biasprm[2] == 0`` and ``gainprm[0] == -biasprm[1]``;
    a velocity shortcut has ``biasprm[0] == 0``, ``biasprm[1] == 0`` and
    ``gainprm[0] == -biasprm[2]``.  Anything else has no neutral joint target
    kind and is rejected instead of guessed.
    """
    gain = int(model.actuator_gaintype[actuator])
    bias = int(model.actuator_biastype[actuator])
    gain_scale = float(model.actuator_gainprm[actuator, 0])
    if gain != int(mujoco.mjtGain.mjGAIN_FIXED):
        raise BackendInvariantError(
            "the MuJoCo reference backend supports only fixed-gain actuators; "
            f"actuator id {actuator} has gain type {gain}"
        )
    if bias == int(mujoco.mjtBias.mjBIAS_NONE):
        if gain_scale != 1.0:
            raise BackendInvariantError(
                "a native torque actuator must compile with gainprm[0] == 1 so "
                f"ctrl is a joint-space torque; actuator id {actuator} has "
                f"gainprm[0] {gain_scale!r}"
            )
        return "torque"
    if bias == int(mujoco.mjtBias.mjBIAS_AFFINE):
        biasprm = model.actuator_biasprm[actuator]
        offset = float(biasprm[0])
        position_coeff = float(biasprm[1])
        velocity_coeff = float(biasprm[2])
        if offset == 0.0:
            if position_coeff != 0.0 and velocity_coeff == 0.0 and gain_scale == -position_coeff:
                return "position"
            if velocity_coeff != 0.0 and position_coeff == 0.0 and gain_scale == -velocity_coeff:
                return "velocity"
    raise BackendInvariantError(
        "the MuJoCo reference backend supports only native position, velocity or "
        f"torque actuators; actuator id {actuator} has gain type {gain}, "
        f"bias type {bias}, gainprm[0] {gain_scale!r} and "
        f"biasprm {[float(value) for value in model.actuator_biasprm[actuator, :3]]!r}"
    )


def _replicate_rows(values: NDArray[np.float64], rows: int) -> NDArray[np.float64]:
    """Repeat one environment's vector for every requested (duplicate) env row."""
    return np.ascontiguousarray(np.broadcast_to(values, (rows, values.shape[0])), dtype=np.float64)


def _inspect_model(model: mujoco.MjModel) -> _ModelLayout:
    """Validate the supported topology and build pure descriptors plus engine ids."""
    if int(model.na) != 0:
        raise BackendInvariantError(
            "the MuJoCo reference backend supports stateless joint actuators only; "
            f"the model declares {int(model.na)} actuator activation state(s) "
            "(actuator dyntype/filter). B2a writes ctrl/qfrc_applied and never advances "
            "activation dynamics, so models with actuator activation are rejected "
            "at construction. Remove dyntype/dynprm or use a stateless actuator "
            "(for example a motor) to use this backend."
        )
    free_joints = [
        joint
        for joint in range(model.njnt)
        if int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if len(free_joints) > 1:
        raise BackendInvariantError(
            "the MuJoCo reference backend supports at most one free joint; "
            f"found {len(free_joints)}"
        )
    free_joint_id = free_joints[0] if free_joints else None

    top_level_bodies = [
        body for body in range(1, model.nbody) if int(model.body_parentid[body]) == 0
    ]
    if len(top_level_bodies) != 1:
        raise BackendInvariantError(
            "the MuJoCo reference backend supports exactly one top-level kinematic "
            f"tree; found {len(top_level_bodies)}"
        )
    root_body_id = top_level_bodies[0]
    root_body_name = _required_name(model, int(mujoco.mjtObj.mjOBJ_BODY), root_body_id, "root body")
    if free_joint_id is not None and int(model.jnt_bodyid[free_joint_id]) != root_body_id:
        raise BackendInvariantError(
            "the MuJoCo reference backend requires the free joint to be attached "
            f"to the root body {root_body_name!r}"
        )

    joint_ids: list[int] = []
    joint_names: list[str] = []
    for joint in range(model.njnt):
        if joint == free_joint_id:
            continue
        joint_type = int(model.jnt_type[joint])
        if joint_type not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            raise BackendInvariantError(
                "the MuJoCo reference backend supports only scalar hinge/slide joints; "
                f"joint id {joint} has type {joint_type}"
            )
        joint_ids.append(joint)
        joint_names.append(_required_name(model, int(mujoco.mjtObj.mjOBJ_JOINT), joint, "joint"))
    unique_joint_names = _unique_names(joint_names, kind="joint")
    if not unique_joint_names:
        raise BackendInvariantError(
            "the MuJoCo reference backend requires at least one scalar hinge/slide joint"
        )

    joint_name_by_id = {joint: name for joint, name in zip(joint_ids, unique_joint_names)}
    joint_id_set = set(joint_ids)
    native_actuators: dict[str, MujocoNativeActuatorConfig] = {}
    seen_joint_kinds: set[tuple[str, str]] = set()
    for actuator in range(model.nu):
        transmission = int(model.actuator_trntype[actuator])
        if transmission != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise BackendInvariantError(
                "the MuJoCo reference backend supports only joint-transmission "
                f"actuators; actuator id {actuator} uses transmission {transmission}"
            )
        joint_id = int(model.actuator_trnid[actuator, 0])
        if joint_id not in joint_id_set:
            raise BackendInvariantError(
                "the MuJoCo reference backend requires actuators to target a "
                f"supported scalar joint; actuator id {actuator} targets joint {joint_id}"
            )
        if int(model.actuator_ctrlnum[actuator]) != 1:
            raise BackendInvariantError(
                "the MuJoCo reference backend supports only single-input actuators; "
                f"actuator id {actuator} has {int(model.actuator_ctrlnum[actuator])} ctrl inputs"
            )
        actuator_name = _required_name(
            model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), actuator, "actuator"
        )
        if actuator_name in native_actuators:
            raise BackendInvariantError(f"MuJoCo actuator names are not unique: {actuator_name!r}")
        joint_name = joint_name_by_id[joint_id]
        target_kind = _native_target_kind(model, actuator)
        pair = (joint_name, target_kind)
        if pair in seen_joint_kinds:
            raise BackendInvariantError(
                f"multiple native {target_kind!r} actuators target joint {joint_name!r}; "
                "the neutral joint-addressed path would be ambiguous"
            )
        seen_joint_kinds.add(pair)
        ctrl_range = (
            (
                float(model.actuator_ctrlrange[actuator, 0]),
                float(model.actuator_ctrlrange[actuator, 1]),
            )
            if bool(model.actuator_ctrllimited[actuator])
            else None
        )
        native_actuators[actuator_name] = MujocoNativeActuatorConfig(
            name=actuator_name,
            joint_name=joint_name,
            target_kind=target_kind,
            ctrl_index=int(model.actuator_ctrladr[actuator]),
            gear=float(model.actuator_gear[actuator, 0]),
            ctrl_range=ctrl_range,
        )

    default_joint_positions = np.array(
        [model.qpos0[int(model.jnt_qposadr[joint])] for joint in joint_ids],
        dtype=np.float64,
    )
    lower = np.empty(len(joint_ids), dtype=np.float64)
    upper = np.empty(len(joint_ids), dtype=np.float64)
    for index, joint in enumerate(joint_ids):
        if bool(model.jnt_limited[joint]):
            lower[index] = float(model.jnt_range[joint, 0])
            upper[index] = float(model.jnt_range[joint, 1])
        else:
            lower[index] = -np.inf
            upper[index] = np.inf

    body_names: list[str] = []
    body_ids: dict[str, int] = {}
    for body in range(1, model.nbody):
        name = _named_entity(model, int(mujoco.mjtObj.mjOBJ_BODY), body)
        if name is None:
            continue
        body_names.append(name)
        body_ids[name] = body

    site_names: list[str] = []
    articulation_sites: list[str] = []
    for site in range(model.nsite):
        name = _named_entity(model, int(mujoco.mjtObj.mjOBJ_SITE), site)
        if name is None:
            continue
        site_names.append(name)
        if int(model.site_bodyid[site]) != 0:
            articulation_sites.append(name)

    geom_names: list[str] = []
    articulation_geoms: list[str] = []
    for geom in range(model.ngeom):
        name = _named_entity(model, int(mujoco.mjtObj.mjOBJ_GEOM), geom)
        if name is None:
            continue
        geom_names.append(name)
        if int(model.geom_bodyid[geom]) != 0:
            articulation_geoms.append(name)

    camera_names: list[str] = []
    articulation_cameras: list[str] = []
    for camera in range(model.ncam):
        name = _named_entity(model, int(mujoco.mjtObj.mjOBJ_CAMERA), camera)
        if name is None:
            continue
        camera_names.append(name)
        if int(model.cam_bodyid[camera]) != 0:
            articulation_cameras.append(name)

    articulation_name = root_body_name
    scene = MjReferenceScene(
        name=_SCENE_NAME,
        num_envs=1,
        articulation=articulation_name,
        bodies=body_names,
        articulation_bodies=body_names,
        sites=site_names,
        articulation_sites=articulation_sites,
        geoms=geom_names,
        articulation_geoms=articulation_geoms,
        cameras=camera_names,
        articulation_cameras=articulation_cameras,
    )
    articulation = MujocoArticulation(
        name=articulation_name,
        joint_names=unique_joint_names,
        root_body=root_body_name if free_joint_id is not None else None,
        default_joint_positions=default_joint_positions,
        lower_limits=lower,
        upper_limits=upper,
        native_actuators=native_actuators or None,
    )
    return _ModelLayout(
        scene=scene,
        articulation=articulation,
        root_body_id=root_body_id,
        free_joint_id=free_joint_id,
        body_ids=MappingProxyType(body_ids),
        joint_qpos_addr=np.array([model.jnt_qposadr[joint] for joint in joint_ids], dtype=np.int64),
        joint_dof_addr=np.array([model.jnt_dofadr[joint] for joint in joint_ids], dtype=np.int64),
    )


class MujocoReferenceBackend(Backend):
    """One-environment MuJoCo reference backend for the neutral contract."""

    def __init__(self, model: mujoco.MjModel) -> None:
        layout = _inspect_model(model)
        self._model = model
        self._data: mujoco.MjData | None = mujoco.MjData(model)
        self._settings = BackendSettings(_SCENE_NAME, 1, float(model.opt.timestep))
        native_actuators = layout.articulation.native_actuators
        native_kinds = (
            {config.target_kind for config in native_actuators.values()}
            if native_actuators is not None
            else set()
        )
        self._capabilities = BackendCapabilities(
            state_write=True,
            native_position_control="position" in native_kinds,
            native_velocity_control="velocity" in native_kinds,
            native_torque_control="torque" in native_kinds,
            soft_torque_control=True,
        )
        self._scene = layout.scene
        self._articulation = layout.articulation
        self._articulations: Mapping[str, BackendArticulation] = MappingProxyType(
            {layout.articulation.name: layout.articulation}
        )
        self._props: Mapping[str, BackendProp] = MappingProxyType({})
        self._root_body_id = layout.root_body_id
        self._free_joint_id = layout.free_joint_id
        self._body_ids = layout.body_ids
        self._joint_qpos_addr = layout.joint_qpos_addr
        self._joint_dof_addr = layout.joint_dof_addr
        self._native_kinds = native_kinds
        self._native_by_joint_kind: dict[tuple[str, str], MujocoNativeActuatorConfig] = (
            {
                (config.joint_name, config.target_kind): config
                for config in native_actuators.values()
            }
            if native_actuators is not None
            else {}
        )
        self._closed = False
        self._stepping = False
        # Prime derived xpos/xquat so the first reads observe qpos0, not zeros.
        mujoco.mj_forward(model, self._require_data())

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
        """The one articulation descriptor keyed by its name."""
        return self._articulations

    @property
    def props(self) -> Mapping[str, BackendProp]:
        """The empty prop mapping (props are out of the reference slice)."""
        return self._props

    def _require_data(self) -> mujoco.MjData:
        if self._closed or self._data is None:
            raise BackendClosedError(self._settings.name)
        return self._data

    def _require_articulation(self, name: str) -> MujocoArticulation:
        require_name(name, field="articulation")
        if name != self._articulation.name:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=name,
                available=(self._articulation.name,),
            )
        return self._articulation

    def _body_id(self, body: str) -> int:
        require_name(body, field="body")
        body_id = self._body_ids.get(body)
        if body_id is None:
            raise UnknownEntityError(
                entity_kind="body",
                name=body,
                available=self._scene.bodies(articulation=self._articulation.name),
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

    def read_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return raw ``qpos``/``qvel`` for the selected joints, declared order."""
        data = self._require_data()
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
        descriptor = self._require_articulation(articulation)
        names = require_optional_names(joint_names, field="joint_names")
        if names is None:
            indices = np.arange(len(descriptor.joint_names), dtype=np.int64)
        else:
            indices = descriptor.resolve_joint_indices(names)
        qpos_addresses = self._joint_qpos_addr[indices]
        dof_addresses = self._joint_dof_addr[indices]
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
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
        self._require_articulation(name)
        rows = int(ids.shape[0])
        position = _replicate_rows(
            np.asarray(data.xpos[self._root_body_id], dtype=np.float64), rows
        )
        quaternion = _replicate_rows(
            np.asarray(data.xquat[self._root_body_id], dtype=np.float64), rows
        )
        if self._free_joint_id is None:
            linear = np.zeros((rows, 3), dtype=np.float64)
            angular = np.zeros((rows, 3), dtype=np.float64)
            return position, quaternion, linear, angular
        dof = int(self._model.jnt_dofadr[self._free_joint_id])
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
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
        self._require_articulation(name)
        body_id = self._body_id(body)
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
        """Reject site reads: the reference slice only exposes joint/root/body reads."""
        self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
        self._require_articulation(name)
        require_name(site, field="site")
        raise NotImplementedError(f"{type(self).__name__}.read_site_pose is not implemented")

    def read_com_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Reject centre-of-mass reads: the reference slice only exposes joint/root/body reads."""
        self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
        require_name(name, field="name")
        raise NotImplementedError(f"{type(self).__name__}.read_com_state is not implemented")

    def write_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute ``qpos``/``qvel`` for the named joints; no forward."""
        data = self._require_data()
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
        descriptor = self._require_articulation(articulation)
        names = require_names(joint_names, field="joint_names")
        indices = descriptor.resolve_joint_indices(names)
        rows = int(ids.shape[0])
        require_matrix(position, field="position", rows=rows, columns=len(names))
        if velocity is not None:
            require_matrix(velocity, field="velocity", rows=rows, columns=len(names))
        qpos_addresses = self._joint_qpos_addr[indices]
        dof_addresses = self._joint_dof_addr[indices]
        for row, env in enumerate(ids.tolist()):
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
        """Write the free root's raw ``qpos``/``qvel``; no forward or step.

        ``position``, ``quaternion_wxyz`` and the velocities are world-frame;
        the quaternion is normalized before it enters ``qpos``.  MuJoCo stores
        the free joint's angular velocity in the body frame, so the written
        value is ``R.T @ angular_velocity`` for the written orientation.  The
        write never calls ``mj_forward``: derived pose reads stay stale until
        ``on_reset``.
        """
        data = self._require_data()
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
        self._require_articulation(name)
        rows = int(ids.shape[0])
        require_matrix(position, field="position", rows=rows, columns=3)
        require_matrix(
            quaternion_wxyz,
            field="quaternion_wxyz",
            rows=rows,
            columns=4,
        )
        require_quaternion_rows(quaternion_wxyz, field="quaternion_wxyz")
        require_matrix(
            linear_velocity,
            field="linear_velocity",
            rows=rows,
            columns=3,
        )
        require_matrix(
            angular_velocity,
            field="angular_velocity",
            rows=rows,
            columns=3,
        )
        if self._free_joint_id is None:
            raise InvalidBackendRequest(
                field="name",
                expected="an articulation with a free root",
                actual=f"fixed-root articulation {name!r}",
            )
        qpos_address = int(self._model.jnt_qposadr[self._free_joint_id])
        dof_address = int(self._model.jnt_dofadr[self._free_joint_id])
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
        NDArray[np.int64],
        int,
    ]:
        """Validate a joint-addressed control write before touching the engine."""
        data = self._require_data()
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
        descriptor = self._require_articulation(articulation)
        names = require_names(joint_names, field="joint_names")
        indices = descriptor.resolve_joint_indices(names)
        rows = int(ids.shape[0])
        require_matrix(values, field=field, rows=rows, columns=len(names))
        return data, ids, names, indices, rows

    def _native_config(self, joint_name: str, kind: NativeTargetKind) -> MujocoNativeActuatorConfig:
        """Return the unique native actuator for a joint and target kind."""
        config = self._native_by_joint_kind.get((joint_name, kind))
        if config is None:
            raise InvalidBackendRequest(
                field="joint_names",
                expected=f"a joint with a native {kind} target",
                actual=f"joint {joint_name!r} has no native {kind} target",
            )
        return config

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
        configs = [self._native_config(name, kind) for name in names]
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
        data, ids, names, _indices, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        self._write_native(
            data,
            ids,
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
        data, ids, names, _indices, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        self._write_native(
            data,
            ids,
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
        data, ids, names, _indices, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, target, field="target"
        )
        self._write_native(
            data,
            ids,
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
        """Apply joint-space torques through ``qfrc_applied``.

        The write persists until it is rewritten or ``on_reset`` clears it.
        """
        data, ids, _names, indices, _rows = self._prepare_joint_target_write(
            env_ids, articulation, joint_names, torque, field="torque"
        )
        if not self._capabilities.soft_torque_control:
            self._unsupported("soft_torque_control", "joint_torque")
        dof_addresses = self._joint_dof_addr[indices]
        for row, _env in enumerate(ids.tolist()):
            data.qfrc_applied[dof_addresses] = torque[row]

    def read_camera_frame(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        camera: str,
    ) -> CameraFrame:
        """Reject camera reads: the reference slice declares ``camera_read=False``."""
        self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
        require_name(camera, field="camera")
        self._unsupported("camera_read", "camera_frame")

    def read_contact_manifold(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        group: str,
    ) -> ContactManifold:
        """Reject contact reads: the reference slice declares ``contact_read=False``."""
        self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
        require_name(group, field="group")
        self._unsupported("contact_read", "contact_manifold")

    def read_jacobian(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        name: str,
    ) -> NDArray[np.float64]:
        """Reject jacobian reads: the reference slice declares ``jacobian_read=False``."""
        self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
        self._require_articulation(articulation)
        require_name(name, field="name")
        self._unsupported("jacobian_read", "jacobian")

    def read_geometry(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        other: str | None = None,
    ) -> NDArray[np.float64]:
        """Reject geometry reads: the reference slice declares ``geometry_read=False``."""
        self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
        require_name(name, field="name")
        if other is not None:
            require_name(other, field="other")
        self._unsupported("geometry_read", "geometry")

    def write_model_parameter(
        self,
        name: str,
        fields: Mapping[str, float | NDArray[np.float64]],
    ) -> None:
        """Reject model edits: the reference slice declares ``model_edit=False``."""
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
        """Clear engine transients, then recompute derived state with ``mj_forward``.

        Clears ``ctrl``, ``qfrc_applied``, ``xfrc_applied`` and the solver
        warm-start cache (``qacc_warmstart``) for the whole single environment
        without touching ``qpos``/``qvel``.  ``mj_forward`` then rebuilds
        kinematics plus the contact and constraint caches from that state.  It
        never steps and never writes pose or velocity.
        """
        data = self._require_data()
        normalize_env_ids(env_ids, self._settings.num_envs)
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
