"""AB evidence: the MuJoCo-family query/obs joint projections equal the primitive.

The primitive is the single state source; the query (live, f64, full order) and
the tick observations (f32, policy/full order) are projections over it.  These
tests build a real ``MjModel``/``MjData`` and a real observation registry, then
compare each projection against the primitive's canonical full order by name.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest
import torch

from unigym.backends.obs_schema import build_schema
from unigym.backends.shared.mjfamily.articulation_obs import (
    MjSiteHandle,
    refresh_articulation_obs,
    refresh_obs_sources,
)
from unigym.backends.shared.mjfamily.cameras.helpers import rotmat_to_quat
from unigym.backends.shared.mjfamily.model.model_set import build_model_set
from unigym.backends.shared.mjfamily.model.provider import MujocoModelProvider
from unigym.backends.shared.mjfamily.quantity import MjFamilyQuantity
from unigym.backends.shared.mjfamily.query import MjFamilyQuery
from unigym.core import quat
from unigym.env.obs import ObservationConfig, ObservationRegistry
from unigym.model import ModelSet
from unigym.query import ComRef, ObjectRef
from unigym.query.errors import QueryCapabilityError, QueryReferenceError
from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime

_ARM = "arm"
_FULL = ("shoulder", "elbow", "wrist")
_POLICY = ("wrist", "shoulder")
_Q0 = (0.1, 0.2, 0.3)

_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <geom size=".1"/>
      <body name="link" pos="0 0 .2">
        <joint name="shoulder" type="hinge" axis="0 0 1"/>
        <geom size=".05"/>
        <body name="tip" pos="0 0 .2">
          <joint name="elbow" type="hinge" axis="0 0 1"/>
          <geom size=".05"/>
          <body name="wrist_link" pos="0 0 .2">
            <joint name="wrist" type="hinge" axis="0 0 1"/>
            <geom size=".05"/>
            <site name="ee" pos="0 0 .1" size=".01"/>
          <site pos=".05 .02 .3" size=".01"/>
          </body>
        </body>
      </body>
    </body>
    <body pos="-0.4 -0.3 0.6">
      <geom size=".03"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder"/>
    <motor joint="elbow"/>
  </actuator>
</mujoco>
"""

_FREE_XML = """
<mujoco>
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint name="root"/>
      <geom size=".1"/>
      <body name="link" pos="0 0 .2">
        <joint name="shoulder" type="hinge" axis="0 0 1"/>
        <geom size=".05"/>
        <body name="tip" pos="0 0 .2">
          <joint name="elbow" type="hinge" axis="0 0 1"/>
          <geom size=".05"/>
          <body name="wrist_link" pos="0 0 .2">
            <joint name="wrist" type="hinge" axis="0 0 1"/>
            <geom size=".05"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


_PROP_BODY = """
    <body name="Prop_crate" pos="0.5 -0.2 1.3">
      <freejoint name="Prop_crate_free"/>
      <geom size=".05"/>
    </body>
"""


class _FreePropBackend:
    """Only the free-prop declaration face the primitive reads."""

    def __init__(self, addresses: dict[str, tuple[int, int, int]]) -> None:
        self._addresses = dict(addresses)

    def free_prop_names(self) -> list[str]:
        return list(self._addresses)

    def free_addresses(self, name: str) -> tuple[int, int, int]:
        return self._addresses[name]


class _ManagerPropBackend:
    """The prop-manager face for articulated props (no free rigid props)."""

    def __init__(
        self,
        poses: dict[str, tuple[torch.Tensor, torch.Tensor]],
        joints: dict[str, dict[str, torch.Tensor]],
    ) -> None:
        self._poses = dict(poses)
        self._joints = dict(joints)

    def free_prop_names(self) -> list[str]:
        return []

    def free_addresses(self, name: str) -> tuple[int, int, int]:
        raise KeyError(name)

    def get_world_poses(self, env=None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        del env
        return dict(self._poses)

    def get_joint_states(self, env=None) -> dict[str, dict[str, torch.Tensor]]:
        del env
        return dict(self._joints)


@dataclass(frozen=True)
class _DeclaredSpec:
    """The declared prop name the observation schema reads."""

    name: str


@dataclass(frozen=True)
class _DeclaredProp:
    """One declared prop handler face for the observation schema."""

    spec: _DeclaredSpec
    joints: tuple[str, ...] = ()


class _PropManagerFace:
    """The prop-manager declaration face the schema builder reads."""

    def __init__(self, objects: dict[str, tuple[str, ...]]) -> None:
        self._handlers = tuple(
            _DeclaredProp(_DeclaredSpec(name), joints) for name, joints in objects.items()
        )


@dataclass
class _EnvFace:
    """The live env face the query/obs projections read (real model + data)."""

    num_envs: int
    mj_model: mujoco.MjModel
    mj_datas: list[mujoco.MjData]
    _datas: list[mujoco.MjData]
    model_set: ModelSet
    articulations: dict[str, ArticulationRuntime]
    controls: dict[str, ControlRuntime]
    obs: ObservationRegistry | None = None
    prop_backend: _FreePropBackend | _ManagerPropBackend | None = None
    contact_manager: None = None
    camera_manager: None = None
    _spawn_xy: tuple[float, float] = (0.0, 0.0)
    _spawn_height: float = 1.0
    _spawn_yaw: float = 0.0
    _obs_sites: tuple[MjSiteHandle, ...] = ()


def _face(
    num_envs: int = 2,
    *,
    free_root: bool = False,
    sites: tuple[str, ...] = (),
    prop: str | None = None,
    manager: _ManagerPropBackend | None = None,
    object_names: tuple[str, ...] = (),
    object_joints: tuple[str, ...] = (),
) -> _EnvFace:
    """Build a real compiled model, per-env data and the policy/full tables."""
    xml = _FREE_XML if free_root else _XML
    if prop is not None:
        xml = xml.replace("  </worldbody>", _PROP_BODY + "  </worldbody>")
    model = mujoco.MjModel.from_xml_string(xml)
    joint_ids = {name: model.joint(name).id for name in _FULL}
    jadr = np.asarray([model.jnt_qposadr[joint_ids[name]] for name in _FULL], dtype=np.int64)
    jdr = np.asarray([model.jnt_dofadr[joint_ids[name]] for name in _FULL], dtype=np.int64)
    policy_index = [_FULL.index(name) for name in _POLICY]

    art = ArticulationRuntime(
        name=_ARM,
        root="free" if free_root else "fixed",
        joint_names=_FULL,
        q0=torch.tensor(_Q0, dtype=torch.float32),
        spawn={"pos": [0.0, 0.0, 1.0]},
        base_body="base",
    )
    art.robot_joint_names = _FULL
    art.jadr_art = jadr
    art.jdr_art = jdr
    art.jadr_pol = jadr[policy_index]
    art.jdr_pol = jdr[policy_index]
    art.q0_mj = np.asarray(art.q0, dtype=np.float64)
    free_qpos = free_dof = None
    if free_root:
        root_joint = model.joint("root")
        free_qpos = int(model.jnt_qposadr[root_joint.id])
        free_dof = int(model.jnt_dofadr[root_joint.id])
        art.free_qpos_adr = free_qpos
        art.free_dof_adr = free_dof

    prop_backend: _FreePropBackend | _ManagerPropBackend | None = None
    prop_qpos = prop_dof = None
    if prop is not None:
        prop_joint = model.joint(f"Prop_{prop}_free")
        prop_qpos = int(model.jnt_qposadr[prop_joint.id])
        prop_dof = int(model.jnt_dofadr[prop_joint.id])
        prop_backend = _FreePropBackend(
            {prop: (int(model.body(f"Prop_{prop}").id), prop_qpos, prop_dof)}
        )

    datas = [mujoco.MjData(model) for _ in range(num_envs)]
    for env_index, data in enumerate(datas):
        if free_qpos is not None and free_dof is not None:
            yaw = 0.2 + 0.15 * env_index
            data.qpos[free_qpos : free_qpos + 3] = (0.5 + env_index, -0.2, 1.3)
            data.qpos[free_qpos + 3 : free_qpos + 7] = (
                np.cos(yaw / 2.0),
                0.0,
                0.0,
                np.sin(yaw / 2.0),
            )
            data.qvel[free_dof : free_dof + 3] = (0.3, -0.4 + env_index, 0.5)
            data.qvel[free_dof + 3 : free_dof + 6] = (0.1, 0.2 + env_index, -0.3)
        if prop_qpos is not None and prop_dof is not None:
            prop_yaw = -0.35 + 0.25 * env_index
            data.qpos[prop_qpos : prop_qpos + 3] = (0.5, -0.2 + env_index, 1.3)
            data.qpos[prop_qpos + 3 : prop_qpos + 7] = (
                np.cos(prop_yaw / 2.0),
                0.0,
                0.0,
                np.sin(prop_yaw / 2.0),
            )
            data.qvel[prop_dof : prop_dof + 3] = (0.3, -0.4, 0.5 + env_index)
            data.qvel[prop_dof + 3 : prop_dof + 6] = (0.1, 0.2 + env_index, -0.3)
        data.qpos[jadr] = np.asarray(_Q0) + float(env_index)
        data.qvel[jdr] = np.asarray([1.0, 2.0, 3.0]) + float(env_index)
        mujoco.mj_forward(model, data)

    control = ControlRuntime(
        name=_ARM,
        adapter="manual",
        articulation=_ARM,
        joint_names=_POLICY,
        q0=tuple(0.0 for _ in _POLICY),
        role="body",
    )
    ir = MujocoModelProvider().describe(model)
    model_set, _ = build_model_set(ir, single_name=_ARM)
    if manager is not None:
        prop_backend = manager
    declared = (prop,) if prop is not None else tuple(object_names)
    schema_objects = {name: object_joints for name in declared}
    face = _EnvFace(
        num_envs=num_envs,
        mj_model=model,
        mj_datas=datas,
        _datas=datas,
        model_set=model_set,
        articulations={_ARM: art},
        controls={_ARM: control},
        obs=None,
        prop_backend=prop_backend,
    )
    config = ObservationConfig(robot=(_ARM,), site=sites, object=declared)
    schema = build_schema(
        config,
        env=face,
        camera_manager=None,
        contact_manager=None,
        prop_manager=_PropManagerFace(schema_objects) if declared else None,
        sites=sites,
    )
    face.obs = ObservationRegistry(config, schema, num_envs=num_envs, device="cpu")
    return face


def _primitive(face: _EnvFace) -> MjFamilyQuantity:
    return MjFamilyQuantity(face)


def test_query_full_order_equals_primitive_full_order_element_exact():
    """Default query reads are the primitive's full asset order, f64 detached."""
    face = _face()
    primitive = _primitive(face)
    query = MjFamilyQuery(face)

    positions = query.state.joint_position(_ARM)
    velocities = query.state.joint_velocity(_ARM)
    full_positions = primitive.read(f"articulation/{_ARM}/joint_position")
    full_velocities = primitive.read(f"articulation/{_ARM}/joint_velocity")

    assert positions.dtype == torch.float64
    assert tuple(positions.shape) == (2, len(_FULL))
    assert torch.equal(positions, torch.from_numpy(full_positions))
    assert torch.equal(velocities, torch.from_numpy(full_velocities))


def test_query_subset_reorders_by_name_and_keeps_caller_order():
    """An explicit subset reorders the full row by joint name, not position."""
    face = _face()
    primitive = _primitive(face)
    query = MjFamilyQuery(face)
    subset = ("wrist", "elbow")
    columns = [_FULL.index(name) for name in subset]

    positions = query.state.joint_position(_ARM, joint_names=subset)
    velocities = query.state.joint_velocity(_ARM, joint_names=subset)
    full_positions = primitive.read(f"articulation/{_ARM}/joint_position")
    full_velocities = primitive.read(f"articulation/{_ARM}/joint_velocity")

    assert torch.equal(positions, torch.from_numpy(full_positions[:, columns]))
    assert torch.equal(velocities, torch.from_numpy(full_velocities[:, columns]))


def test_query_env_selection_keeps_caller_row_order():
    """A multi-env selection keeps duplicate/ordered rows and matches the primitive."""
    face = _face()
    primitive = _primitive(face)
    query = MjFamilyQuery(face)
    selection = [1, 0, 1]

    positions = query.state.joint_position(_ARM, env=selection)
    full_positions = primitive.read(f"articulation/{_ARM}/joint_position", env_ids=selection)

    assert tuple(positions.shape) == (3, len(_FULL))
    assert torch.equal(positions, torch.from_numpy(full_positions))


def test_obs_policy_leaves_are_the_primitive_reordered_to_policy_order():
    """``joint_pos``/``joint_vel`` are the primitive full row reordered, cast f32."""
    face = _face()
    primitive = _primitive(face)
    refresh_articulation_obs(face)
    assert face.obs is not None
    robot = face.obs.robot(_ARM)
    policy_columns = [_FULL.index(name) for name in _POLICY]

    full_positions = primitive.read(f"articulation/{_ARM}/joint_position")
    full_velocities = primitive.read(f"articulation/{_ARM}/joint_velocity")

    assert robot.policy_joint_names == _POLICY
    assert robot.joint_names == _FULL
    assert robot.joint_pos.dtype == torch.float32
    assert torch.equal(
        robot.joint_pos,
        torch.as_tensor(full_positions[:, policy_columns], dtype=torch.float32),
    )
    assert torch.equal(
        robot.joint_vel,
        torch.as_tensor(full_velocities[:, policy_columns], dtype=torch.float32),
    )


def test_obs_full_leaves_are_the_primitive_full_order():
    """``joint_pos_rel`` subtracts q0; ``joint_vel_full`` is the primitive row."""
    face = _face()
    primitive = _primitive(face)
    art = face.articulations[_ARM]
    refresh_articulation_obs(face)
    assert face.obs is not None
    robot = face.obs.robot(_ARM)

    full_positions = primitive.read(f"articulation/{_ARM}/joint_position")
    full_velocities = primitive.read(f"articulation/{_ARM}/joint_velocity")

    assert torch.equal(
        robot.joint_pos_rel,
        torch.as_tensor(full_positions - art.q0_mj, dtype=torch.float32),
    )
    assert torch.equal(
        robot.joint_vel_full,
        torch.as_tensor(full_velocities, dtype=torch.float32),
    )


def _free_root_reference(face: _EnvFace) -> dict[str, torch.Tensor]:
    """Pre-route base leaves computed directly from MjData and quat.to_rotmat."""
    art = face.articulations[_ARM]
    assert art.free_qpos_adr is not None
    assert art.free_dof_adr is not None
    qpos_adr = int(art.free_qpos_adr)
    dof_adr = int(art.free_dof_adr)
    rows: dict[str, list[np.ndarray]] = {
        leaf: []
        for leaf in (
            "base_pos_w",
            "base_quat_w",
            "base_lin_vel_w",
            "base_ang_vel_w",
            "base_lin_vel_b",
            "base_ang_vel_b",
            "gravity_b",
            "base_yaw",
        )
    }
    gravity_w = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
    for data in face.mj_datas:
        quat_w = np.asarray(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64)
        rotation = quat.to_rotmat(quat_w)
        lin_vel_w = np.asarray(data.qvel[dof_adr : dof_adr + 3], dtype=np.float64)
        ang_vel_w = rotation @ np.asarray(data.qvel[dof_adr + 3 : dof_adr + 6], dtype=np.float64)
        rows["base_pos_w"].append(np.asarray(data.qpos[qpos_adr : qpos_adr + 3], dtype=np.float64))
        rows["base_quat_w"].append(quat_w)
        rows["base_lin_vel_w"].append(lin_vel_w)
        rows["base_ang_vel_w"].append(ang_vel_w)
        rows["base_lin_vel_b"].append(rotation.T @ lin_vel_w)
        rows["base_ang_vel_b"].append(
            np.asarray(data.qvel[dof_adr + 3 : dof_adr + 6], dtype=np.float64)
        )
        rows["gravity_b"].append(rotation.T @ gravity_w)
        rows["base_yaw"].append(
            np.asarray([float(np.arctan2(rotation[1, 0], rotation[0, 0]))], dtype=np.float64)
        )
    return {
        leaf: torch.stack([torch.as_tensor(v, dtype=torch.float32) for v in values], dim=0)
        for leaf, values in rows.items()
    }


def test_free_root_query_pose_and_state_equal_primitive_element_exact():
    """Free-root query reads are the primitive base pose/world twist, f64 exact."""
    face = _face(free_root=True)
    primitive = _primitive(face)
    query = MjFamilyQuery(face)
    pose = query.state.root_pose(_ARM)
    state = query.state.root_state(_ARM)
    full_pose = primitive.read(f"articulation/{_ARM}/base/pose")
    full_twist = primitive.read(f"articulation/{_ARM}/base/twist_w")

    assert pose.pos_w.dtype == torch.float64
    assert torch.equal(pose.pos_w, torch.from_numpy(full_pose[:, :3]))
    assert torch.equal(pose.quat_wxyz, torch.from_numpy(full_pose[:, 3:7]))
    assert torch.equal(state.pos_w, torch.from_numpy(full_pose[:, :3]))
    assert torch.equal(state.quat_wxyz, torch.from_numpy(full_pose[:, 3:7]))
    assert torch.equal(state.lin_vel_w, torch.from_numpy(full_twist[:, :3]))
    assert torch.equal(state.ang_vel_w, torch.from_numpy(full_twist[:, 3:6]))


def test_free_root_obs_base_leaves_match_mjdata_reference_bit_exact():
    """Every free-root base leaf equals the direct MjData projection, f32."""
    face = _face(free_root=True)
    expected = _free_root_reference(face)
    refresh_articulation_obs(face)
    assert face.obs is not None
    snapshot = face.obs.snapshot()
    for leaf, reference in expected.items():
        value = snapshot.get(f"articulation/{_ARM}/{leaf}")
        assert value is not None, leaf
        assert value.dtype == torch.float32
        assert torch.equal(value, reference), leaf


def test_free_root_query_matches_direct_mjdata_reference():
    """Query root pose/state equal the direct MjData formula, f64 exact."""
    face = _face(free_root=True)
    art = face.articulations[_ARM]
    assert art.free_qpos_adr is not None and art.free_dof_adr is not None
    qpos_adr = int(art.free_qpos_adr)
    dof_adr = int(art.free_dof_adr)
    query = MjFamilyQuery(face)
    pose = query.state.root_pose(_ARM)
    state = query.state.root_state(_ARM)
    for row, data in enumerate(face.mj_datas):
        quat_w = np.asarray(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64)
        rotation = quat.to_rotmat(quat_w)
        np.testing.assert_array_equal(pose.pos_w[row].numpy(), data.qpos[qpos_adr : qpos_adr + 3])
        np.testing.assert_array_equal(pose.quat_wxyz[row].numpy(), quat_w)
        np.testing.assert_array_equal(
            state.lin_vel_w[row].numpy(), data.qvel[dof_adr : dof_adr + 3]
        )
        np.testing.assert_array_equal(
            state.ang_vel_w[row].numpy(),
            rotation @ data.qvel[dof_adr + 3 : dof_adr + 6],
        )


def test_fixed_root_query_errors_are_unchanged():
    """A fixed root keeps its existing QueryReferenceError for pose/state."""
    face = _face()
    query = MjFamilyQuery(face)
    with pytest.raises(QueryReferenceError):
        query.state.root_pose(_ARM)
    with pytest.raises(QueryReferenceError):
        query.state.root_state(_ARM)


def _native_body_reference(data: mujoco.MjData, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Direct ``xpos``/``xquat`` world pose reference."""
    return (
        np.asarray(data.xpos[body_id], dtype=np.float64),
        np.asarray(data.xquat[body_id], dtype=np.float64),
    )


def _unnamed_body(face: _EnvFace) -> tuple[int, str]:
    """Return the compiled id and IR synthetic name of the unnamed body."""
    body_id = next(
        index for index in range(face.mj_model.nbody) if not face.mj_model.body(index).name
    )
    ir = face.model_set.merged or next(iter(face.model_set.articulations.values()))
    name = next(body.name for body in ir.bodies if body.body_id == body_id)
    return body_id, name


def test_query_body_pose_matches_direct_mjdata_reference_element_exact():
    """A live body pose equals the direct ``xpos``/``xquat`` read."""
    face = _face()
    body_id = int(face.mj_model.body("tip").id)
    pose = MjFamilyQuery(face).state.body_pose("tip")

    assert pose.pos_w.dtype == torch.float64
    for row, data in enumerate(face.mj_datas):
        pos, quat_w = _native_body_reference(data, body_id)
        np.testing.assert_array_equal(pose.pos_w[row].numpy(), pos)
        np.testing.assert_array_equal(pose.quat_wxyz[row].numpy(), quat_w)


def test_query_unnamed_body_pose_uses_the_by_id_fallback():
    """An unnamed compiled body still reads by id through its IR name."""
    face = _face()
    body_id, name = _unnamed_body(face)
    pose = MjFamilyQuery(face).state.body_pose(name)

    for row, data in enumerate(face.mj_datas):
        pos, quat_w = _native_body_reference(data, body_id)
        np.testing.assert_array_equal(pose.pos_w[row].numpy(), pos)
        np.testing.assert_array_equal(pose.quat_wxyz[row].numpy(), quat_w)


def _native_site_reference(data: mujoco.MjData, site_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Direct ``site_xpos``/``site_xmat`` world pose reference."""
    pos = np.asarray(data.site_xpos[site_id], dtype=np.float64)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(data.site_xmat[site_id], dtype=np.float64))
    return pos, quat


def _obs_native_site_reference(data: mujoco.MjData, site_id: int) -> tuple[np.ndarray, np.ndarray]:
    """The pre-T3 observation reference: ``rotmat_to_quat`` on ``site_xmat``."""
    pos = np.asarray(data.site_xpos[site_id], dtype=np.float64)
    rot = np.asarray(data.site_xmat[site_id], dtype=np.float64).reshape(3, 3)
    return pos, rotmat_to_quat(rot)


def _unnamed_site(face: _EnvFace) -> tuple[int, str]:
    """Return the compiled id and IR synthetic name of the unnamed site."""
    site_id = next(
        index for index in range(face.mj_model.nsite) if not face.mj_model.site(index).name
    )
    ir = face.model_set.merged or next(iter(face.model_set.articulations.values()))
    name = next(site.name for site in ir.sites if site.site_id == site_id)
    return site_id, name


def test_query_site_pose_matches_direct_mjdata_reference_element_exact():
    """A live site pose equals the direct ``site_xpos``/``site_xmat`` read."""
    face = _face(sites=("ee",))
    site_id = int(face.mj_model.site("ee").id)
    pose = MjFamilyQuery(face).state.site_pose("ee")

    assert pose.pos_w.dtype == torch.float64
    for row, data in enumerate(face.mj_datas):
        pos, quat_w = _native_site_reference(data, site_id)
        np.testing.assert_array_equal(pose.pos_w[row].numpy(), pos)
        np.testing.assert_array_equal(pose.quat_wxyz[row].numpy(), quat_w)


def test_obs_native_site_leaves_match_mjdata_reference_bit_exact():
    """Native ``site`` leaves are the direct site pose, published f32."""
    face = _face(sites=("ee",))
    site_id = int(face.mj_model.site("ee").id)
    face._obs_sites = (MjSiteHandle(name="ee", kind="native", native_id=site_id),)
    refresh_obs_sources(face)
    assert face.obs is not None
    snapshot = face.obs.snapshot()
    pos = np.stack([_obs_native_site_reference(data, site_id)[0] for data in face.mj_datas], axis=0)
    quat_w = np.stack(
        [_obs_native_site_reference(data, site_id)[1] for data in face.mj_datas], axis=0
    )

    assert torch.equal(snapshot["site/ee/pos"], torch.as_tensor(pos, dtype=torch.float32))
    assert torch.equal(snapshot["site/ee/quat"], torch.as_tensor(quat_w, dtype=torch.float32))


def test_query_unnamed_native_site_keeps_working():
    """The IR synthetic site name still reads the native site by id."""
    face = _face()
    site_id, name = _unnamed_site(face)
    pose = MjFamilyQuery(face).state.site_pose(name)
    for row, data in enumerate(face.mj_datas):
        pos, quat_w = _native_site_reference(data, site_id)
        np.testing.assert_array_equal(pose.pos_w[row].numpy(), pos)
        np.testing.assert_array_equal(pose.quat_wxyz[row].numpy(), quat_w)


def test_obs_unnamed_native_site_handle_keeps_working():
    """The observation native-handle path serves the unnamed site by id."""
    probe = _face()
    site_id, name = _unnamed_site(probe)
    face = _face(num_envs=1, sites=(name,))
    face._obs_sites = (MjSiteHandle(name=name, kind="native", native_id=site_id),)
    refresh_obs_sources(face)
    assert face.obs is not None
    snapshot = face.obs.snapshot()
    pos, quat_w = _obs_native_site_reference(face.mj_datas[0], site_id)
    assert torch.equal(
        snapshot[f"site/{name}/pos"], torch.as_tensor(pos[None], dtype=torch.float32)
    )
    assert torch.equal(
        snapshot[f"site/{name}/quat"], torch.as_tensor(quat_w[None], dtype=torch.float32)
    )


def test_obs_body_site_handle_matches_body_composition_bit_exact():
    """A body-composed handle still composes the live body pose, published f32."""
    face = _face(sites=("ee",))
    body_id = int(face.mj_model.body("wrist_link").id)
    local_pos = (0.1, -0.05, 0.2)
    local_quat = (0.9, 0.0, 0.3, 0.1)
    face._obs_sites = (
        MjSiteHandle(
            name="ee",
            kind="body",
            body_id=body_id,
            local_pos=local_pos,
            local_quat=local_quat,
        ),
    )
    refresh_obs_sources(face)
    assert face.obs is not None
    snapshot = face.obs.snapshot()
    positions: list[np.ndarray] = []
    quats: list[np.ndarray] = []
    for data in face.mj_datas:
        body_pos = np.asarray(data.xpos[body_id], dtype=np.float64)
        body_quat = np.asarray(data.xquat[body_id], dtype=np.float64)
        offset = np.asarray(local_pos, dtype=np.float64)
        local = np.asarray(local_quat, dtype=np.float64)
        positions.append(body_pos + quat.to_rotmat(body_quat) @ offset)
        quats.append(quat.normalize(quat.mul(body_quat, local)))
    pos = np.stack(positions, axis=0)
    quat_w = np.stack(quats, axis=0)

    assert torch.equal(snapshot["site/ee/pos"], torch.as_tensor(pos, dtype=torch.float32))
    assert torch.equal(snapshot["site/ee/quat"], torch.as_tensor(quat_w, dtype=torch.float32))


def test_fixed_root_obs_base_leaves_keep_the_spawn_path():
    """A fixed-root refresh still derives its base leaves from the spawn."""
    face = _face()
    refresh_articulation_obs(face)
    assert face.obs is not None
    robot = face.obs.robot(_ARM)
    rows = face.num_envs
    zeros = torch.zeros(rows, 3, dtype=torch.float32)
    assert torch.equal(
        robot.base_pos_w, torch.tensor([[0.0, 0.0, 1.0]] * rows, dtype=torch.float32)
    )
    assert torch.equal(
        robot.base_quat_w, torch.tensor([[1.0, 0.0, 0.0, 0.0]] * rows, dtype=torch.float32)
    )
    assert torch.equal(robot.base_lin_vel_w, zeros)
    assert torch.equal(robot.base_ang_vel_w, zeros)
    assert torch.equal(robot.base_lin_vel_b, zeros)
    assert torch.equal(robot.base_ang_vel_b, zeros)
    assert torch.equal(
        robot.gravity_b, torch.tensor([[0.0, 0.0, -1.0]] * rows, dtype=torch.float32)
    )
    yaw = face.obs.snapshot().get(f"articulation/{_ARM}/base_yaw")
    assert yaw is not None
    assert torch.equal(yaw, torch.zeros(rows, 1, dtype=torch.float32))


def test_object_state_matches_direct_mjdata_element_exact():
    """Object state equals the direct qpos/qvel free-joint read, f64 exact."""
    face = _face(prop="crate")
    query = MjFamilyQuery(face)
    state = query.state.object_state(ObjectRef("crate"))
    assert face.prop_backend is not None
    _, qpos_adr, dof_adr = face.prop_backend.free_addresses("crate")
    for row, data in enumerate(face.mj_datas):
        quat_w = np.asarray(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64)
        rotation = quat.to_rotmat(quat_w)
        np.testing.assert_array_equal(state.pos_w[row].numpy(), data.qpos[qpos_adr : qpos_adr + 3])
        np.testing.assert_array_equal(state.quat_wxyz[row].numpy(), quat_w)
        np.testing.assert_array_equal(
            state.lin_vel_w[row].numpy(), data.qvel[dof_adr : dof_adr + 3]
        )
        np.testing.assert_array_equal(
            state.ang_vel_w[row].numpy(),
            rotation @ data.qvel[dof_adr + 3 : dof_adr + 6],
        )


def test_obs_free_prop_pose_matches_old_manager_values_bit_exact():
    """Free-prop ``pos``/``quat`` equal the old ``xpos``/``xquat`` f32 values."""
    face = _face(prop="crate")
    assert isinstance(face.prop_backend, _FreePropBackend)
    body_id = int(face.mj_model.body("Prop_crate").id)
    expected_pos = torch.stack(
        [torch.as_tensor(data.xpos[body_id], dtype=torch.float32) for data in face.mj_datas]
    )
    expected_quat = torch.stack(
        [torch.as_tensor(data.xquat[body_id], dtype=torch.float32) for data in face.mj_datas]
    )
    refresh_obs_sources(face)
    assert face.obs is not None
    snapshot = face.obs.snapshot()
    assert torch.equal(snapshot["object/crate/pos"], expected_pos)
    assert torch.equal(snapshot["object/crate/quat"], expected_quat)


def test_obs_applied_torque_matches_old_policy_slice_bit_exact():
    """Applied torque maps the full-order primitive row onto policy order, f32."""
    face = _face()
    art = face.articulations[_ARM]
    for index, data in enumerate(face.mj_datas):
        data.qfrc_actuator[art.jdr_art] = np.asarray([1.5, -2.25, 3.75]) + float(index)
    expected = torch.stack(
        [
            torch.as_tensor(data.qfrc_actuator[art.jdr_pol], dtype=torch.float32)
            for data in face.mj_datas
        ]
    )
    refresh_articulation_obs(face)
    assert face.obs is not None
    assert torch.equal(face.obs.robot(_ARM).applied_torque, expected)


def test_obs_articulated_prop_still_uses_the_manager():
    """An articulated prop's pose and joints still come from the prop manager."""
    rows = 2
    pos = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=torch.float32)
    quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    joints = {"basket": {"lid": torch.tensor([[0.25], [0.5]], dtype=torch.float32)}}
    manager = _ManagerPropBackend({"basket": (pos, quat_w)}, joints)
    face = _face(
        num_envs=rows,
        manager=manager,
        object_names=("basket",),
        object_joints=("lid",),
    )
    refresh_obs_sources(face)
    assert face.obs is not None
    snapshot = face.obs.snapshot()
    assert torch.equal(snapshot["object/basket/pos"], pos)
    assert torch.equal(snapshot["object/basket/quat"], quat_w)
    assert torch.equal(snapshot["object/basket/joints/lid"], joints["basket"]["lid"])


def test_actuator_state_matches_direct_mjdata_channels_element_exact():
    """Query actuator state equals the direct per-env MjData channel rows, f64."""
    face = _face()
    slot = int(face.mj_model.actuator("shoulder_motor").id)
    for index, data in enumerate(face.mj_datas):
        data.ctrl[slot] = 0.1 + index
        data.actuator_force[slot] = -0.2 - index
        data.actuator_length[slot] = 0.3 + index
        data.actuator_velocity[slot] = 0.4 + index
    state = MjFamilyQuery(face).actuators.state("shoulder_motor")

    assert state.env_ids.tolist() == [0, 1]
    for channel, field in (
        ("ctrl", "ctrl"),
        ("force", "actuator_force"),
        ("length", "actuator_length"),
        ("velocity", "actuator_velocity"),
    ):
        value = getattr(state, channel)
        assert value is not None
        assert value.dtype == torch.float64
        expected = [float(getattr(data, field)[slot]) for data in face.mj_datas]
        np.testing.assert_array_equal(value.numpy(), expected)


def test_actuator_state_unnamed_actuator_matches_direct_mjdata_element_exact():
    """An unnamed compiled actuator is served by the primitive's by-id path."""
    face = _face()
    model = face.mj_model
    slot = next(index for index in range(model.nu) if not model.actuator(index).name)
    ir = face.model_set.merged or next(iter(face.model_set.articulations.values()))
    row = next(actuator for actuator in ir.actuators if actuator.actuator_id == slot)
    for index, data in enumerate(face.mj_datas):
        data.ctrl[slot] = -0.5 + index
        data.actuator_force[slot] = 0.6 + index
        data.actuator_length[slot] = -0.7 + index
        data.actuator_velocity[slot] = 0.8 + index
    state = MjFamilyQuery(face).actuators.state(row.name)

    assert state.env_ids.tolist() == [0, 1]
    for channel, field in (
        ("ctrl", "ctrl"),
        ("force", "actuator_force"),
        ("length", "actuator_length"),
        ("velocity", "actuator_velocity"),
    ):
        value = getattr(state, channel)
        assert value is not None
        expected = [float(getattr(data, field)[slot]) for data in face.mj_datas]
        np.testing.assert_array_equal(value.numpy(), expected)


def _com_reference(face: _EnvFace, body_id: int, subtree: bool) -> np.ndarray:
    """Direct ``xipos``/``subtree_com`` + COM Jacobian ``@ qvel`` rows."""
    model = face.mj_model
    rows: list[np.ndarray] = []
    for data in face.mj_datas:
        position = data.subtree_com[body_id] if subtree else data.xipos[body_id]
        jacp = np.zeros((3, model.nv), dtype=np.float64)
        if subtree:
            mujoco.mj_jacSubtreeCom(model, data, jacp, body_id)
        else:
            jacr = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBodyCom(model, data, jacp, jacr, body_id)
        rows.append(np.concatenate((np.asarray(position, dtype=np.float64), jacp @ data.qvel)))
    return np.stack(rows, axis=0)


def _identity_quats(rows: int) -> torch.Tensor:
    """Return ``rows`` identity ``(w, x, y, z)`` quaternions."""
    out = torch.zeros(rows, 4, dtype=torch.float64)
    out[:, 0] = 1.0
    return out


def test_com_pose_matches_direct_xipos_and_subtree_com_element_exact():
    """``com_pose`` is the primitive COM position with identity orientation."""
    face = _face()
    query = MjFamilyQuery(face)
    model = face.mj_model
    body_id = int(model.body("tip").id)
    body = query.state.com_pose(ComRef(_ARM, body="tip"))
    expected = _com_reference(face, body_id, False)

    assert body.pos_w.dtype == torch.float64
    assert torch.equal(body.pos_w, torch.from_numpy(expected[:, :3]))
    assert torch.equal(body.quat_wxyz, _identity_quats(face.num_envs))

    base_id = int(model.body("base").id)
    subtree = query.state.com_pose(ComRef(_ARM, body="base", subtree=True))
    expected_subtree = _com_reference(face, base_id, True)
    assert torch.equal(subtree.pos_w, torch.from_numpy(expected_subtree[:, :3]))


def test_body_less_com_pose_uses_the_articulation_base_body():
    """A body-less ``com_pose`` reads the articulation's base body COM."""
    face = _face()
    query = MjFamilyQuery(face)
    body_id = int(face.mj_model.body("base").id)
    com = query.state.com_pose(ComRef(_ARM))
    np.testing.assert_array_equal(com.pos_w.numpy(), _com_reference(face, body_id, False)[:, :3])


def test_com_state_matches_direct_com_position_and_jacobian_element_exact():
    """``com_state`` equals ``xipos``/``subtree_com`` plus the COM Jacobian."""
    face = _face()
    query = MjFamilyQuery(face)
    body_id = int(face.mj_model.body("base").id)

    body = query.state.com_state(ComRef(_ARM, body="base"))
    expected_body = _com_reference(face, body_id, False)
    assert torch.equal(body.pos_w, torch.from_numpy(expected_body[:, :3]))
    assert torch.equal(body.lin_vel_w, torch.from_numpy(expected_body[:, 3:6]))

    subtree = query.state.com_state(ComRef(_ARM, body="base", subtree=True))
    expected_subtree = _com_reference(face, body_id, True)
    assert torch.equal(subtree.pos_w, torch.from_numpy(expected_subtree[:, :3]))
    assert torch.equal(subtree.lin_vel_w, torch.from_numpy(expected_subtree[:, 3:6]))


def test_com_state_env_selection_keeps_caller_row_order_element_exact():
    """A multi-env ``com_state`` keeps duplicate/ordered rows element-exact."""
    face = _face()
    query = MjFamilyQuery(face)
    body_id = int(face.mj_model.body("base").id)
    selection = [1, 0, 1]

    state = query.state.com_state(ComRef(_ARM, body="base"), env=selection)
    expected = _com_reference(face, body_id, False)[selection]

    assert tuple(state.env_ids.tolist()) == (1, 0, 1)
    assert torch.equal(state.pos_w, torch.from_numpy(expected[:, :3]))
    assert torch.equal(state.lin_vel_w, torch.from_numpy(expected[:, 3:6]))


def test_object_com_state_matches_direct_xipos_and_jacobian_element_exact():
    """``object_com_state`` equals the prop body ``xipos`` + COM Jacobian."""
    face = _face(prop="crate")
    query = MjFamilyQuery(face)
    assert face.prop_backend is not None
    body_id, _, _ = face.prop_backend.free_addresses("crate")
    com = query.state.object_com_state(ObjectRef("crate"))
    expected = _com_reference(face, body_id, False)

    assert com.pos_w.dtype == torch.float64
    assert torch.equal(com.pos_w, torch.from_numpy(expected[:, :3]))
    assert torch.equal(com.lin_vel_w, torch.from_numpy(expected[:, 3:6]))


def test_com_query_guards_are_preserved():
    """The frame, reference and missing-base-body guards still fail fast."""
    face = _face()
    query = MjFamilyQuery(face)
    query.backend = "test"
    with pytest.raises(QueryCapabilityError, match="state.com_pose"):
        query.state.com_pose(ComRef(_ARM, body="base"), frame="local")
    with pytest.raises(QueryCapabilityError, match="state.com_state"):
        query.state.com_state(ComRef(_ARM, body="base"), frame="local")
    with pytest.raises(QueryReferenceError, match="articulation"):
        query.state.com_pose(ComRef("ghost"))
    with pytest.raises(QueryReferenceError, match="body"):
        query.state.com_state(ComRef(_ARM, body="ghost"))

    face.articulations[_ARM].base_body = ""
    face.articulations[_ARM].base_body_id = None
    with pytest.raises(QueryReferenceError, match="base body"):
        query.state.com_pose(ComRef(_ARM))


def test_object_com_query_guards_are_preserved():
    """An object COM without props is still a reference error."""
    face = _face()
    query = MjFamilyQuery(face)
    with pytest.raises(QueryReferenceError, match="no props are declared"):
        query.state.object_com_state(ObjectRef("crate"))
