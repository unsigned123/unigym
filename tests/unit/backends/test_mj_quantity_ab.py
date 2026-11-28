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
import torch

from unigym.backends.obs_schema import build_schema
from unigym.backends.shared.mjfamily.articulation_obs import refresh_articulation_obs
from unigym.backends.shared.mjfamily.model.model_set import build_model_set
from unigym.backends.shared.mjfamily.model.provider import MujocoModelProvider
from unigym.backends.shared.mjfamily.quantity import MjFamilyQuantity
from unigym.backends.shared.mjfamily.query import MjFamilyQuery
from unigym.env.obs import ObservationConfig, ObservationRegistry
from unigym.model import ModelSet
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
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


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
    prop_backend: None = None
    contact_manager: None = None
    _spawn_xy: tuple[float, float] = (0.0, 0.0)
    _spawn_height: float = 1.0
    _spawn_yaw: float = 0.0


def _face(num_envs: int = 2) -> _EnvFace:
    """Build a real compiled model, per-env data and the policy/full tables."""
    model = mujoco.MjModel.from_xml_string(_XML)
    joint_ids = {name: model.joint(name).id for name in _FULL}
    jadr = np.asarray([model.jnt_qposadr[joint_ids[name]] for name in _FULL], dtype=np.int64)
    jdr = np.asarray([model.jnt_dofadr[joint_ids[name]] for name in _FULL], dtype=np.int64)
    policy_index = [_FULL.index(name) for name in _POLICY]

    art = ArticulationRuntime(
        name=_ARM,
        root="fixed",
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

    datas = [mujoco.MjData(model) for _ in range(num_envs)]
    for env_index, data in enumerate(datas):
        data.qpos[jadr] = np.asarray(_Q0) + float(env_index)
        data.qvel[jdr] = np.asarray([1.0, 2.0, 3.0]) + float(env_index)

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
    face = _EnvFace(
        num_envs=num_envs,
        mj_model=model,
        mj_datas=datas,
        _datas=datas,
        model_set=model_set,
        articulations={_ARM: art},
        controls={_ARM: control},
        obs=None,
    )
    config = ObservationConfig(robot=(_ARM,))
    schema = build_schema(
        config,
        env=face,
        camera_manager=None,
        contact_manager=None,
        prop_manager=None,
        sites=(),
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
