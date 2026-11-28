"""The MuJoCo-family quantity primitive."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from unigym.backends.shared.mjfamily.quantity import MjFamilyQuantity
from unigym.core import quat
from unigym.env.backends.quantity import (
    QuantityBackend,
    UnknownQuantityError,
    UnsupportedQuantityError,
)

_XML = """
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
          <site name="ee" pos="0 0 .1" size=".01"/>
          <site pos=".05 0 0" size=".01"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _env(num_envs: int = 1):
    """Build a minimal live free-root env face over a real MjModel/MjData."""
    model = mujoco.MjModel.from_xml_string(_XML)
    root = model.joint("root")
    free_qpos = int(model.jnt_qposadr[root.id])
    free_dof = int(model.jnt_dofadr[root.id])
    jadr = np.asarray(
        [model.jnt_qposadr[model.joint(name).id] for name in ("shoulder", "elbow")],
        dtype=np.int64,
    )
    jdr = np.asarray(
        [model.jnt_dofadr[model.joint(name).id] for name in ("shoulder", "elbow")],
        dtype=np.int64,
    )
    art = SimpleNamespace(
        joint_names=("shoulder", "elbow"),
        jadr_art=jadr,
        jdr_art=jdr,
        free_qpos_adr=free_qpos,
        free_dof_adr=free_dof,
    )
    datas = [mujoco.MjData(model) for _ in range(num_envs)]
    for env_index, data in enumerate(datas):
        data.qpos[jadr] = (0.1 + env_index, 0.2 + env_index)
        data.qvel[jdr] = (1.0 + env_index, 2.0 + env_index)
        data.qpos[free_qpos : free_qpos + 3] = (1.0 + env_index, 2.0, 3.0)
        yaw = 0.4 + 0.1 * env_index
        data.qpos[free_qpos + 3 : free_qpos + 7] = (
            float(np.cos(yaw / 2.0)),
            0.0,
            0.0,
            float(np.sin(yaw / 2.0)),
        )
        data.qvel[free_dof : free_dof + 3] = (0.5, -0.25, 1.5 + env_index)
        data.qvel[free_dof + 3 : free_dof + 6] = (0.1, 0.2, 0.3 + env_index)
        mujoco.mj_forward(model, data)
    env = SimpleNamespace(
        mj_model=model, mj_datas=datas, num_envs=num_envs, articulations={"arm": art}
    )
    return env, datas[0]


def _site_row(model, data) -> np.ndarray:
    """The direct ``site_xpos``/``site_xmat`` reference row for site ``ee``."""
    site_id = int(model.site("ee").id)
    pos = np.asarray(data.site_xpos[site_id], dtype=np.float64)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(data.site_xmat[site_id], dtype=np.float64))
    return np.concatenate((pos, quat))


def test_read_position_is_full_order_float64_and_detached():
    env, data = _env()
    out = MjFamilyQuantity(env).read("articulation/arm/joint_position")
    assert out.dtype == np.float64
    assert out.shape == (1, 2)
    np.testing.assert_allclose(out[0], [0.1, 0.2])
    out[0, 0] = 99.0
    assert data.qpos[env.articulations["arm"].jadr_art[0]] == pytest.approx(0.1)


def test_describe_reports_the_canonical_contract():
    env, _ = _env()
    spec = MjFamilyQuantity(env).describe("articulation/arm/joint_velocity")
    assert spec.qid == "articulation/arm/joint_velocity"
    assert spec.shape == (2,)
    assert spec.order == ("shoulder", "elbow")
    assert spec.frame == "joint"
    assert spec.unit == "rad/s"


def test_quantities_lists_joint_base_and_named_site_leaves():
    env, _ = _env()
    names = set(MjFamilyQuantity(env).quantities())
    assert names == {
        "articulation/arm/joint_position",
        "articulation/arm/joint_velocity",
        "articulation/arm/base/pose",
        "articulation/arm/base/twist_w",
        "site/ee/pose",
    }


def test_describe_reports_the_base_contracts():
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    pose = primitive.describe("articulation/arm/base/pose")
    assert pose.qid == "articulation/arm/base/pose"
    assert pose.shape == (7,)
    assert pose.order == ("x", "y", "z", "qw", "qx", "qy", "qz")
    assert pose.frame == "world"
    assert pose.unit is None
    twist = primitive.describe("articulation/arm/base/twist_w")
    assert twist.qid == "articulation/arm/base/twist_w"
    assert twist.shape == (6,)
    assert twist.order == ("vx", "vy", "vz", "wx", "wy", "wz")
    assert twist.frame == "world"
    assert twist.unit is None


def test_read_base_pose_is_world_wxyz_float64_and_detached():
    env, data = _env()
    art = env.articulations["arm"]
    start = art.free_qpos_adr
    out = MjFamilyQuantity(env).read("articulation/arm/base/pose")
    assert out.dtype == np.float64
    assert out.shape == (1, 7)
    np.testing.assert_array_equal(out[0], data.qpos[start : start + 7])
    out[0, 0] = 99.0
    assert data.qpos[start] != 99.0


def test_read_base_twist_world_linear_and_rotated_angular():
    env, data = _env()
    art = env.articulations["arm"]
    qpos_start = art.free_qpos_adr
    dof_start = art.free_dof_adr
    quat_w = np.asarray(data.qpos[qpos_start + 3 : qpos_start + 7], dtype=np.float64)
    ang_vel_b = np.asarray(data.qvel[dof_start + 3 : dof_start + 6], dtype=np.float64)
    expected_ang_w = quat.to_rotmat(quat_w) @ ang_vel_b
    out = MjFamilyQuantity(env).read("articulation/arm/base/twist_w")
    assert out.dtype == np.float64
    assert out.shape == (1, 6)
    np.testing.assert_array_equal(out[0, :3], data.qvel[dof_start : dof_start + 3])
    np.testing.assert_array_equal(out[0, 3:], expected_ang_w)


def test_base_read_selects_env_rows_and_keeps_order():
    env, _ = _env(num_envs=3)
    art = env.articulations["arm"]
    start = art.free_qpos_adr
    primitive = MjFamilyQuantity(env)
    out = primitive.read("articulation/arm/base/pose", env_ids=[2, 0])
    expected = np.stack(
        [np.asarray(env.mj_datas[index].qpos[start : start + 7]) for index in (2, 0)],
        axis=0,
    )
    assert out.shape == (2, 7)
    np.testing.assert_array_equal(out, expected)
    empty_pose = primitive.read("articulation/arm/base/pose", env_ids=[])
    assert empty_pose.shape == (0, 7)
    empty = primitive.read("articulation/arm/base/twist_w", env_ids=[])
    assert empty.shape == (0, 6)


def test_describe_reports_the_native_site_contract():
    env, _ = _env()
    spec = MjFamilyQuantity(env).describe("site/ee/pose")
    assert spec.qid == "site/ee/pose"
    assert spec.shape == (7,)
    assert spec.order == ("x", "y", "z", "qw", "qx", "qy", "qz")
    assert spec.frame == "world"
    assert spec.unit is None


def test_read_site_pose_is_world_wxyz_float64_and_detached():
    env, data = _env()
    expected = _site_row(env.mj_model, data)
    out = MjFamilyQuantity(env).read("site/ee/pose")
    assert out.dtype == np.float64
    assert out.shape == (1, 7)
    np.testing.assert_array_equal(out[0], expected)
    out[0, 0] = 99.0
    assert data.site_xpos[int(env.mj_model.site("ee").id)][0] != 99.0


def test_site_read_selects_env_rows_and_keeps_empty_selection():
    env, _ = _env(num_envs=3)
    primitive = MjFamilyQuantity(env)
    out = primitive.read("site/ee/pose", env_ids=[2, 0])
    expected = np.stack(
        [_site_row(env.mj_model, env.mj_datas[index]) for index in (2, 0)],
        axis=0,
    )
    assert out.shape == (2, 7)
    np.testing.assert_array_equal(out, expected)
    empty = primitive.read("site/ee/pose", env_ids=[])
    assert empty.shape == (0, 7)


def test_read_site_by_id_serves_an_unnamed_site():
    env, data = _env()
    model = env.mj_model
    unnamed = next(index for index in range(model.nsite) if not model.site(index).name)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(data.site_xmat[unnamed], dtype=np.float64))
    expected = np.concatenate((np.asarray(data.site_xpos[unnamed], dtype=np.float64), quat))
    out = MjFamilyQuantity(env).read_site(unnamed)
    np.testing.assert_array_equal(out[0], expected)
    with pytest.raises(UnknownQuantityError, match="outside"):
        MjFamilyQuantity(env).read_site(model.nsite)


def test_unknown_site_names_the_available_sites():
    env, _ = _env()
    with pytest.raises(UnknownQuantityError, match="available"):
        MjFamilyQuantity(env).read("site/missing/pose")
    with pytest.raises(UnknownQuantityError, match="ee"):
        MjFamilyQuantity(env).describe("site/missing/pose")


def test_half_resolved_free_root_pose_ok_and_twist_unsupported():
    env, _ = _env()
    art = env.articulations["arm"]
    art.free_dof_adr = None
    primitive = MjFamilyQuantity(env)
    assert primitive.read("articulation/arm/base/pose").shape == (1, 7)
    with pytest.raises(UnsupportedQuantityError, match="free_dof_adr"):
        primitive.read("articulation/arm/base/twist_w")
    names = set(primitive.quantities())
    assert "articulation/arm/base/pose" in names
    assert "articulation/arm/base/twist_w" not in names


def test_fixed_root_base_reads_are_unsupported():
    env, _ = _env()
    art = env.articulations["arm"]
    art.free_qpos_adr = None
    art.free_dof_adr = None
    primitive = MjFamilyQuantity(env)
    with pytest.raises(UnsupportedQuantityError, match="arm"):
        primitive.read("articulation/arm/base/pose")
    with pytest.raises(UnsupportedQuantityError, match="arm"):
        primitive.read("articulation/arm/base/twist_w")
    with pytest.raises(UnsupportedQuantityError, match="arm"):
        primitive.describe("articulation/arm/base/pose")
    assert "articulation/arm/base/pose" not in primitive.quantities()


def test_read_many_and_env_selection():
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    out = primitive.read_many(
        ["articulation/arm/joint_position", "articulation/arm/joint_velocity"],
        env_ids=[0],
    )
    assert out["articulation/arm/joint_position"].shape == (1, 2)
    np.testing.assert_allclose(out["articulation/arm/joint_velocity"][0], [1.0, 2.0])
    empty = primitive.read("articulation/arm/joint_position", env_ids=[])
    assert empty.shape == (0, 2)


def test_matches_the_quantity_backend_protocol():
    env, _ = _env()
    assert isinstance(MjFamilyQuantity(env), QuantityBackend)


def test_missing_address_table_is_unsupported():
    env, _ = _env()
    env.articulations["arm"].jadr_art = None
    with pytest.raises(UnsupportedQuantityError, match="jadr_art"):
        MjFamilyQuantity(env).read("articulation/arm/joint_position")


def test_unknown_quantity_articulation_and_env_fail_loud():
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    with pytest.raises(UnknownQuantityError, match="unknown quantity"):
        primitive.read("articulation/arm/base_pose")
    with pytest.raises(UnknownQuantityError, match="unknown articulation"):
        primitive.read("articulation/leg/joint_position")
    with pytest.raises(UnknownQuantityError, match="outside"):
        primitive.read("articulation/arm/joint_position", env_ids=[1])
