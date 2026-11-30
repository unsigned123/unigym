"""The MuJoCo-family quantity primitive."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from unigym.backends.shared.mjfamily.quantity import (
    AabbGeom,
    JacobianTarget,
    MjFamilyQuantity,
)
from unigym.contacts.base import ContactGroupConfig
from unigym.contacts.inventory import ContactBodyAddress, ContactInventory
from unigym.contacts.manager import ContactManager
from unigym.contacts.points import ContactPoints
from unigym.contacts.refs import ContactBodyRef
from unigym.core import quat
from unigym.env.backends.quantity import (
    QuantityBackend,
    UnknownQuantityError,
    UnsupportedQuantityError,
)
from unigym.query.base import CONTACT_SCAN_GROUP
from unigym.query.errors import QueryCapabilityError, QueryReferenceError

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
    <body name="Prop_crate" pos="0.5 -0.2 1.3">
      <freejoint name="Prop_crate_free"/>
      <geom size=".05"/>
    </body>
    <body pos="-0.5 0.0 0.6">
      <geom size=".03"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder"/>
    <motor joint="elbow"/>
  </actuator>
</mujoco>
"""


class _FreePropBackend:
    """The minimal free-prop declaration face the primitive reads."""

    def __init__(self, addresses: dict[str, tuple[int, int, int]]) -> None:
        self._addresses = dict(addresses)

    def free_prop_names(self) -> list[str]:
        return list(self._addresses)

    def free_addresses(self, name: str) -> tuple[int, int, int]:
        return self._addresses[name]


def _env(num_envs: int = 1):
    """Build a minimal live free-root env face over a real MjModel/MjData."""
    model = mujoco.MjModel.from_xml_string(_XML)
    root = model.joint("root")
    free_qpos = int(model.jnt_qposadr[root.id])
    free_dof = int(model.jnt_dofadr[root.id])
    prop_joint = model.joint("Prop_crate_free")
    prop_qpos = int(model.jnt_qposadr[prop_joint.id])
    prop_dof = int(model.jnt_dofadr[prop_joint.id])
    prop_backend = _FreePropBackend(
        {"crate": (int(model.body("Prop_crate").id), prop_qpos, prop_dof)}
    )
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
        base_body="base",
        base_body_id="base",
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
        prop_yaw = -0.3 + 0.2 * env_index
        data.qpos[prop_qpos : prop_qpos + 3] = (0.5, -0.2 + env_index, 1.3)
        data.qpos[prop_qpos + 3 : prop_qpos + 7] = (
            float(np.cos(prop_yaw / 2.0)),
            0.0,
            0.0,
            float(np.sin(prop_yaw / 2.0)),
        )
        data.qvel[prop_dof : prop_dof + 3] = (0.3, -0.4, 0.5 + env_index)
        data.qvel[prop_dof + 3 : prop_dof + 6] = (0.1, 0.2 + env_index, -0.3)
        mujoco.mj_forward(model, data)
    env = SimpleNamespace(
        mj_model=model,
        mj_datas=datas,
        num_envs=num_envs,
        articulations={"arm": art},
        prop_backend=prop_backend,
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


def test_quantities_lists_joint_torque_base_object_named_body_and_site_leaves():
    env, _ = _env()
    names = set(MjFamilyQuantity(env).quantities())
    assert names == {
        "articulation/arm/joint_position",
        "articulation/arm/joint_velocity",
        "articulation/arm/joint_torque",
        "articulation/arm/base/pose",
        "articulation/arm/base/twist_w",
        "articulation/arm/com",
        "articulation/arm/com/subtree",
        "object/crate/pose",
        "object/crate/twist_w",
        "object/crate/com",
        "site/ee/pose",
        "body/world/pose",
        "body/base/pose",
        "body/link/pose",
        "body/tip/pose",
        "body/Prop_crate/pose",
        "actuator/shoulder_motor/ctrl",
        "actuator/shoulder_motor/force",
        "actuator/shoulder_motor/length",
        "actuator/shoulder_motor/velocity",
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


def test_describe_reports_the_native_body_contract():
    """A native body pose is world wxyz, unitless, from ``xpos``/``xquat``."""
    env, _ = _env()
    spec = MjFamilyQuantity(env).describe("body/tip/pose")
    assert spec.qid == "body/tip/pose"
    assert spec.shape == (7,)
    assert spec.order == ("x", "y", "z", "qw", "qx", "qy", "qz")
    assert spec.frame == "world"
    assert spec.unit is None


def _body_row(data, body_id: int) -> np.ndarray:
    """The direct ``xpos``/``xquat`` reference row for one compiled body."""
    return np.concatenate(
        (
            np.asarray(data.xpos[body_id], dtype=np.float64),
            np.asarray(data.xquat[body_id], dtype=np.float64),
        )
    )


def test_read_body_pose_is_world_wxyz_float64_and_detached():
    """The native body pose is the compiled ``xpos``/``xquat`` row, detached."""
    env, data = _env()
    body_id = int(env.mj_model.body("tip").id)
    expected = _body_row(data, body_id)
    out = MjFamilyQuantity(env).read("body/tip/pose")
    assert out.dtype == np.float64
    assert out.shape == (1, 7)
    np.testing.assert_array_equal(out[0], expected)
    out[0, 0] = 99.0
    assert data.xpos[body_id][0] != 99.0


def test_body_read_selects_env_rows_and_keeps_empty_selection():
    """A body read keeps the caller env order and the empty selection."""
    env, _ = _env(num_envs=3)
    body_id = int(env.mj_model.body("tip").id)
    primitive = MjFamilyQuantity(env)
    out = primitive.read("body/tip/pose", env_ids=[2, 0])
    expected = np.stack(
        [_body_row(env.mj_datas[index], body_id) for index in (2, 0)],
        axis=0,
    )
    assert out.shape == (2, 7)
    np.testing.assert_array_equal(out, expected)
    assert primitive.read("body/tip/pose", env_ids=[]).shape == (0, 7)


def test_unknown_body_names_the_available_bodies():
    """An unknown body is fail-fast and lists the named compiled rows."""
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    with pytest.raises(UnknownQuantityError, match="available"):
        primitive.read("body/missing/pose")
    with pytest.raises(UnknownQuantityError, match="tip"):
        primitive.describe("body/missing/pose")


def test_read_body_by_id_serves_an_unnamed_body():
    """The by-id reader serves a body that has no compiled name."""
    env, data = _env()
    model = env.mj_model
    unnamed = next(index for index in range(model.nbody) if not model.body(index).name)
    primitive = MjFamilyQuantity(env)
    np.testing.assert_array_equal(primitive.read_body(unnamed)[0], _body_row(data, unnamed))
    with pytest.raises(UnknownQuantityError, match="outside"):
        primitive.read_body(model.nbody)
    with pytest.raises(UnknownQuantityError, match="outside"):
        primitive.read_body(-1)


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


def test_describe_reports_object_pose_and_twist_contracts():
    """An object pose/twist is world wxyz/velocity, unitless, read at a free joint."""
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    pose = primitive.describe("object/crate/pose")
    assert pose.qid == "object/crate/pose"
    assert pose.shape == (7,)
    assert pose.order == ("x", "y", "z", "qw", "qx", "qy", "qz")
    assert pose.frame == "world"
    assert pose.unit is None
    twist = primitive.describe("object/crate/twist_w")
    assert twist.qid == "object/crate/twist_w"
    assert twist.shape == (6,)
    assert twist.order == ("vx", "vy", "vz", "wx", "wy", "wz")
    assert twist.frame == "world"
    assert twist.unit is None


def test_read_object_pose_is_world_wxyz_float64_and_detached():
    """The free-prop pose is the compiled free-joint ``qpos`` row, detached."""
    env, data = _env()
    _, qpos_adr, _ = env.prop_backend.free_addresses("crate")
    out = MjFamilyQuantity(env).read("object/crate/pose")
    assert out.dtype == np.float64
    assert out.shape == (1, 7)
    np.testing.assert_array_equal(out[0], data.qpos[qpos_adr : qpos_adr + 7])
    out[0, 0] = 99.0
    assert data.qpos[qpos_adr] != 99.0


def test_read_object_twist_world_linear_and_rotated_angular():
    """The free-prop twist rotates the body-frame angular ``qvel`` into world."""
    env, data = _env()
    _, qpos_adr, dof_adr = env.prop_backend.free_addresses("crate")
    quat_w = np.asarray(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64)
    ang_vel_b = np.asarray(data.qvel[dof_adr + 3 : dof_adr + 6], dtype=np.float64)
    expected_ang_w = quat.to_rotmat(quat_w) @ ang_vel_b
    out = MjFamilyQuantity(env).read("object/crate/twist_w")
    assert out.dtype == np.float64
    assert out.shape == (1, 6)
    np.testing.assert_array_equal(out[0, :3], data.qvel[dof_adr : dof_adr + 3])
    np.testing.assert_array_equal(out[0, 3:], expected_ang_w)


def test_object_read_selects_env_rows_and_keeps_empty_selection():
    """Free-prop reads preserve the caller row order and the empty selection."""
    env, _ = _env(num_envs=3)
    _, qpos_adr, _ = env.prop_backend.free_addresses("crate")
    primitive = MjFamilyQuantity(env)
    out = primitive.read("object/crate/pose", env_ids=[2, 0])
    expected = np.stack(
        [np.asarray(env.mj_datas[index].qpos[qpos_adr : qpos_adr + 7]) for index in (2, 0)],
        axis=0,
    )
    np.testing.assert_array_equal(out, expected)
    assert primitive.read("object/crate/pose", env_ids=[]).shape == (0, 7)
    assert primitive.read("object/crate/twist_w", env_ids=[]).shape == (0, 6)


@pytest.mark.parametrize("name", ["missing", "articulated_laptop", "static_crate"])
def test_unknown_object_names_the_available_free_props(name):
    """Unknown, articulated and static prop names never enter the primitive."""
    env, _ = _env()
    with pytest.raises(UnknownQuantityError, match="available free props"):
        MjFamilyQuantity(env).read(f"object/{name}/pose")
    with pytest.raises(UnknownQuantityError, match="crate"):
        MjFamilyQuantity(env).describe(f"object/{name}/twist_w")


def test_missing_prop_backend_does_not_advertise_or_read_objects():
    """Without a prop backend, object quantities are neither listed nor readable."""
    env, _ = _env()
    env.prop_backend = None
    primitive = MjFamilyQuantity(env)
    assert not any(qid.startswith("object/") for qid in primitive.quantities())
    with pytest.raises(UnknownQuantityError, match="no prop backend"):
        primitive.read("object/crate/pose")
    with pytest.raises(UnknownQuantityError, match="no prop backend"):
        primitive.describe("object/crate/pose")


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_object_addresses_outside_the_model_are_unknown(slot):
    """A body/qpos/dof address outside the compiled model is fail-fast."""
    env, _ = _env()
    model = env.mj_model
    base = list(env.prop_backend.free_addresses("crate"))
    base[slot] = (int(model.nbody), int(model.nq), int(model.nv))[slot]
    env.prop_backend = _FreePropBackend({"crate": tuple(base)})
    with pytest.raises(UnknownQuantityError, match="outside"):
        MjFamilyQuantity(env).read("object/crate/pose")


def test_describe_reports_the_joint_torque_contract():
    """Applied torque is joint-framed, full asset order, in N·m."""
    env, _ = _env()
    spec = MjFamilyQuantity(env).describe("articulation/arm/joint_torque")
    assert spec.qid == "articulation/arm/joint_torque"
    assert spec.shape == (2,)
    assert spec.order == ("shoulder", "elbow")
    assert spec.frame == "joint"
    assert spec.unit == "N·m"


def test_read_joint_torque_is_full_order_float64_and_detached():
    """Torque reads ``qfrc_actuator`` at the full/asset address table."""
    env, data = _env()
    art = env.articulations["arm"]
    data.qfrc_actuator[art.jdr_art] = (10.0, 20.0)
    out = MjFamilyQuantity(env).read("articulation/arm/joint_torque")
    assert out.dtype == np.float64
    assert out.shape == (1, 2)
    np.testing.assert_array_equal(out[0], (10.0, 20.0))
    out[0, 0] = 99.0
    assert data.qfrc_actuator[art.jdr_art[0]] == pytest.approx(10.0)


def test_joint_torque_selects_env_rows_and_keeps_empty_selection():
    """Torque reads keep the caller env order and the empty selection."""
    env, _ = _env(num_envs=3)
    art = env.articulations["arm"]
    for index, data in enumerate(env.mj_datas):
        data.qfrc_actuator[art.jdr_art] = (10.0 + index, 20.0 + index)
    primitive = MjFamilyQuantity(env)
    out = primitive.read("articulation/arm/joint_torque", env_ids=[2, 0])
    np.testing.assert_array_equal(out, [[12.0, 22.0], [10.0, 20.0]])
    assert primitive.read("articulation/arm/joint_torque", env_ids=[]).shape == (0, 2)


def test_missing_torque_address_table_is_unsupported():
    """A missing compiled dof table cannot serve applied torque."""
    env, _ = _env()
    env.articulations["arm"].jdr_art = None
    with pytest.raises(UnsupportedQuantityError, match="jdr_art"):
        MjFamilyQuantity(env).read("articulation/arm/joint_torque")


@pytest.mark.parametrize("channel", ["ctrl", "force", "length", "velocity"])
def test_describe_reports_the_actuator_scalar_contract(channel):
    """An actuator channel is a unitless, unframed per-env scalar."""
    env, _ = _env()
    qid = f"actuator/shoulder_motor/{channel}"
    spec = MjFamilyQuantity(env).describe(qid)
    assert spec.qid == qid
    assert spec.shape == ()
    assert spec.order is None
    assert spec.frame is None
    assert spec.unit is None


def test_read_actuator_channels_are_scalar_float64_and_detached():
    """Each channel reads its compiled MjData row as a detached f64 scalar."""
    env, data = _env()
    slot = int(env.mj_model.actuator("shoulder_motor").id)
    data.ctrl[slot] = 0.375
    data.actuator_force[slot] = -1.5
    data.actuator_length[slot] = 0.25
    data.actuator_velocity[slot] = -2.5
    expected = {
        "ctrl": 0.375,
        "force": -1.5,
        "length": 0.25,
        "velocity": -2.5,
    }
    primitive = MjFamilyQuantity(env)
    for channel, value in expected.items():
        out = primitive.read(f"actuator/shoulder_motor/{channel}")
        assert out.dtype == np.float64
        assert out.shape == (1,)
        assert out[0] == value
    out = primitive.read("actuator/shoulder_motor/ctrl")
    out[0] = 99.0
    assert data.ctrl[slot] == pytest.approx(0.375)


def test_actuator_read_selects_env_rows_and_keeps_empty_selection():
    """Actuator reads preserve the caller row order and the empty selection."""
    env, _ = _env(num_envs=3)
    slot = int(env.mj_model.actuator("shoulder_motor").id)
    for index, data in enumerate(env.mj_datas):
        data.ctrl[slot] = 0.5 + index
    primitive = MjFamilyQuantity(env)
    out = primitive.read("actuator/shoulder_motor/ctrl", env_ids=[2, 0])
    np.testing.assert_array_equal(out, [2.5, 0.5])
    assert primitive.read("actuator/shoulder_motor/ctrl", env_ids=[]).shape == (0,)


def test_unknown_actuator_names_the_available_actuators():
    """An unknown actuator is fail-fast and lists the named compiled rows."""
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    with pytest.raises(UnknownQuantityError, match="available"):
        primitive.read("actuator/missing/ctrl")
    with pytest.raises(UnknownQuantityError, match="shoulder_motor"):
        primitive.describe("actuator/missing/force")


def test_read_actuator_by_id_serves_an_unnamed_actuator():
    """The by-id reader serves an actuator that has no compiled name."""
    env, data = _env()
    model = env.mj_model
    unnamed = next(index for index in range(model.nu) if not model.actuator(index).name)
    data.ctrl[unnamed] = -0.75
    data.actuator_force[unnamed] = 3.0
    data.actuator_length[unnamed] = -1.0
    data.actuator_velocity[unnamed] = 4.0
    primitive = MjFamilyQuantity(env)
    np.testing.assert_array_equal(primitive.read_actuator(unnamed, "ctrl"), [-0.75])
    np.testing.assert_array_equal(primitive.read_actuator(unnamed, "force"), [3.0])
    np.testing.assert_array_equal(primitive.read_actuator(unnamed, "length"), [-1.0])
    np.testing.assert_array_equal(primitive.read_actuator(unnamed, "velocity"), [4.0])
    with pytest.raises(UnknownQuantityError, match="outside"):
        primitive.read_actuator(model.nu, "ctrl")
    with pytest.raises(UnknownQuantityError, match="unknown actuator channel"):
        primitive.read_actuator(unnamed, "bogus")


def _com_reference(model, data, body_id: int, subtree: bool) -> np.ndarray:
    """The direct ``xipos``/``subtree_com`` + COM Jacobian reference row."""
    position = data.subtree_com[body_id] if subtree else data.xipos[body_id]
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    if subtree:
        mujoco.mj_jacSubtreeCom(model, data, jacp, body_id)
    else:
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        mujoco.mj_jacBodyCom(model, data, jacp, jacr, body_id)
    return np.concatenate((np.asarray(position, dtype=np.float64), jacp @ data.qvel))


@pytest.mark.parametrize(
    "qid",
    [
        "articulation/arm/com",
        "articulation/arm/com/tip",
        "articulation/arm/com/subtree",
        "articulation/arm/com/tip/subtree",
        "object/crate/com",
    ],
)
def test_describe_reports_the_com_contract(qid):
    """A COM quantity is world position + linear velocity, unitless, shape (6,)."""
    env, _ = _env()
    spec = MjFamilyQuantity(env).describe(qid)
    assert spec.qid == qid
    assert spec.shape == (6,)
    assert spec.order == ("x", "y", "z", "vx", "vy", "vz")
    assert spec.frame == "world"
    assert spec.unit is None


def test_quantities_advertises_base_and_object_com_but_not_body_com():
    """Only the body-less/subtree base and free-prop COM forms are advertised."""
    env, _ = _env()
    names = set(MjFamilyQuantity(env).quantities())
    assert "articulation/arm/com" in names
    assert "articulation/arm/com/subtree" in names
    assert "object/crate/com" in names
    assert "articulation/arm/com/tip" not in names


def test_read_body_com_matches_xipos_and_body_com_jacobian():
    """A body COM is ``xipos`` plus the body-COM Jacobian ``@ qvel``, detached."""
    env, data = _env()
    model = env.mj_model
    body_id = int(model.body("tip").id)
    expected = _com_reference(model, data, body_id, False)
    out = MjFamilyQuantity(env).read("articulation/arm/com/tip")
    assert out.dtype == np.float64
    assert out.shape == (1, 6)
    np.testing.assert_array_equal(out[0], expected)
    out[0, 0] = 99.0
    assert data.xipos[body_id][0] != 99.0


def test_read_body_less_com_uses_the_articulation_base_body():
    """The body-less articulation COM resolves to the declared base body."""
    env, data = _env()
    body_id = int(env.mj_model.body("base").id)
    out = MjFamilyQuantity(env).read("articulation/arm/com")
    np.testing.assert_array_equal(out[0], _com_reference(env.mj_model, data, body_id, False))


def test_read_subtree_com_matches_subtree_com_and_jacobian():
    """A subtree COM reads ``subtree_com`` plus the subtree-COM Jacobian row."""
    env, data = _env()
    model = env.mj_model
    body_id = int(model.body("base").id)
    expected = _com_reference(model, data, body_id, True)
    primitive = MjFamilyQuantity(env)
    body_subtree = primitive.read("articulation/arm/com/base/subtree")
    base_subtree = primitive.read("articulation/arm/com/subtree")
    np.testing.assert_array_equal(body_subtree[0], expected)
    np.testing.assert_array_equal(base_subtree[0], expected)


def test_com_read_selects_env_rows_and_keeps_empty_selection():
    """COM reads preserve the caller env order and the empty selection."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    body_id = int(model.body("base").id)
    primitive = MjFamilyQuantity(env)
    out = primitive.read("articulation/arm/com", env_ids=[2, 0])
    expected = np.stack(
        [_com_reference(model, env.mj_datas[index], body_id, False) for index in (2, 0)],
        axis=0,
    )
    assert out.shape == (2, 6)
    np.testing.assert_array_equal(out, expected)
    assert primitive.read("articulation/arm/com", env_ids=[]).shape == (0, 6)
    assert primitive.read("articulation/arm/com/subtree", env_ids=[]).shape == (0, 6)


def test_read_object_com_matches_xipos_and_body_com_jacobian():
    """A free-prop COM reads its compiled body ``xipos`` and COM Jacobian."""
    env, data = _env()
    model = env.mj_model
    body_id, _, _ = env.prop_backend.free_addresses("crate")
    expected = _com_reference(model, data, body_id, False)
    out = MjFamilyQuantity(env).read("object/crate/com")
    assert out.dtype == np.float64
    assert out.shape == (1, 6)
    np.testing.assert_array_equal(out[0], expected)
    out[0, 0] = 99.0
    assert data.xipos[body_id][0] != 99.0


def test_unknown_com_body_articulation_and_form_fail_loud():
    """Unknown COM bodies/articulations and malformed forms are fail-fast."""
    env, _ = _env()
    primitive = MjFamilyQuantity(env)
    with pytest.raises(UnknownQuantityError, match="available"):
        primitive.read("articulation/arm/com/missing")
    with pytest.raises(UnknownQuantityError, match="unknown articulation"):
        primitive.read("articulation/leg/com")
    with pytest.raises(UnknownQuantityError, match="unknown quantity"):
        primitive.read("articulation/arm/com/tip/bogus")


def test_read_com_by_id_serves_named_and_unnamed_bodies():
    """The by-id COM reader serves a named and an unnamed compiled body."""
    env, data = _env()
    model = env.mj_model
    primitive = MjFamilyQuantity(env)
    named = int(model.body("tip").id)
    np.testing.assert_array_equal(
        primitive.read_com(named, False)[0], _com_reference(model, data, named, False)
    )
    np.testing.assert_array_equal(
        primitive.read_com(named, True)[0], _com_reference(model, data, named, True)
    )
    unnamed = next(index for index in range(model.nbody) if not model.body(index).name)
    np.testing.assert_array_equal(
        primitive.read_com(unnamed, False)[0], _com_reference(model, data, unnamed, False)
    )
    with pytest.raises(UnknownQuantityError, match="outside"):
        primitive.read_com(model.nbody)
    with pytest.raises(UnknownQuantityError, match="outside"):
        primitive.read_com(-1)


def test_body_less_com_without_a_base_body_fails_loud():
    """An articulation with no base body cannot serve the body-less COM forms."""
    env, _ = _env()
    art = env.articulations["arm"]
    art.base_body = ""
    art.base_body_id = None
    primitive = MjFamilyQuantity(env)
    with pytest.raises(UnsupportedQuantityError, match="base body"):
        primitive.read("articulation/arm/com")
    with pytest.raises(UnsupportedQuantityError, match="base body"):
        primitive.describe("articulation/arm/com")
    assert "articulation/arm/com" not in primitive.quantities()
    assert "articulation/arm/com/subtree" not in primitive.quantities()


def test_body_less_com_falls_back_to_the_canonical_base_body():
    """The canonical base body name serves a body-less COM when no native name exists."""
    env, data = _env()
    env.articulations["arm"].base_body = ""
    body_id = int(env.mj_model.body("base").id)
    out = MjFamilyQuantity(env).read("articulation/arm/com")
    np.testing.assert_array_equal(out[0], _com_reference(env.mj_model, data, body_id, False))


def _jacobian_reference(model, data, kind: str, native_id: int, point=None):
    """The direct ``mj_jac*`` translational/rotational reference pair."""
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    if kind == "body":
        mujoco.mj_jacBody(model, data, jacp, jacr, native_id)
    elif kind == "site":
        mujoco.mj_jacSite(model, data, jacp, jacr, native_id)
    elif kind == "com_body":
        mujoco.mj_jacBodyCom(model, data, jacp, jacr, native_id)
    elif kind == "com_subtree":
        mujoco.mj_jacSubtreeCom(model, data, jacp, native_id)
    else:
        mujoco.mj_jac(model, data, jacp, jacr, point, native_id)
    return jacp, jacr


def test_read_jacobian_body_matches_mj_jacbody():
    """A body target reads the compiled body Jacobian as detached float64."""
    env, data = _env()
    body_id = int(env.mj_model.body("tip").id)
    expected_p, expected_r = _jacobian_reference(env.mj_model, data, "body", body_id)

    jacp, jacr = MjFamilyQuantity(env).read_jacobian(JacobianTarget("body", body_id))

    assert jacp.dtype == np.float64
    assert jacr.dtype == np.float64
    assert jacp.shape == (1, 3, env.mj_model.nv)
    np.testing.assert_array_equal(jacp[0], expected_p)
    np.testing.assert_array_equal(jacr[0], expected_r)


def test_read_jacobian_site_matches_mj_jacsite():
    """A site target reads the compiled site Jacobian."""
    env, data = _env()
    site_id = int(env.mj_model.site("ee").id)
    expected_p, expected_r = _jacobian_reference(env.mj_model, data, "site", site_id)

    jacp, jacr = MjFamilyQuantity(env).read_jacobian(JacobianTarget("site", site_id))

    np.testing.assert_array_equal(jacp[0], expected_p)
    np.testing.assert_array_equal(jacr[0], expected_r)


def test_read_jacobian_com_body_matches_mj_jacbodycom():
    """A body-COM target reads ``mj_jacBodyCom`` including its rotational block."""
    env, data = _env()
    body_id = int(env.mj_model.body("base").id)
    expected_p, expected_r = _jacobian_reference(env.mj_model, data, "com_body", body_id)

    jacp, jacr = MjFamilyQuantity(env).read_jacobian(JacobianTarget("com_body", body_id))

    np.testing.assert_array_equal(jacp[0], expected_p)
    np.testing.assert_array_equal(jacr[0], expected_r)


def test_read_jacobian_com_subtree_is_translation_only():
    """A subtree-COM target reads ``mj_jacSubtreeCom`` and leaves rotation zero."""
    env, data = _env()
    body_id = int(env.mj_model.body("base").id)
    expected_p, _ = _jacobian_reference(env.mj_model, data, "com_subtree", body_id)

    jacp, jacr = MjFamilyQuantity(env).read_jacobian(JacobianTarget("com_subtree", body_id))

    np.testing.assert_array_equal(jacp[0], expected_p)
    np.testing.assert_array_equal(jacr[0], np.zeros((3, env.mj_model.nv)))


def test_read_jacobian_point_matches_mj_jac():
    """A point target carries the world point into ``mj_jac``."""
    env, data = _env()
    model = env.mj_model
    body_id = int(model.body("tip").id)
    point = np.ascontiguousarray(data.xpos[body_id], dtype=np.float64)
    expected_p, expected_r = _jacobian_reference(model, data, "point", body_id, point)

    jacp, jacr = MjFamilyQuantity(env).read_jacobian(JacobianTarget("point", body_id, point))

    np.testing.assert_array_equal(jacp[0], expected_p)
    np.testing.assert_array_equal(jacr[0], expected_r)


def test_read_jacobian_selects_env_rows_in_order_and_keeps_empty_selection():
    """Jacobian rows follow the caller env order; an empty selection is (0, 3, nv)."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    body_id = int(model.body("tip").id)
    target = JacobianTarget("body", body_id)
    primitive = MjFamilyQuantity(env)

    jacp, jacr = primitive.read_jacobian(target, [2, 0])

    expected = [
        _jacobian_reference(model, env.mj_datas[index], "body", body_id) for index in (2, 0)
    ]
    np.testing.assert_array_equal(jacp, np.stack([row[0] for row in expected], axis=0))
    np.testing.assert_array_equal(jacr, np.stack([row[1] for row in expected], axis=0))
    assert jacp.shape == (2, 3, model.nv)

    empty_p, empty_r = primitive.read_jacobian(target, [])
    assert empty_p.shape == (0, 3, model.nv)
    assert empty_r.shape == (0, 3, model.nv)


def test_read_jacobian_bound_datas_view_reads_the_selected_copy():
    """A bound ``datas`` view reads its own row, not the live state."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    body_id = int(model.body("tip").id)
    target = JacobianTarget("body", body_id)
    bound = MjFamilyQuantity(env, datas=[env.mj_datas[2]])

    jacp, jacr = bound.read_jacobian(target, [0])

    expected_p, expected_r = _jacobian_reference(model, env.mj_datas[2], "body", body_id)
    np.testing.assert_array_equal(jacp[0], expected_p)
    np.testing.assert_array_equal(jacr[0], expected_r)


_CONTACT_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 .1"/>
    <body name="ball" pos="0 0 0.051">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size=".05"/>
    </body>
    <body name="decoy" pos=".3 0 0.051">
      <freejoint name="decoy_free"/>
      <geom name="decoy_geom" type="sphere" size=".05"/>
    </body>
  </worldbody>
</mujoco>
"""

_CONTACT_SPARSE_XML = _CONTACT_XML.replace(
    "<mujoco>",
    '<mujoco>\n  <option jacobian="sparse"/>',
    1,
)


class _ContactInventoryBackend:
    """The minimal contact backend inventory face the group resolver reads."""

    backend_key = "mujoco"

    def __init__(self, inventory: ContactInventory | None) -> None:
        self.inventory = inventory


def _contact_inventory() -> ContactInventory:
    rows = (
        ContactBodyAddress(
            owner="object",
            scope="ball",
            body="ball",
            native="ball",
            prim_path=None,
            collision=True,
            contact_capable=True,
            key="object/ball/ball",
            root=True,
        ),
        ContactBodyAddress(
            owner="object",
            scope="decoy",
            body="decoy",
            native="decoy",
            prim_path=None,
            collision=True,
            contact_capable=True,
            key="object/decoy/decoy",
            root=True,
        ),
        ContactBodyAddress(
            owner="environment",
            scope=None,
            body="world",
            native="world",
            prim_path=None,
            collision=True,
            contact_capable=True,
            key="environment/world",
            root=True,
        ),
    )
    return ContactInventory("mujoco", rows=rows)


def _contact_specs() -> list[ContactGroupConfig]:
    ball = ContactBodyRef(owner="object", name="ball")
    return [
        ContactGroupConfig(name="ball_any", sensor_refs=(ball,), frame="world"),
        ContactGroupConfig(
            name="ball_floor",
            sensor_refs=(ball,),
            filter_refs=(ContactBodyRef(owner="environment", body="world"),),
            frame="world",
        ),
        ContactGroupConfig(
            name="ball_decoy",
            sensor_refs=(ball,),
            filter_refs=(ContactBodyRef(owner="object", name="decoy"),),
            frame="world",
        ),
    ]


def _contact_env(
    num_envs: int = 1,
    lifted: tuple[tuple[str, int], ...] = (),
    *,
    sparse: bool = False,
):
    """Build a live env face with two spheres resting on a floor plane."""
    model = mujoco.MjModel.from_xml_string(_CONTACT_SPARSE_XML if sparse else _CONTACT_XML)
    datas = [mujoco.MjData(model) for _ in range(num_envs)]
    for data in datas:
        for _ in range(60):
            mujoco.mj_step(model, data)
    for joint_name, env_index in lifted:
        address = int(model.jnt_qposadr[model.joint(joint_name).id])
        datas[env_index].qpos[address + 2] += 0.5
        mujoco.mj_forward(model, datas[env_index])
    manager = ContactManager(_contact_specs(), _ContactInventoryBackend(_contact_inventory()))
    env = SimpleNamespace(
        mj_model=model,
        mj_datas=datas,
        num_envs=num_envs,
        articulations={},
        prop_backend=None,
        contact_manager=manager,
        model_set=SimpleNamespace(merged=None, articulations={}),
    )
    return env


def _scan_chunk(env, env_ids=None):
    chunks = MjFamilyQuantity(env).read_contacts(CONTACT_SCAN_GROUP, env_ids)
    return chunks[0]


def test_read_contacts_general_group_keeps_only_sensor_body_contacts():
    """A general group keeps contacts with a sensor body on either side."""
    env = _contact_env()

    chunks = MjFamilyQuantity(env).read_contacts("ball_any", backend="mujoco")

    assert len(chunks) == 1
    chunk = chunks[0]
    assert isinstance(chunk, ContactPoints)
    assert chunk.env_id == 0
    assert chunk.contact_id.size == 1
    assert {chunk.body1[0], chunk.body2[0]} == {"ball", "world"}
    assert {chunk.geom1[0], chunk.geom2[0]} == {"ball_geom", "floor"}


def test_read_contacts_pairwise_group_requires_the_filter_body():
    """A pairwise group keeps the sensor/filter pair and refuses other bodies."""
    env = _contact_env()
    primitive = MjFamilyQuantity(env)

    floor = primitive.read_contacts("ball_floor", backend="mujoco")[0]
    assert floor.contact_id.size == 1
    assert {floor.body1[0], floor.body2[0]} == {"ball", "world"}

    decoy = primitive.read_contacts("ball_decoy", backend="mujoco")[0]
    assert decoy.contact_id.size == 0
    assert decoy.pos.shape == (0, 3)
    assert decoy.frame.shape == (0, 3, 3)
    assert decoy.friction.shape == (0, 3)
    assert decoy.separation.shape == (0,)
    assert decoy.contact_id.shape == (0,)


def test_read_contacts_scan_returns_every_active_contact():
    """The scan group needs no manager and keeps contacts outside any group."""
    env = _contact_env()

    chunk = _scan_chunk(env)

    assert chunk.contact_id.size == 2
    bodies = set(chunk.body1) | set(chunk.body2)
    assert {"ball", "decoy", "world"} <= bodies


def test_read_contacts_multi_env_keeps_selection_order_and_variable_k():
    """Each selected env keeps its own ragged contact count in caller order."""
    env = _contact_env(num_envs=2, lifted=(("ball_free", 1),))

    chunks = MjFamilyQuantity(env).read_contacts(CONTACT_SCAN_GROUP, [1, 0])

    assert [chunk.env_id for chunk in chunks] == [1, 0]
    assert chunks[0].contact_id.size == 1
    assert chunks[1].contact_id.size == 2


def test_read_contacts_force_convention_matches_mj_contact_force():
    """Normal and friction force follow ``mj_contactForce`` in the contact frame."""
    env = _contact_env()
    chunk = MjFamilyQuantity(env).read_contacts("ball_floor", backend="mujoco")[0]
    data = env.mj_datas[0]
    contact_id = int(chunk.contact_id[0])
    expected = np.zeros(6, dtype=np.float64)
    mujoco.mj_contactForce(env.mj_model, data, contact_id, expected)
    frame = np.asarray(data.contact.frame[contact_id], dtype=np.float64).reshape(3, 3)

    np.testing.assert_array_equal(chunk.pos[0], data.contact.pos[contact_id])
    np.testing.assert_array_equal(chunk.normal[0], frame[0])
    np.testing.assert_array_equal(chunk.frame[0], frame)
    assert chunk.separation[0] == pytest.approx(float(data.contact.dist[contact_id]))
    assert chunk.normal_force[0] == pytest.approx(float(expected[0]))
    assert chunk.normal_force[0] > 0.0
    friction = frame.T @ np.array([0.0, expected[1], expected[2]], dtype=np.float64)
    np.testing.assert_array_equal(chunk.friction[0], friction)


def test_read_contacts_arrays_are_detached_float64_copies():
    """The primitive returns f64 CPU copies that never alias the live state."""
    env = _contact_env()
    chunk = MjFamilyQuantity(env).read_contacts("ball_floor", backend="mujoco")[0]
    data = env.mj_datas[0]
    contact_id = int(chunk.contact_id[0])
    original = float(data.contact.pos[contact_id][0])

    chunk.pos[0, 0] = 123.0

    assert chunk.pos.dtype == np.float64
    assert chunk.frame.dtype == np.float64
    assert chunk.contact_id.dtype == np.int64
    assert float(data.contact.pos[contact_id][0]) == original


def test_read_contacts_empty_selection_and_empty_group_are_empty():
    """An empty env selection or a group with no active pair is an empty read."""
    env = _contact_env()
    primitive = MjFamilyQuantity(env)

    assert primitive.read_contacts("ball_floor", [], backend="mujoco") == []
    empty = primitive.read_contacts("ball_decoy", backend="mujoco")
    assert len(empty) == 1
    assert empty[0].contact_id.size == 0


def test_read_contacts_bound_view_uses_explicit_env_labels():
    """A bound data view pairs its single row with the caller's global env id."""
    env = _contact_env(num_envs=2)
    primitive = MjFamilyQuantity(env, datas=[env.mj_datas[1]])

    chunks = primitive.read_contacts(CONTACT_SCAN_GROUP, [1])

    assert [chunk.env_id for chunk in chunks] == [1]
    assert chunks[0].contact_id.size == 2


def test_read_contacts_unknown_group_names_the_declared_groups():
    """An unknown group is a reference error, never an empty read."""
    env = _contact_env()

    with pytest.raises(QueryReferenceError, match=r"ghost.*ball_floor"):
        MjFamilyQuantity(env).read_contacts("ghost", backend="mujoco")


def test_read_contacts_unbound_group_and_missing_manager_fail_loud():
    """An unbound inventory or a missing manager is a capability error."""
    env = _contact_env()
    env.contact_manager = ContactManager(_contact_specs(), _ContactInventoryBackend(None))
    with pytest.raises(QueryCapabilityError, match="not bound"):
        MjFamilyQuantity(env).read_contacts("ball_floor", backend="mujoco")

    env.contact_manager = None
    with pytest.raises(QueryCapabilityError, match="declares no contacts"):
        MjFamilyQuantity(env).read_contacts("ball_floor", backend="mujoco")


def test_read_contacts_scan_with_no_active_contacts_is_empty():
    """A scene with no active contacts scans to an empty ragged chunk."""
    env = _contact_env(lifted=(("ball_free", 0), ("decoy_free", 0)))

    chunk = _scan_chunk(env)

    assert chunk.contact_id.size == 0
    assert chunk.pos.shape == (0, 3)


_GEOM_XML = """
<mujoco>
  <asset>
    <mesh name="tetra" vertex="0 0 0  .1 0 0  0 .2 0  0 0 .3"/>
  </asset>
  <worldbody>
    <body name="plinth" pos="-0.3 0.15 0.4" euler="0 0.3 0">
      <geom name="box_geom" type="box" size=".1 .2 .3"/>
    </body>
    <body name="rock" pos="0.1 0.2 0.5" euler="0.2 0 0.1">
      <geom name="mesh_geom" type="mesh" mesh="tetra"/>
    </body>
  </worldbody>
</mujoco>
"""


def _geom_env():
    """Build a minimal env face whose boxes and meshes have world poses."""
    model = mujoco.MjModel.from_xml_string(_GEOM_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    env = SimpleNamespace(mj_model=model, mj_datas=[data], num_envs=1)
    return env, data


def _body_geom_ids(model, body_name: str) -> list[int]:
    """Return the compiled geom ids owned by one body."""
    body_id = int(model.body(body_name).id)
    return [index for index in range(model.ngeom) if int(model.geom_bodyid[index]) == body_id]


def _distance_reference(model, data, a_id: int, b_id: int, limit: float):
    """The direct ``mj_geomDistance`` distance, closest points, normal and cap."""
    fromto = np.zeros(6, dtype=np.float64)
    raw = float(mujoco.mj_geomDistance(model, data, a_id, b_id, limit, fromto))
    delta = fromto[3:6] - fromto[0:3]
    length = float(np.linalg.norm(delta))
    normal = delta / length if length > 1e-12 else np.zeros(3, dtype=np.float64)
    return raw, fromto[0:3].copy(), fromto[3:6].copy(), normal, raw >= limit


def _aabb_reference(model, data, geom_id: int, half: np.ndarray):
    """The direct ``geom_xpos``/``geom_xmat`` world box for one geom."""
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    world_half = np.abs(rotation) @ half
    return center - world_half, center + world_half


@pytest.mark.parametrize("limit", [10.0, 0.2])
def test_read_distance_matches_direct_mj_geom_distance(limit):
    """Distance, closest points, normal and cap match ``mj_geomDistance``."""
    env, data = _env()
    model = env.mj_model
    a_id = _body_geom_ids(model, "base")[0]
    b_id = _body_geom_ids(model, "Prop_crate")[0]

    raw, closest_a, closest_b, normal, capped = MjFamilyQuantity(env).read_distance(
        a_id, b_id, None, limit
    )

    expected = _distance_reference(model, data, a_id, b_id, limit)
    np.testing.assert_array_equal(raw, [expected[0]])
    np.testing.assert_array_equal(closest_a[0], expected[1])
    np.testing.assert_array_equal(closest_b[0], expected[2])
    np.testing.assert_array_equal(normal[0], expected[3])
    assert capped.tolist() == [expected[4]]
    assert capped.dtype == np.bool_


def test_read_distance_selects_env_rows_in_order_and_keeps_empty():
    """Distance rows follow the selected env order and an empty selection."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    a_id = _body_geom_ids(model, "base")[0]
    b_id = _body_geom_ids(model, "Prop_crate")[0]
    primitive = MjFamilyQuantity(env)

    raw, closest_a, closest_b, normal, capped = primitive.read_distance(a_id, b_id, [2, 0], 10.0)
    expected = [
        _distance_reference(model, env.mj_datas[index], a_id, b_id, 10.0) for index in (2, 0)
    ]
    np.testing.assert_array_equal(raw, [row[0] for row in expected])
    np.testing.assert_array_equal(closest_a, np.stack([row[1] for row in expected]))
    np.testing.assert_array_equal(closest_b, np.stack([row[2] for row in expected]))
    np.testing.assert_array_equal(normal, np.stack([row[3] for row in expected]))
    assert capped.tolist() == [row[4] for row in expected]

    empty = primitive.read_distance(a_id, b_id, [], 10.0)
    assert empty[0].shape == (0,)
    assert empty[1].shape == (0, 3)
    assert empty[2].shape == (0, 3)
    assert empty[3].shape == (0, 3)
    assert empty[4].shape == (0,)


def test_read_distance_bound_view_reads_the_selected_copy():
    """A bound ``datas`` view reads its own row, not the live state."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    a_id = _body_geom_ids(model, "base")[0]
    b_id = _body_geom_ids(model, "Prop_crate")[0]
    bound = MjFamilyQuantity(env, datas=[env.mj_datas[2]])

    raw, closest_a, _, _, _ = bound.read_distance(a_id, b_id, [0], 10.0)

    expected = _distance_reference(model, env.mj_datas[2], a_id, b_id, 10.0)
    np.testing.assert_array_equal(raw, [expected[0]])
    np.testing.assert_array_equal(closest_a[0], expected[1])


def test_read_aabb_box_and_mesh_use_the_resolved_half_extent():
    """Box half extent and mesh rbound drive the world AABB."""
    env, data = _geom_env()
    model = env.mj_model
    primitive = MjFamilyQuantity(env)

    box_id = _body_geom_ids(model, "plinth")[0]
    box_half = np.asarray(model.geom_size[box_id], dtype=np.float64).copy()
    lower, upper = primitive.read_aabb([AabbGeom(box_id, box_half)])
    expected = _aabb_reference(model, data, box_id, box_half)
    np.testing.assert_array_equal(lower[0], expected[0])
    np.testing.assert_array_equal(upper[0], expected[1])

    mesh_id = _body_geom_ids(model, "rock")[0]
    mesh_half = np.full(3, float(model.geom_rbound[mesh_id]), dtype=np.float64)
    lower, upper = primitive.read_aabb([AabbGeom(mesh_id, mesh_half)])
    expected = _aabb_reference(model, data, mesh_id, mesh_half)
    np.testing.assert_array_equal(lower[0], expected[0])
    np.testing.assert_array_equal(upper[0], expected[1])


def test_read_aabb_sphere_unions_rows_in_env_order_and_is_empty():
    """Sphere AABB rows follow the env order and an empty selection stays shaped."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    geom_id = _body_geom_ids(model, "base")[0]
    half = np.full(3, float(model.geom_size[geom_id][0]), dtype=np.float64)
    primitive = MjFamilyQuantity(env)

    lower, upper = primitive.read_aabb([AabbGeom(geom_id, half)], [2, 0])

    expected = [_aabb_reference(model, env.mj_datas[index], geom_id, half) for index in (2, 0)]
    np.testing.assert_array_equal(lower, np.stack([row[0] for row in expected]))
    np.testing.assert_array_equal(upper, np.stack([row[1] for row in expected]))

    empty_lower, empty_upper = primitive.read_aabb([AabbGeom(geom_id, half)], [])
    assert empty_lower.shape == (0, 3)
    assert empty_upper.shape == (0, 3)


def test_read_aabb_bound_view_reads_the_selected_copy():
    """A bound ``datas`` view reads the selected copy's geom pose."""
    env, _ = _env(num_envs=3)
    model = env.mj_model
    geom_id = _body_geom_ids(model, "base")[0]
    half = np.full(3, float(model.geom_size[geom_id][0]), dtype=np.float64)
    bound = MjFamilyQuantity(env, datas=[env.mj_datas[2]])

    lower, upper = bound.read_aabb([AabbGeom(geom_id, half)], [0])

    expected = _aabb_reference(model, env.mj_datas[2], geom_id, half)
    np.testing.assert_array_equal(lower[0], expected[0])
    np.testing.assert_array_equal(upper[0], expected[1])


def test_aabb_geom_rejects_bad_id_and_half_and_empty_aabb_fails():
    """A malformed descriptor and an empty geom set are fail-fast."""
    with pytest.raises(ValueError, match="geom_id"):
        AabbGeom(-1, np.zeros(3))
    with pytest.raises(ValueError, match="shape"):
        AabbGeom(0, np.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        AabbGeom(0, np.array([0.0, np.inf, 0.0]))
    env, _ = _env()
    with pytest.raises(UnknownQuantityError, match="at least one geom"):
        MjFamilyQuantity(env).read_aabb([])


def _effective_contact_rows(model, dim: int) -> int:
    """The direct friction-cone row count for one contact dimension."""
    cone = int(model.opt.cone)
    if cone == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        return dim
    if cone == int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
        return max(1, 2 * (dim - 1))
    raise AssertionError(f"unexpected friction cone {cone}")


def _contact_row(env, geom: str = "ball_geom"):
    """Return ``(contact_id, expected)`` for a scan contact owning *geom*."""
    chunk = _scan_chunk(env)
    for index in range(chunk.contact_id.size):
        if geom in (chunk.geom1[index], chunk.geom2[index]):
            expected = (
                chunk.body1[index],
                chunk.geom1[index],
                chunk.body2[index],
                chunk.geom2[index],
            )
            return int(chunk.contact_id[index]), expected
    raise AssertionError(f"no active contact owns geom {geom!r}")


def _direct_contact_block(env, contact_id: int, columns: np.ndarray):
    """The direct dense ``efc_J`` block and ``efc_force`` slice for one contact."""
    data = env.mj_datas[0]
    model = env.mj_model
    address = int(data.contact.efc_address[contact_id])
    rows = _effective_contact_rows(model, int(data.contact.dim[contact_id]))
    dense = np.asarray(data.efc_J, dtype=np.float64).reshape(int(data.nefc), int(model.nv))
    force = np.asarray(data.efc_force, dtype=np.float64).reshape(-1)[address : address + rows]
    return dense[address : address + rows, :][:, columns], force


def test_read_contact_block_matches_direct_efc_rows_and_force():
    """A live contact block is the dense ``efc_J`` rows and ``efc_force`` slice."""
    env = _contact_env()
    contact_id, expected = _contact_row(env)
    columns = np.arange(env.mj_model.nv, dtype=np.int64)
    primitive = MjFamilyQuantity(env, backend="mujoco")

    block, force = primitive.read_contact_block(
        [0], contact_id, expected, columns, op="contacts.jacobian"
    )

    expected_block, expected_force = _direct_contact_block(env, contact_id, columns)
    assert block.dtype == np.float64
    assert force.dtype == np.float64
    np.testing.assert_array_equal(block, expected_block)
    np.testing.assert_array_equal(force, expected_force)
    live = np.asarray(env.mj_datas[0].efc_J, dtype=np.float64).copy()
    block[0, 0] = 99.0
    np.testing.assert_array_equal(np.asarray(env.mj_datas[0].efc_J), live)


def test_read_contact_block_column_scopes_the_rows():
    """``columns`` scopes the returned block without changing the force rows."""
    env = _contact_env()
    contact_id, expected = _contact_row(env)
    columns = np.asarray([0, 2, 4], dtype=np.int64)
    primitive = MjFamilyQuantity(env, backend="mujoco")

    block, _ = primitive.read_contact_block(
        [0], contact_id, expected, columns, op="contacts.jacobian"
    )

    full, _ = _direct_contact_block(env, contact_id, np.arange(env.mj_model.nv))
    np.testing.assert_array_equal(block, full[:, columns])


def test_read_contact_block_bound_view_reads_the_selected_copy():
    """A bound ``datas`` view reads its own env row, not the live row zero."""
    env = _contact_env(num_envs=2)
    chunk = MjFamilyQuantity(env).read_contacts(CONTACT_SCAN_GROUP, [1])[0]
    index = next(
        index
        for index in range(chunk.contact_id.size)
        if "ball_geom" in (chunk.geom1[index], chunk.geom2[index])
    )
    contact_id = int(chunk.contact_id[index])
    expected = (
        chunk.body1[index],
        chunk.geom1[index],
        chunk.body2[index],
        chunk.geom2[index],
    )
    columns = np.arange(env.mj_model.nv, dtype=np.int64)
    bound = MjFamilyQuantity(env, datas=[env.mj_datas[1]], backend="mujoco")

    block, force = bound.read_contact_block(
        [0], contact_id, expected, columns, op="contacts.jacobian"
    )

    data = env.mj_datas[1]
    address = int(data.contact.efc_address[contact_id])
    rows = _effective_contact_rows(env.mj_model, int(data.contact.dim[contact_id]))
    dense = np.asarray(data.efc_J, dtype=np.float64).reshape(int(data.nefc), int(env.mj_model.nv))
    np.testing.assert_array_equal(block, dense[address : address + rows, :])
    np.testing.assert_array_equal(
        force,
        np.asarray(data.efc_force, dtype=np.float64).reshape(-1)[address : address + rows],
    )


def test_read_contact_block_rejects_a_reordered_contact_pair():
    """An in-range id that names a different pair is a refetch reference error."""
    env = _contact_env()
    contact_id, expected = _contact_row(env)
    columns = np.arange(env.mj_model.nv, dtype=np.int64)
    stale = ("decoy", expected[1], expected[2], expected[3])

    with pytest.raises(QueryReferenceError, match="refetch"):
        MjFamilyQuantity(env, backend="mujoco").read_contact_block(
            [0], contact_id, stale, columns, op="contacts.jacobian"
        )


def test_read_contact_block_rejects_an_out_of_range_contact_id():
    """A contact id outside the current list is a reference error."""
    env = _contact_env()
    _, expected = _contact_row(env)
    columns = np.arange(env.mj_model.nv, dtype=np.int64)

    with pytest.raises(QueryReferenceError, match="contact_id"):
        MjFamilyQuantity(env, backend="mujoco").read_contact_block(
            [0], int(env.mj_datas[0].ncon), expected, columns, op="contacts.jacobian"
        )


def test_read_contact_block_refuses_a_sparse_constraint_jacobian():
    """A sparse ``efc_J`` is a typed capability error, never a dense reshape."""
    env = _contact_env(sparse=True)
    contact_id, expected = _contact_row(env)
    columns = np.arange(env.mj_model.nv, dtype=np.int64)

    with pytest.raises(QueryCapabilityError, match="sparse"):
        MjFamilyQuantity(env, backend="mujoco").read_contact_block(
            [0], contact_id, expected, columns, op="contacts.jacobian"
        )
