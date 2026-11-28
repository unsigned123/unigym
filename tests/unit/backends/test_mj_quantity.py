"""The MuJoCo-family quantity primitive."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from unigym.backends.shared.mjfamily.quantity import MjFamilyQuantity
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
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _env():
    """Build a minimal live env face over a real MjModel/MjData."""
    model = mujoco.MjModel.from_xml_string(_XML)
    data = mujoco.MjData(model)
    jadr = np.asarray(
        [model.jnt_qposadr[model.joint(name).id] for name in ("shoulder", "elbow")],
        dtype=np.int64,
    )
    jdr = np.asarray(
        [model.jnt_dofadr[model.joint(name).id] for name in ("shoulder", "elbow")],
        dtype=np.int64,
    )
    art = SimpleNamespace(joint_names=("shoulder", "elbow"), jadr_art=jadr, jdr_art=jdr)
    data.qpos[jadr] = (0.1, 0.2)
    data.qvel[jdr] = (1.0, 2.0)
    env = SimpleNamespace(mj_datas=[data], num_envs=1, articulations={"arm": art})
    return env, data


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


def test_quantities_lists_every_joint_leaf():
    env, _ = _env()
    names = set(MjFamilyQuantity(env).quantities())
    assert names == {
        "articulation/arm/joint_position",
        "articulation/arm/joint_velocity",
    }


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
