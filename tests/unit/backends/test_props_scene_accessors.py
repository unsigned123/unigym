"""The prop manager's f64 scene accessors equal direct ``MjData`` reads.

These build a real ``MjModel``/``MjData`` (no running env) with one rigid free
prop and two articulated props, bind the real prop manager, and compare the
detached f64 accessors against the compiled data in env order.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from unigym.backends.compose import backend_runtime
from unigym.backends.shared.mjfamily.props.props import MujocoPropBackend
from unigym.props import build_prop_manager

_WORLD = """
<mujoco model="accessor_world">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="ground" type="plane" size="2 2 0.1"/>
  </worldbody>
</mujoco>
"""

_ANCHORED_ASSET = """
<mujoco model="panel">
  <worldbody>
    <body name="panel_root">
      <geom type="box" size="0.1 0.1 0.02"/>
      <body name="door" pos="0 0 0.02">
        <joint name="hinge" type="hinge" axis="0 0 1"/>
        <geom type="box" size="0.1 0.1 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

_FREE_ASSET = """
<mujoco model="laptop">
  <worldbody>
    <body name="laptop_root">
      <freejoint name="laptop_free"/>
      <geom type="box" size="0.1 0.1 0.02"/>
      <body name="lid" pos="0 0 0.02">
        <joint name="lid_hinge" type="hinge" axis="0 1 0"/>
        <geom type="box" size="0.1 0.1 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@dataclass(frozen=True)
class _AccessorEnv:
    """The env attributes the prop manager bind/read faces consume."""

    mj_model: mujoco.MjModel
    mj_datas: list[mujoco.MjData]

    @property
    def mj_data(self) -> mujoco.MjData:
        return self.mj_datas[0]


def _prop_manager(tmp_path, num_envs: int):
    anchored = tmp_path / "panel.xml"
    anchored.write_text(_ANCHORED_ASSET, encoding="utf-8")
    free = tmp_path / "laptop.xml"
    free.write_text(_FREE_ASSET, encoding="utf-8")
    types = [
        {
            "name": "crate",
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "aabb": {
                "center": [0.0, 0.0, 0.05],
                "half_extents": [0.05, 0.05, 0.05],
            },
            "placement": {
                "mode": "fixed",
                "x_range": [0.5, 0.5],
                "y_range": [0.0, 0.0],
                "z_range": [0.3, 0.3],
            },
        },
        {
            "name": "arm",
            "type": "articulation",
            "asset": str(anchored),
            "joints": {"hinge": {"mode": "passive"}},
            "placement": {
                "mode": "fixed",
                "x_range": [1.0, 1.0],
                "y_range": [0.0, 0.0],
                "z_range": [0.5, 0.5],
            },
        },
        {
            "name": "laptop",
            "type": "free_articulation",
            "asset": str(free),
            "joints": {"lid_hinge": {"mode": "passive"}},
            "placement": {
                "mode": "fixed",
                "x_range": [1.5, 1.5],
                "y_range": [0.0, 0.0],
                "z_range": [0.5, 0.5],
            },
        },
    ]
    return build_prop_manager(
        {"types": types},
        num_envs=num_envs,
        env_spacing=2.0,
        device="cpu",
        backend="mujoco",
        prop_backend=backend_runtime("mujoco").bindings.prop_backend,
        mujoco_prop_backend=backend_runtime("mujoco").bindings.prop_backend,
    )


def _bound_backend(tmp_path, num_envs: int) -> tuple[MujocoPropBackend, _AccessorEnv]:
    manager = _prop_manager(tmp_path, num_envs)
    spec = mujoco.MjSpec.from_string(_WORLD)
    manager.inject_spec(spec)
    model = spec.compile()
    datas = [mujoco.MjData(model) for _ in range(num_envs)]
    env = _AccessorEnv(mj_model=model, mj_datas=datas)
    backend = MujocoPropBackend(manager)
    backend.bind_env(env)
    return backend, env


def _write_states(backend: MujocoPropBackend, env: _AccessorEnv) -> None:
    _, qadr, _ = backend.free_addresses("crate")
    for index, data in enumerate(env.mj_datas):
        data.qpos[qadr : qadr + 3] = [0.4 + index, 0.1, 0.5]
        yaw = 0.2 + 0.15 * index
        data.qpos[qadr + 3 : qadr + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    for name, art in backend.articulations().items():
        free_qadr = getattr(art, "free_qadr", -1)
        free_vadr = getattr(art, "free_vadr", -1)
        for index, data in enumerate(env.mj_datas):
            if free_qadr >= 0:
                data.qpos[free_qadr : free_qadr + 3] = [1.0 + index, 0.2, 0.6]
                yaw = -0.3 + 0.2 * index
                data.qpos[free_qadr + 3 : free_qadr + 7] = [
                    np.cos(yaw / 2),
                    0.0,
                    0.0,
                    np.sin(yaw / 2),
                ]
                data.qvel[free_vadr : free_vadr + 3] = [0.1, 0.2 + index, 0.3]
            for joint_name, joint in art.joints.items():
                data.qpos[joint["qadr"]] = 0.1 + 0.05 * index * (1 + len(joint_name))
                data.qvel[joint["dadr"]] = -0.2 - 0.1 * index
    for data in env.mj_datas:
        mujoco.mj_forward(env.mj_model, data)


def test_world_poses_f64_matches_mjdata_for_free_and_articulated_props(tmp_path) -> None:
    """Detached f64 poses equal ``xpos``/``xquat`` exactly in env order."""
    backend, env = _bound_backend(tmp_path, num_envs=3)
    _write_states(backend, env)

    poses = backend.get_world_poses_f64(env)

    assert set(poses) == {"crate", "arm", "laptop"}
    crate_bid, _, _ = backend.free_addresses("crate")
    cases = {
        "crate": crate_bid,
        "arm": backend.articulations()["arm"].root_bid,
        "laptop": backend.articulations()["laptop"].root_bid,
    }
    for name, bid in cases.items():
        expected_pos = np.stack([data.xpos[bid] for data in env.mj_datas], axis=0)
        expected_quat = np.stack([data.xquat[bid] for data in env.mj_datas], axis=0)
        pos, quat = poses[name]
        assert isinstance(pos, np.ndarray) and isinstance(quat, np.ndarray)
        assert pos.dtype == np.float64 and quat.dtype == np.float64
        np.testing.assert_array_equal(pos, expected_pos)
        np.testing.assert_array_equal(quat, expected_quat)


def test_world_poses_f64_returns_detached_copies(tmp_path) -> None:
    """Mutating the accessor result never writes back into ``MjData``."""
    backend, env = _bound_backend(tmp_path, num_envs=2)
    _write_states(backend, env)
    poses = backend.get_world_poses_f64(env)
    live = env.mj_datas[0].xpos.copy()

    poses["crate"][0][0, 0] = 123.0
    poses["crate"][1][0, 0] = 456.0

    np.testing.assert_array_equal(env.mj_datas[0].xpos, live)


def test_joint_states_f64_matches_mjdata_for_articulated_props(tmp_path) -> None:
    """Detached f64 joint pos/vel equal ``qpos``/``qvel`` exactly in env order."""
    backend, env = _bound_backend(tmp_path, num_envs=3)
    _write_states(backend, env)

    states = backend.get_joint_states_f64(env)

    assert set(states) == {"arm", "laptop"}
    for name, art in backend.articulations().items():
        for joint_name, joint in art.joints.items():
            pos = states[name][joint_name]["pos"]
            vel = states[name][joint_name]["vel"]
            assert pos.dtype == np.float64 and vel.dtype == np.float64
            np.testing.assert_array_equal(
                pos, np.array([data.qpos[joint["qadr"]] for data in env.mj_datas])
            )
            np.testing.assert_array_equal(
                vel, np.array([data.qvel[joint["dadr"]] for data in env.mj_datas])
            )


def test_joint_states_f64_returns_detached_copies(tmp_path) -> None:
    """Mutating the accessor result never writes back into ``MjData``."""
    backend, env = _bound_backend(tmp_path, num_envs=2)
    _write_states(backend, env)
    states = backend.get_joint_states_f64(env)
    live = env.mj_datas[0].qpos.copy()

    joint = backend.articulations()["arm"].joints["hinge"]
    states["arm"]["hinge"]["pos"][0] = 999.0

    np.testing.assert_array_equal(env.mj_datas[0].qpos, live)
    assert env.mj_datas[0].qpos[joint["qadr"]] != 999.0


def test_f64_accessors_fail_loudly_when_unbound_or_closed(tmp_path) -> None:
    """An unbound or closed prop manager never returns a silent empty result."""
    manager = _prop_manager(tmp_path, num_envs=1)
    env = _AccessorEnv(
        mj_model=mujoco.MjModel.from_xml_string(_WORLD),
        mj_datas=[],
    )
    unbound = MujocoPropBackend(manager)
    with pytest.raises(RuntimeError, match="not bound"):
        unbound.get_world_poses_f64(env)
    with pytest.raises(RuntimeError, match="not bound"):
        unbound.get_joint_states_f64(env)

    backend, bound_env = _bound_backend(tmp_path, num_envs=1)
    backend.close()
    with pytest.raises(RuntimeError, match="not bound"):
        backend.get_world_poses_f64(bound_env)
    with pytest.raises(RuntimeError, match="not bound"):
        backend.get_joint_states_f64(bound_env)
