"""MuJoCo ``MujocoSceneOps.state`` equals the direct ``MjData`` document.

The reference below reproduces the historical engine-local state serializer
(read straight from ``mj_data``); the delegated ``scene_state`` must match it
exactly for the robot base/joints, a rigid free prop, an articulated prop and
a declared contact group.
"""

from __future__ import annotations

from unigym.backends.compose import backend_runtime
from unigym.backends.mujoco.scene import MujocoSceneOps
from unigym.contacts.manager import build_contact_manager
from unigym.props import build_prop_manager
from unigym.runtime.actions import NamedAction
from unigym.runtime.scene import contact_groups_state
from unigym.contacts.config import parse_contact_config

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


def _prop_manager(tmp_path):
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
                "x_range": [0.4, 0.4],
                "y_range": [0.0, 0.0],
                "z_range": [0.05, 0.05],
            },
        },
        {
            "name": "arm",
            "type": "articulation",
            "asset": str(anchored),
            "joints": {"hinge": {"mode": "passive"}},
            "placement": {
                "mode": "fixed",
                "x_range": [0.9, 0.9],
                "y_range": [0.0, 0.0],
                "z_range": [0.2, 0.2],
            },
        },
        {
            "name": "laptop",
            "type": "free_articulation",
            "asset": str(free),
            "joints": {"lid_hinge": {"mode": "passive"}},
            "placement": {
                "mode": "fixed",
                "x_range": [-0.6, -0.6],
                "y_range": [0.0, 0.0],
                "z_range": [0.3, 0.3],
            },
        },
    ]
    return build_prop_manager(
        {"types": types},
        num_envs=1,
        env_spacing=2.0,
        device="cpu",
        backend="mujoco",
        prop_backend=backend_runtime("mujoco").bindings.prop_backend,
        mujoco_prop_backend=backend_runtime("mujoco").bindings.prop_backend,
    )


def _contact_manager():
    return build_contact_manager(
        parse_contact_config(
            [
                {
                    "name": "crate_floor",
                    "sensor_refs": [{"owner": "object", "name": "crate"}],
                    "filter_refs": [{"owner": "environment", "body": "world"}],
                    "frame": "world",
                }
            ],
            config_path="<test>",
        ),
        backend="mujoco",
        contact_factory=backend_runtime("mujoco").bindings.contact_backend,
        articulation_names=("tiny",),
        prop_names=["crate"],
    )


def _reference_state(env, tree) -> dict:
    """The historical document, computed straight from the live ``MjData``."""
    data, model = env.mj_data, env.mj_model
    base_bid = int(model.body(tree["robot"]["base"]).id)
    joints = {}
    for row in tree["robot"]["joints"]:
        joint = model.joint(row["name"]).id
        joints[row["name"]] = {
            "pos": float(data.qpos[model.jnt_qposadr[joint]]),
            "vel": float(data.qvel[model.jnt_dofadr[joint]]),
        }
    prop_backend = env.prop_backend
    props = {}
    for name in prop_backend.free_prop_names():
        _, qadr, _ = prop_backend.free_addresses(name)
        props[name] = {
            "pos": [float(v) for v in data.qpos[qadr : qadr + 3]],
            "quat": [float(v) for v in data.qpos[qadr + 3 : qadr + 7]],
        }
    for name, art in prop_backend.articulations().items():
        props[name] = {
            "pos": [float(v) for v in data.xpos[art.root_bid]],
            "quat": [float(v) for v in data.xquat[art.root_bid]],
            "joints": {
                jname: {
                    "pos": float(data.qpos[joint["qadr"]]),
                    "vel": float(data.qvel[joint["dadr"]]),
                }
                for jname, joint in art.joints.items()
            },
        }
    return {
        "robot": {
            "base_pos_w": [float(v) for v in data.xpos[base_bid]],
            "base_quat_w": [float(v) for v in data.xquat[base_bid]],
            "joints": joints,
        },
        "props": props,
        "contacts": contact_groups_state(env.contact_manager),
    }


def test_scene_state_matches_direct_mjdata_document(tiny_env_factory, tmp_path) -> None:
    """The delegated serializer reproduces the engine-local document exactly."""
    env = tiny_env_factory(prop_manager=_prop_manager(tmp_path), contact_manager=_contact_manager())
    action = NamedAction.zeros(env.num_envs, "tiny", ("elbow", "shoulder"), "position")
    for _ in range(5):
        env.step((action,))

    ops = MujocoSceneOps(env, robot_name="tiny")
    tree = ops.tree()

    expected = _reference_state(env, tree)
    actual = ops.state()

    assert set(actual["props"]) == {"crate", "arm", "laptop"}
    assert set(actual["contacts"]) == {"crate_floor"}
    assert isinstance(actual["props"]["crate"]["pos"][0], float)
    assert actual == expected
