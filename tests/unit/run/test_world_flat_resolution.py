"""``World.flat()`` is one neutral scene primitive, not a world_base asset."""

from __future__ import annotations

from unigym.actuators.ir import ActuationGroup
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runtime.actions import OrderedActionConfig, PolicyBinding
from unigym.world import World

JOINTS = ("shoulder", "elbow")
ACTION_SPEC = OrderedActionConfig.from_mapping(
    [
        {
            "name": "tiny",
            "articulation": "tiny",
            "joints": list(JOINTS),
            "target": "position",
            "role": "body",
        }
    ]
)
POLICIES = (PolicyBinding.from_mapping({"adapter": "manual", "groups": [["tiny", "tiny"]]}),)


def _profile() -> RobotProfile:
    return RobotProfile(
        name="tiny",
        joint_sets={"body": JOINTS},
        default_joint_pos={"shoulder": 0.0, "elbow": 0.0},
        assets=None,
        extra_action_sets={},
        base_body="base",
        foot_bodies=(),
        body_sets={},
        body_bindings={"base": BodyBinding("base", {"mjcf": "base"})},
        actuation=(
            ActuationGroup(
                name="body",
                law="standard_pd",
                joint_set="body",
                gains={"kp": 20.0, "kd": 1.0},
            ),
        ),
    )


def test_world_flat_is_an_inline_scene_with_one_ground_primitive() -> None:
    world = World.flat()
    scene = world.to_scene()
    assert [instance.id for instance in scene.instances] == ["ground"]
    ground = scene.instances[0]
    assert ground.generator == "box"
    assert ground.params["name"] == "ground"
    assert any(material.name == "ground_material" for material in scene.materials)


def test_world_flat_run_emits_a_scene_preset_and_no_world_base() -> None:
    run = Run(
        world=World.flat(),
        robot=_profile(),
        spawn={"pos": (0.0, 0.0, 0.4)},
        action_spec=ACTION_SPEC,
        policies=POLICIES,
        observations={"robot": ["tiny"]},
        backend="mujoco",
        inspect=True,
        runner="sync",
    )
    try:
        cfg = run.spec.cfg
        assert "world_base" not in cfg
        assert "scene_preset" not in cfg
        params = cfg["env"]["params"]
        assert params["scene_provider"].startswith("_inline_")
        assert cfg["articulations"][0]["spawn"] == {"pos": [0.0, 0.0, 0.4]}
    finally:
        run.close()
