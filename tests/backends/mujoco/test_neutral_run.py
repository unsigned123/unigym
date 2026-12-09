"""The MuJoCo run composition builds the neutral backend over the declared scene."""

from __future__ import annotations

from pathlib import Path

from unigym.actuators.ir import ActuationGroup
from unigym.backend_contract import Backend
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runner.sync import ComponentRunner
from unigym.scenes.scene_ir import Scene
from unigym.world import World

FIXTURE = Path(__file__).parents[2] / "_support" / "data" / "tiny_arm.xml"
JOINTS = ("shoulder", "elbow")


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


def _config() -> dict[str, object]:
    return {
        "run_name": "neutral_run",
        "seed": 0,
        "env": {"backend": "mujoco", "num_envs": 1, "decimation": 4, "sim_dt": 0.005},
        "collect": {"steps": 2},
        "adapter": {"name": "manual"},
        "command": {"name": "fixed", "dim": 0, "values": []},
        "articulations": [
            {
                "name": "tiny",
                "model": {"mjcf": str(FIXTURE)},
                "joints": [{"name": "shoulder"}, {"name": "elbow"}],
            }
        ],
        "action_spec": [
            {
                "name": "tiny",
                "articulation": "tiny",
                "joints": ["shoulder", "elbow"],
                "target": "position",
                "role": "body",
            }
        ],
        "policies": [{"adapter": "manual", "groups": [["tiny", "tiny"]]}],
        "observations": {"robot": ["tiny"]},
    }


def test_mujoco_run_builds_a_component_backend() -> None:
    run = Run(
        _config(),
        world=World.inline(Scene(name="empty")),
        robot_profiles={"tiny": _profile()},
        runner="sync",
        inspect=True,
    )
    try:
        built = run.build()
        backend = built.env
        assert isinstance(backend, Backend)
        assert built.backend is backend
        assert backend.settings.num_envs == 1
        assert backend.settings.physics_dt == 0.005
        assert tuple(backend.articulations) == ("tiny",)
        assert isinstance(built.runner, ComponentRunner)
    finally:
        run.close()


import copy  # noqa: E402

import pytest  # noqa: E402


@pytest.mark.parametrize(
    ("key", "value", "feature"),
    [
        ("cameras", [{"name": "top"}], "cameras"),
        ("contacts", [{"name": "feet"}], "contacts"),
        ("props", {"types": [{"name": "crate"}]}, "props/objects"),
        ("terrain", {"name": "flat"}, "terrain"),
        ("randomization", {"events": []}, "randomization"),
        ("init_pose", {"pos": [0, 0, 1]}, "init_pose"),
    ],
)
def test_removed_run_features_fail_fast_before_engine_state(
    key: str, value: object, feature: str
) -> None:
    cfg = copy.deepcopy(_config())
    cfg[key] = value
    run = Run(
        cfg,
        world=World.inline(Scene(name="empty")),
        robot_profiles={"tiny": _profile()},
        runner="sync",
        inspect=True,
    )
    try:
        with pytest.raises(NotImplementedError, match=feature):
            run.build()
    finally:
        run.close()
