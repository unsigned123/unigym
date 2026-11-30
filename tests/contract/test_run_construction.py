"""Run construction requires an explicit robot for minimal/world runs."""

from __future__ import annotations

import pytest

from unigym.capabilities.selection import BackendSelectionError
from unigym.capabilities.versions import isaaclab_version
from unigym.errors import ConfigError
from unigym.robots import register_robot, restore_robot_registry, snapshot_robot_registry
from unigym.run.api import Run
from unigym.world import World
from tests._support.profiles import fixture_profile


@pytest.fixture(autouse=True)
def _fixture_robot():
    """Expose one real profile to the programmatic builder tests."""
    snapshot = snapshot_robot_registry()
    register_robot("fixture_arm", fixture_profile)
    yield
    restore_robot_registry(snapshot)


def _world() -> World:
    """A world declaration that never touches the engine or the filesystem."""
    return World.base(mjcf="model.xml")


def test_minimal_construction_without_robot_fails():
    """The world/minimal form has no implicit default robot."""
    with pytest.raises(ConfigError, match="explicit robot"):
        Run(world=_world(), runner="sync")
    with pytest.raises(ConfigError, match="explicit robot"):
        Run.minimal(world=_world(), runner="sync")


def test_minimal_construction_requires_an_explicit_backend():
    """There is no implicit backend default; the hint lists the canonical names."""
    with pytest.raises(ConfigError, match=r"backend is required") as excinfo:
        Run(world=_world(), robot="fixture_arm", runner="sync")

    message = str(excinfo.value)
    for canonical in (
        "mujoco",
        "mjwarp",
        "isaaclab2",
        "isaaclab3_physx",
        "isaaclab3_newton",
    ):
        assert canonical in message


def test_minimal_construction_accepts_explicit_robot():
    """An explicit registered robot name remains valid."""
    run = Run(
        world=_world(),
        robot="fixture_arm",
        backend="mujoco",
        observations={"robot": ["fixture_arm"]},
        runner="sync",
    )

    assert run.spec.cfg["articulations"][0]["name"] == "fixture_arm"


def test_cfg_with_articulations_needs_no_robot_injection():
    """A config that declares articulations is used as-is when robot is omitted."""
    cfg = {
        "run_name": "r",
        "seed": 7,
        "env": {"backend": "isaaclab2", "num_envs": 1},
        "collect": {"steps": 1},
        "articulations": [{"name": "arm", "joints": [{"name": "shoulder"}]}],
        "action_spec": [
            {
                "name": "arm",
                "articulation": "arm",
                "joints": ["shoulder"],
                "target": "position",
                "role": "body",
            }
        ],
        "policies": [{"adapter": "manual", "groups": [["arm", "arm"]]}],
        "observations": {"robot": ["arm"]},
    }

    run = Run(cfg, runner="sync")

    assert [art["name"] for art in run.spec.cfg["articulations"]] == ["arm"]
    assert run.spec.cfg["action_spec"][0]["articulation"] == "arm"


def test_robot_declaration_dict_passes_actuation_through():
    """The programmatic declaration dict carries the neutral actuation IR."""
    actuation = [
        {
            "name": "body",
            "law": "standard_pd",
            "joint_set": "body",
            "gains": {"kp": 1.0, "kd": 1.0},
        }
    ]

    run = Run(
        world=_world(),
        robot={"name": "fixture_arm", "actuation": actuation},
        backend="mujoco",
        observations={"robot": ["fixture_arm"]},
        runner="sync",
    )

    assert run.spec.cfg["articulations"][0]["actuation"] == actuation


def test_bare_robot_string_live_build_fails_the_actuation_hard_cut():
    """Run(robot=...) stays representable but carries no actuation to build."""
    run = Run(
        world=_world(),
        robot="fixture_arm",
        backend="mujoco",
        observations={"robot": ["fixture_arm"]},
        runner="sync",
    )

    with pytest.raises(ValueError, match="no `actuation`"):
        run.build()


def _live_cfg(**env_params):
    return {
        "run_name": "r",
        "seed": 7,
        "env": {"backend": "isaaclab2", "num_envs": 1, "params": env_params},
        "collect": {"steps": 1},
        "articulations": [{"name": "arm", "joints": [{"name": "shoulder"}]}],
        "action_spec": [
            {
                "name": "arm",
                "articulation": "arm",
                "joints": ["shoulder"],
                "target": "position",
                "role": "body",
            }
        ],
        "policies": [{"adapter": "manual", "groups": [["arm", "arm"]]}],
        "observations": {"robot": ["arm"]},
    }


def test_live_build_rejects_top_level_actuator():
    """The removed top-level actuator override fails before construction."""
    cfg = _live_cfg()
    cfg["actuator"] = {"type": "implicit_pd"}

    with pytest.raises(ValueError, match="top-level `actuator:`"):
        Run(cfg, runner="sync").build()


@pytest.mark.parametrize("key", ["actuators", "kp", "kd", "hand_kp", "hand_kd"])
def test_live_build_rejects_removed_gain_env_params(key):
    """The removed env actuator/gain channels fail before construction."""
    with pytest.raises(ValueError, match="removed actuator/gain keys"):
        Run(_live_cfg(**{key: {}}), runner="sync").build()


def test_live_build_isaaclab3_without_stack_raises_selection_error():
    """A missing IsaacLab stack is a selection error, not an internal TypeError."""
    if isaaclab_version() is not None:
        pytest.skip("requires the d0 base environment without an IsaacLab stack")

    cfg = _live_cfg()
    cfg["env"]["backend"] = "isaaclab3_physx"

    with pytest.raises(BackendSelectionError, match="isaaclab stack"):
        Run(cfg, runner="sync").build()


def test_spec_rejects_the_removed_camera_depth_key():
    """The retired top-level `camera_depth:` key fails at spec construction."""
    cfg = _live_cfg()
    cfg["camera_depth"] = {"width": 106, "height": 60}

    with pytest.raises(ConfigError, match="camera_depth"):
        Run(cfg, runner="sync").spec


def test_spec_rejects_the_removed_filters_key_with_a_migration_hint():
    """Episode filtering is gone; a `filters:` section fails at spec construction."""
    cfg = _live_cfg()
    cfg["filters"] = [{"name": "base_contact", "params": {}}]

    with pytest.raises(ConfigError, match="filters") as excinfo:
        Run(cfg, runner="sync").spec

    message = str(excinfo.value)
    assert "no longer supported" in message
    assert "hint:" in message


def test_spec_keeps_a_renamed_profile_backed_articulation():
    """A renamed articulation selecting a profile is valid run construction."""
    cfg = _live_cfg()
    cfg["articulations"][0]["name"] = "humanoid"
    cfg["articulations"][0]["params"] = {"profile": "g1"}
    cfg["action_spec"][0]["articulation"] = "humanoid"
    cfg["policies"][0]["groups"] = [["humanoid", "arm"]]

    spec = Run(cfg, runner="sync").spec

    assert spec.articulations[0].name == "humanoid"
    assert spec.articulations[0].params == {"profile": "g1"}


def test_run_has_no_cfg_property():
    """The effective config is owned by ``RunConfig``; ``Run.cfg`` is gone."""
    run = Run(_live_cfg(), runner="sync")

    assert not hasattr(run, "cfg")
    assert run.spec.cfg["run_name"] == "r"
