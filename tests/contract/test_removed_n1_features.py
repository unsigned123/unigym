"""Removed N1 surfaces fail fast with a teaching error."""

from __future__ import annotations

import pytest

from unigym.capabilities.specs import backend_spec
from unigym.capabilities.traits import CANONICAL_BACKENDS
from unigym.errors import ConfigError
from unigym.run.api import Run
from unigym.run.spec import build_spec
from unigym.world import Box, World


def _cfg() -> dict[str, object]:
    return {
        "run_name": "removed",
        "seed": 0,
        "env": {"backend": "mujoco", "num_envs": 1},
        "collect": {"steps": 1},
        "articulations": [{"name": "arm", "joints": [{"name": "joint"}]}],
        "action_spec": [
            {
                "name": "arm",
                "articulation": "arm",
                "joints": ["joint"],
                "target": "position",
                "role": "body",
            }
        ],
        "policies": [{"adapter": "manual", "groups": [["arm", "arm"]]}],
        "observations": {"robot": ["arm"]},
    }


def test_only_mujoco_is_a_canonical_backend() -> None:
    assert CANONICAL_BACKENDS == ("mujoco",)
    assert backend_spec("mujoco").name == "mujoco"


@pytest.mark.parametrize("name", ["mjwarp", "isaaclab2", "isaaclab3_physx", "isaaclab3_newton"])
def test_retired_backends_are_rejected(name: str) -> None:
    from argparse import Namespace

    cfg = _cfg()
    cfg["env"] = {"backend": name, "num_envs": 1}

    with pytest.raises(ConfigError, match="not a canonical backend"):
        build_spec(cfg, Namespace(config="run.yaml", runner_kind="sync"))


def test_world_base_config_is_rejected() -> None:
    from argparse import Namespace

    cfg = _cfg()
    cfg["world_base"] = {"mjcf": "world.xml"}

    with pytest.raises(ConfigError, match="world_base.*removed"):
        build_spec(cfg, Namespace(config="run.yaml", runner_kind="sync"))


@pytest.mark.parametrize("kwargs", [{"mjcf": "w.xml"}, {"urdf": "w.urdf"}, {"usd": "w.usd"}])
def test_world_base_constructor_is_a_teaching_error(kwargs: dict[str, str]) -> None:
    with pytest.raises(NotImplementedError, match="World.base is unsupported"):
        World.base(**kwargs)


def test_run_cameras_keyword_was_removed() -> None:
    with pytest.raises(ConfigError, match="cameras.*removed"):
        Run(_cfg(), cameras=[], runner="sync")


def test_world_dynamic_objects_are_rejected() -> None:
    with pytest.raises(NotImplementedError, match="dynamic=True.*unsupported"):
        World().add(Box((0.1, 0.1, 0.1), name="crate"), dynamic=True)
