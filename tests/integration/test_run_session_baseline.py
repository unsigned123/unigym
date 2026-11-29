"""Run session baseline: one live instance, cached query, stable env and model.

These tests pin the public session behavior that must survive the Run
ownership refactor: ``build()`` is a once-only transition, ``env`` and the
runtime ``query`` handle keep their identity across reads, ``model`` is the
env's ``ModelSet`` and remains readable after close, and ``close()`` is
idempotent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.capabilities.specs import backend_spec
from unigym.capabilities.traits import Trait
from unigym.query.errors import QueryStaleError
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runtime.actions import OrderedActionSpec, PolicyBinding
from unigym.world import World

_JOINTS = ("shoulder", "elbow")
_TINY_ARM = Path(__file__).resolve().parents[1] / "_support" / "data" / "tiny_arm.xml"
_ACTION_SPEC = OrderedActionSpec.from_mapping(
    [
        {
            "name": "tiny",
            "articulation": "tiny",
            "joints": list(_JOINTS),
            "target": "position",
            "role": "body",
        }
    ]
)
_POLICIES = (PolicyBinding.from_mapping({"adapter": "manual", "groups": [["tiny", "tiny"]]}),)


def _profile() -> RobotProfile:
    """A tiny arm profile with the asset, topology and actuation a build needs."""
    return RobotProfile(
        name="tiny",
        joint_sets={"body": _JOINTS},
        default_joint_pos={"shoulder": 0.1, "elbow": -0.2},
        assets=AssetRef(mjcf=str(_TINY_ARM)),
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


def _floor_world(tmp_path: Path) -> Path:
    """A minimal declarable world; the robot profile supplies the arm."""
    path = tmp_path / "world.xml"
    path.write_text(
        '<mujoco model="floor"><worldbody>'
        '<geom name="world_floor" type="plane" size="2 2 0.1"/>'
        "</worldbody></mujoco>",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def run(tmp_path: Path):
    """An unbuilt Run over the tiny CPU arm; the fixture owns its closure."""
    run = Run(
        world=World.base(mjcf=_floor_world(tmp_path)),
        robot=_profile(),
        backend="mujoco",
        observations={"robot": ["tiny"]},
        action_spec=_ACTION_SPEC,
        policies=_POLICIES,
        steps=1,
        inspect=True,
    )
    try:
        yield run
    finally:
        run.close()


def test_run_build_returns_the_same_live_instance(run: Run) -> None:
    """A Run builds its live session exactly once."""
    first = run.build(inspect=True)
    second = run.build(inspect=True)

    assert second is first


def test_run_model_is_the_env_model_set_and_survives_close(run: Run) -> None:
    """run.model is the env's ModelSet and stays readable after close."""
    instance = run.build(inspect=True)
    model_set = instance.env.model_set

    assert run.model is model_set

    run.close()

    assert run.model is model_set


def test_run_close_is_idempotent(run: Run) -> None:
    """The session boundary may be closed more than once."""
    run.build(inspect=True)

    run.close()
    run.close()


def test_run_build_query_is_cached_when_the_backend_declares_runtime_query(run: Run) -> None:
    """The runtime query facade is created once per live session."""
    assert Trait.RUNTIME_QUERY in backend_spec("mujoco").traits
    instance = run.build(inspect=True)

    first = instance.query
    second = instance.query

    assert second is first


def test_run_build_env_is_stable_across_calls(run: Run) -> None:
    """Repeated builds expose one and the same env backend."""
    first = run.build(inspect=True).env
    second = run.build(inspect=True).env

    assert second is first


def test_env_owns_the_profile_built_from_the_spec(run: Run) -> None:
    """The env stores one stable effective profile derived from the spec."""
    env = run.build(inspect=True).env
    profiles = run.spec.robot_profiles

    assert profiles is not None
    assert env.profile.name == "tiny"
    assert env.profile == profiles["tiny"]
    assert env.profile is env.profile


def test_env_model_set_is_the_run_model(run: Run) -> None:
    """``run.model`` and ``env.model``/``env.model_set`` are one object."""
    instance = run.build(inspect=True)
    env = instance.env

    assert env.model is env.model_set
    assert env.model_set is run.model


def test_env_owns_the_control_plan(run: Run) -> None:
    """``run.plan`` forwards to the env-owned control plan."""
    instance = run.build(inspect=True)

    assert instance.env.control_plan is run.plan


def test_env_action_groups_are_the_effective_table(run: Run) -> None:
    """The stamped action groups are the stable effective-group alias."""
    env = run.build(inspect=True).env

    assert env.action_groups == env.effective_action_groups


def test_env_manager_aliases_share_the_backend_storage(run: Run) -> None:
    """``cameras``/``props``/``contacts`` alias the manager attributes."""
    env = run.build(inspect=True).env

    assert env.cameras is env.camera_manager
    assert env.props is env.prop_manager
    assert env.contacts is env.contact_manager


def test_env_query_is_stale_after_close(run: Run) -> None:
    """A closed env rejects the runtime query with ``QueryStaleError``."""
    env = run.build(inspect=True).env

    run.close()

    with pytest.raises(QueryStaleError, match="stale"):
        env.query
