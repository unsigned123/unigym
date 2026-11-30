"""Run session baseline: one live Run, cached query, stable env and model.

These tests pin the public session behavior that must survive the Run
ownership refactor: ``build()`` returns the run itself, ``env`` and the
runtime ``query`` handle keep their identity across reads, ``model`` is the
env's ``ModelSet`` and remains readable after close, and ``close()`` is
idempotent.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.capabilities.specs import backend_spec
from unigym.capabilities.traits import Trait
from unigym.query.errors import QueryStaleError
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runtime.actions import OrderedActionConfig, PolicyBinding
from unigym.world import World

_JOINTS = ("shoulder", "elbow")
_TINY_ARM = Path(__file__).resolve().parents[1] / "_support" / "data" / "tiny_arm.xml"
_ACTION_SPEC = OrderedActionConfig.from_mapping(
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
        runner="sync",
    )
    try:
        yield run
    finally:
        run.close()


def test_run_build_returns_the_same_live_run(run: Run) -> None:
    """A Run builds its live session exactly once and returns itself."""
    first = run.build(inspect=True)
    second = run.build(inspect=True)

    assert first is run
    assert second is run


def test_built_run_exposes_its_resolved_build_paths(run: Run) -> None:
    """A built run exposes the output/artifact paths the build resolved."""
    assert run.artifacts_dir is None
    assert run.out_dir is None

    built = run.build(inspect=True)

    assert built.artifacts_dir is None
    assert built.out_dir is not None
    assert Path(built.out_dir) == Path(run.out_dir)
    assert not hasattr(run.runner, "out_dir")
    assert not hasattr(run.runner, "artifacts_dir")
    assert Path(built.out_dir).is_dir()


def test_env_query_is_one_cached_handle(run: Run) -> None:
    """The env query handle is one cached object across reads."""
    built = run.build(inspect=True)

    assert built is run
    assert run.env.query is run.env.query


def test_env_model_is_the_model_set_and_survives_close(run: Run) -> None:
    """The env's model is its ModelSet and stays readable after close."""
    run.build(inspect=True)
    env = run.env
    model_set = env.model_set

    assert env.model is env.model_set
    assert env.model is model_set

    run.close()

    assert env.model is model_set


def test_run_identity_is_one_owned_object_and_survives_close(run: Run) -> None:
    """The Run owns one identity object; the runner and later reads share it."""
    run.build(inspect=True)
    identity = run.identity

    assert run.identity is identity
    assert run.runner.run_identity is identity
    assert not hasattr(run.env, "run_identity")

    run.close()

    assert run.identity is identity


def test_run_close_is_idempotent(run: Run) -> None:
    """The session boundary may be closed more than once."""
    run.build(inspect=True)

    run.close()
    run.close()


def test_built_run_keeps_returning_itself_after_close(run: Run) -> None:
    """A built Run remains the same session object after close."""
    run.build(inspect=True)
    run.close()

    assert run.build() is run


def test_never_built_closed_run_refuses_to_build(run: Run) -> None:
    """A never-built closed Run raises the teaching RuntimeError."""
    run.close()

    with pytest.raises(RuntimeError, match="closed"):
        run.build()


def test_run_has_no_manager_output_or_plan_passthrough_attributes(run: Run) -> None:
    """Ownership lives on env/spec/runner, never as Run pass-throughs."""
    removed = (
        "camera_manager",
        "prop_manager",
        "contact_manager",
        "sink",
        "writer",
        "logger",
        "recorder",
        "plan",
        "controls",
        "resolved_controls",
        "articulations",
        "cameras",
        "adapter",
    )
    for name in removed:
        assert not hasattr(run, name), name


def test_run_build_query_is_cached_when_the_backend_declares_runtime_query(run: Run) -> None:
    """The runtime query facade is created once per live session."""
    assert Trait.RUNTIME_QUERY in backend_spec("mujoco").traits
    run.build(inspect=True)

    first = run.env.query
    second = run.env.query

    assert second is first


def test_run_env_is_stable_across_calls(run: Run) -> None:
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


def test_env_model_set_is_env_model(run: Run) -> None:
    """``env.model`` and ``env.model_set`` are one object."""
    run.build(inspect=True)
    env = run.env

    assert env.model is env.model_set


def test_env_owns_the_control_plan(run: Run) -> None:
    """The control plan lives on the env, one stable object."""
    run.build(inspect=True)

    assert run.env.control_plan is not None
    assert run.env.control_plan is run.env.control_plan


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


def test_env_owns_state_writes(run: Run) -> None:
    """State writes are env-owned; the Run has no state-write facade."""
    env = run.build(inspect=True).env
    zero3 = torch.zeros(1, 3)
    ids = env.set_root_state(
        None,
        name="tiny",
        pos_w=torch.tensor([[0.0, 0.0, 0.8]]),
        quat_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        lin_vel_w=zero3,
        ang_vel_w=zero3,
    )
    assert ids.tolist() == [0]
    assert env.settle(None).tolist() == [0]
    for name in ("set_root_state", "set_joint_state", "settle"):
        assert not hasattr(run, name), name


def test_run_has_no_env_face_proxies(run: Run) -> None:
    """Every env-owned face is reached through env, never a Run proxy."""
    for name in (
        "query",
        "model",
        "native",
        "model_edit",
        "set_root_state",
        "set_joint_state",
        "settle",
    ):
        assert not hasattr(run, name), name
