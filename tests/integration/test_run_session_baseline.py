"""Run session baseline: one live Run over the neutral env, stable identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import Backend
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runtime.actions import OrderedActionConfig, PolicyBinding
from unigym.runner.sync import ComponentRunner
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


@pytest.fixture
def run() -> Run:
    """An unbuilt Run over the tiny CPU arm and a neutral flat ground."""
    run = Run(
        world=World.flat(),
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


def test_built_run_exposes_its_resolved_build_path(run: Run) -> None:
    """A built run exposes the output path the build resolved."""
    assert run.out_dir is None

    built = run.build(inspect=True)

    assert built.out_dir is not None
    assert Path(built.out_dir) == Path(run.out_dir)
    assert not hasattr(run.runner, "out_dir")
    assert Path(built.out_dir).is_dir()


def test_built_env_is_the_neutral_backend(run: Run) -> None:
    """The MuJoCo sync build returns the neutral backend and component runner."""
    built = run.build(inspect=True)

    assert isinstance(built.env, Backend)
    assert built.backend is built.env
    assert isinstance(built.runner, ComponentRunner)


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


def test_runner_owns_the_component_pipeline(run: Run) -> None:
    """The component runner owns action, observation and output components."""
    runner = run.build(inspect=True).runner
    assert isinstance(runner, ComponentRunner)
    names = {component.name for component in runner.components.lifecycle()}

    assert {"action", "observation", "output:collect", "output:bridge"} <= names


def test_action_spec_is_frozen_on_the_spec(run: Run) -> None:
    """The authored action groups are immutable spec facts, not env surface."""
    spec = run.build(inspect=True).spec

    assert spec.action_spec is spec.action_spec
    assert tuple(group.name for group in spec.action_spec.groups) == ("tiny",)


def test_backend_owns_state_writes(run: Run) -> None:
    """State writes are backend-owned; the Run has no state-write facade."""
    backend = run.build(inspect=True).backend
    zero3 = np.zeros((1, 3), dtype=np.float64)
    backend.write_root_state(
        None,
        "tiny",
        np.array([[0.0, 0.0, 0.8]], dtype=np.float64),
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        zero3,
        zero3,
    )
    backend.on_reset(np.array([0], dtype=np.int64))
    for name in ("set_root_state", "set_joint_state", "settle"):
        assert not hasattr(run, name), name


def test_run_env_is_stable_across_calls(run: Run) -> None:
    """Repeated builds expose one and the same env backend."""
    first = run.build(inspect=True).env
    second = run.build(inspect=True).env

    assert second is first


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
