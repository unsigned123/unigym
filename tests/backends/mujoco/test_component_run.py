"""The MuJoCo sync build runs the component pipeline over the neutral backend."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import Backend, BackendClosedError
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runner.base import ComponentStepResult
from unigym.runner.sync import ComponentRunner
from unigym.runtime.actions import NamedAction, OrderedActionConfig, PolicyBinding
from unigym.world import World

_JOINTS = ("shoulder", "elbow")
_TINY_ARM = Path(__file__).resolve().parents[2] / "_support" / "data" / "tiny_arm.xml"
_OBS_JOINT = "articulation/tiny/joint_pos"
_OBS_POS = "articulation/tiny/base_pos_w"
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


def _run(num_envs: int) -> Run:
    return Run(
        world=World.flat(),
        robot=_profile(),
        backend="mujoco",
        observations={"robot": ["tiny"], "values": [_OBS_JOINT, _OBS_POS]},
        action_spec=_ACTION_SPEC,
        policies=_POLICIES,
        num_envs=num_envs,
        steps=2,
        inspect=True,
        runner="sync",
    )


def _action(num_envs: int) -> tuple[NamedAction, ...]:
    return (
        NamedAction(
            articulation="tiny",
            values=torch.zeros(num_envs, len(_JOINTS)),
            joint_names=_JOINTS,
            kind="position",
        ),
    )


def test_component_build_steps_observations_and_writes_a_record(tmp_path: Path) -> None:
    """A sync build ticks the backend and records the published component values."""
    run = _run(num_envs=2)
    try:
        built = run.build(inspect=True)
        backend = built.backend
        assert isinstance(backend, Backend)
        assert isinstance(built.runner, ComponentRunner)

        result = run.step(_action(2))
        assert isinstance(result, ComponentStepResult)
        assert result.t == 0
        assert tuple(sorted(result.values)) >= (
            "action/command",
            "action/group/tiny/tiny",
            "action/raw",
            f"obs/{_OBS_JOINT}",
            f"obs/{_OBS_POS}",
        )

        positions, _ = backend.read_articulation_joint_state(None, "tiny")
        published = result.values[f"obs/{_OBS_JOINT}"].payload
        assert isinstance(published, torch.Tensor)
        np.testing.assert_allclose(published.numpy(), positions, rtol=0, atol=1e-6)

        run.step(_action(2))
        run.close()
        with np.load(os.path.join(str(run.out_dir), "shard_0000.npz"), allow_pickle=True) as shard:
            assert shard["action_raw"].shape == (2,)
            assert shard["action_target/tiny"].shape == (2, 2, 2)
            assert shard["articulation/tiny/joint_pos"].shape == (2, 2, 2)
            assert shard["articulation/tiny/base_pos"].shape == (2, 2, 3)
    finally:
        run.close()


def test_component_run_close_closes_the_backend_once() -> None:
    """The component runner owns the backend close after the cutover."""
    run = _run(num_envs=1)
    try:
        backend = run.build(inspect=True).backend
        run.close()
        run.close()
        try:
            backend.step(1)
        except BackendClosedError:
            pass
        else:  # pragma: no cover - explicit ownership assertion
            raise AssertionError("backend accepted a step after Run.close()")
    finally:
        run.close()
