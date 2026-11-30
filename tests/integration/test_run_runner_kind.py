"""The required runner kind and external-only run isolation (real tiny arm)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.errors import ConfigError
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.run.spec import RunnerKind
from unigym.runner.external import ExternalRunner
from unigym.runtime.actions import NamedAction, OrderedActionConfig, PolicyBinding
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


def _run(
    tmp_path: Path,
    *,
    runner: RunnerKind,
    inspect: bool = True,
    output_dir: str | None = None,
) -> Run:
    """One tiny-arm run over the real MuJoCo backend."""
    return Run(
        world=World.base(mjcf=_floor_world(tmp_path)),
        robot=_profile(),
        backend="mujoco",
        observations={"robot": ["tiny"]},
        action_spec=_ACTION_SPEC,
        policies=_POLICIES,
        steps=1,
        inspect=inspect,
        output_dir=output_dir,
        runner=runner,
    )


def _action() -> NamedAction:
    """One named position target for the tiny arm."""
    return NamedAction.zeros(1, "tiny", _JOINTS, "position")


def test_build_returns_the_same_run_object(tmp_path: Path) -> None:
    """A Run builds its live session once and returns itself."""
    run = _run(tmp_path, runner="sync")
    try:
        assert run.build(inspect=True) is run
        assert run.build() is run
    finally:
        run.close()


def test_external_run_owns_no_output_stack_or_output_dir(tmp_path: Path) -> None:
    """An external build is the env plus one runner; the caller owns output."""
    out_dir = tmp_path / "external_out"
    run = _run(tmp_path, runner="external", inspect=False, output_dir=str(out_dir))
    try:
        run.build()
        assert isinstance(run.runner, ExternalRunner)
        for name in (
            "sink",
            "writer",
            "logger",
            "recorder",
            "values",
            "replay",
            "stop_when",
            "rewind_providers",
        ):
            assert not hasattr(run.runner, name), name
        assert not out_dir.exists()
        with pytest.raises(RuntimeError, match="external runner owns no bridge"):
            _ = run.bridge
    finally:
        run.close()


def test_external_step_requires_actions_and_forwards_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run.step dispatches to ExternalRunner and hands the command to env.step."""
    run = _run(tmp_path, runner="external", inspect=False)
    try:
        run.build()
        with pytest.raises(RuntimeError, match="actions"):
            run.step()

        seen: list[torch.Tensor | None] = []
        env_step = run.env.step

        def probe(actions, *, raw_action=None, cmd=None):
            seen.append(cmd)
            return env_step(actions, raw_action=raw_action, cmd=cmd)

        monkeypatch.setattr(run.env, "step", probe)
        command = torch.tensor([[0.25]], dtype=torch.float32)
        result = run.step((_action(),), command=command)

        assert result.t == 0
        assert result.terminated is None
        assert seen == [command]
    finally:
        run.close()


def test_sync_step_rejects_a_caller_command(tmp_path: Path) -> None:
    """The sync runner owns its command; a caller command is a teaching error."""
    run = _run(tmp_path, runner="sync")
    try:
        run.build(inspect=True)
        with pytest.raises(ValueError, match="command= is only accepted"):
            run.step(command=torch.tensor([[0.25]], dtype=torch.float32))
    finally:
        run.close()


def test_external_run_with_a_sink_config_fails_fast(tmp_path: Path) -> None:
    """A sink selects the sync output stack; external construction refuses it."""
    cfg = {
        "run_name": "external-sink",
        "seed": 0,
        "env": {"backend": "mujoco", "num_envs": 1},
        "world_base": {"mjcf": "model.xml"},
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
        "sinks": [{"kind": "collect"}],
    }
    run = Run(cfg, runner="external")
    try:
        with pytest.raises(ConfigError, match="runner='external' owns no output"):
            _ = run.spec
    finally:
        run.close()


def test_run_has_no_dynamic_runner_selection(tmp_path: Path) -> None:
    """The required kind removes the selector and the Run-level output proxies."""
    run = _run(tmp_path, runner="external")
    try:
        assert not hasattr(run, "select_runner")
        assert not hasattr(run, "external")
        for name in (
            "sink",
            "writer",
            "logger",
            "recorder",
            "camera_manager",
            "prop_manager",
            "contact_manager",
            "adapter",
        ):
            assert not hasattr(run, name), name
    finally:
        run.close()
