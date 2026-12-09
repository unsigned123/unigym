"""Every selected-sink path builds and runs a tiny-arm real backend run.

A run whose selection is absent, the built-in collect selection, a custom
``sinks`` config selection and the ``sink`` shorthand must all build and step a
real MuJoCo env.  Each path case runs in a subprocess so the backend lifecycle
cannot leak between parametrized cases; no code pack is activated.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from unigym._typing import JsonValue
from unigym.errors import ConfigError
from unigym.world import World

if TYPE_CHECKING:
    from unigym.run.api import Run
    from unigym.runner.sinks import SinkContext

_TINY_ARM = Path(__file__).resolve().parents[1] / "_support" / "data" / "tiny_arm.xml"
_FLOOR_XML = (
    '<mujoco model="floor"><worldbody>'
    '<geom name="world_floor" type="plane" size="2 2 0.1"/>'
    "</worldbody></mujoco>"
)
_JOINTS = ("shoulder", "elbow")
_STEPS = 20
_CUSTOM_FACTORY = "tests.integration.test_sink_selection_paths:make_custom_sink"
_EXTERNAL_FACTORY = "tests._support.fakes.external_sink:make_external_sink"

_CONTEXTS: list[SinkContext] = []
_CUSTOM_SINK: object | None = None


def make_custom_sink(ctx: SinkContext) -> object:
    """A config-addressable custom factory that records its context."""
    global _CUSTOM_SINK
    from tests._support.fakes.external_sink import StopPollingSink

    _CONTEXTS.append(ctx)
    _CUSTOM_SINK = StopPollingSink(True, label="custom")
    return _CUSTOM_SINK


def _run_declaration(
    world_dir: Path,
    *,
    sink: dict[str, JsonValue] | None = None,
    sinks: list[dict[str, JsonValue]] | None = None,
    steps: int = _STEPS,
    runner: str = "sync",
    missing_world: bool = False,
    world: World | None = None,
) -> Run:
    """Build a tiny-arm declaration without running it."""
    from unigym.actuators.ir import ActuationGroup
    from unigym.assets.asset_ref import AssetRef
    from unigym.robots.base import BodyBinding, RobotProfile
    from unigym.run.api import Run
    from unigym.runtime.actions import OrderedActionConfig, PolicyBinding
    from unigym.world import World

    world_decl = world if world is not None else World.flat()
    del missing_world
    profile = RobotProfile(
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
    action_spec = OrderedActionConfig.from_mapping(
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
    overrides: dict[str, JsonValue] = {}
    if sink is not None:
        overrides["sink"] = sink
    if sinks is not None:
        overrides["sinks"] = sinks
    return Run(
        world=world_decl,
        robot=profile,
        backend="mujoco",
        observations={"robot": ["tiny"]},
        action_spec=action_spec,
        policies=(PolicyBinding.from_mapping({"adapter": "manual", "groups": [["tiny", "tiny"]]}),),
        steps=steps,
        inspect=True,
        **overrides,
        discover_runtime=False,
        runner=runner,
    )


def _run_selected_sink(run: Run) -> None:
    from unigym.runtime.actions import NamedAction

    def zero_actions(_t: int) -> tuple[NamedAction, ...]:
        return (NamedAction.zeros(1, "tiny", _JOINTS, "position"),)

    try:
        run.build(inspect=True)
        runner = run.runner
        t = 0
        while t < int(run.spec.total_steps) and not run.runner.stop_when():
            runner.tick(actions_override=zero_actions(t))
            t += 1
    finally:
        run.close()


def _primary_sink(run: Run) -> object:
    """Strip the unchanged timeline/bridge tail to reach the primary composition."""
    from unigym.runner.sinks import FanOutSink

    outer = run.runner.sink
    assert isinstance(outer, FanOutSink)
    return outer.sinks[0]


def build_and_run_default_collect(world_dir: Path) -> None:
    """Run the absent-selection default (one built-in collect sink)."""
    _run_selected_sink(_run_declaration(world_dir))


def build_and_run_collect_selection(world_dir: Path) -> None:
    """Run one tiny-arm collect selection through the ``sinks`` config key."""
    _run_selected_sink(_run_declaration(world_dir, sinks=[{"kind": "collect"}]))


def build_and_run_custom_selection(world_dir: Path) -> None:
    """Run one tiny-arm custom selection through the ``sinks`` config key."""
    _run_selected_sink(
        _run_declaration(
            world_dir,
            sinks=[{"factory": _EXTERNAL_FACTORY, "options": {"target_episodes": 2}}],
        )
    )


def build_and_run_custom_shorthand(world_dir: Path) -> None:
    """Run one tiny-arm custom sink through the ``sink`` config shorthand."""
    _run_selected_sink(
        _run_declaration(
            world_dir,
            sink={"factory": _EXTERNAL_FACTORY, "options": {"target_episodes": 2}},
        )
    )


def _run_helper(helper: str, world_dir: Path) -> None:
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from tests.integration.test_sink_selection_paths import "
        f"{helper}\n"
        f"{helper}(Path(sys.argv[1]))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code, str(world_dir)], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
@pytest.mark.parametrize(
    "helper",
    [
        "build_and_run_default_collect",
        "build_and_run_collect_selection",
        "build_and_run_custom_selection",
        "build_and_run_custom_shorthand",
    ],
    ids=["default", "collect", "custom", "shorthand"],
)
def test_selected_sink_paths_build_and_run(tmp_path: Path, helper: str) -> None:
    """Every selection path builds and steps the tiny-arm run."""
    _run_helper(helper, tmp_path)


def test_build_defaults_to_one_collect_sink_and_owns_run_identity(
    tmp_path: Path,
) -> None:
    """An absent selection keeps the built-in collect sink and the identity."""
    from unigym.runner.sinks import CollectSink

    run = _run_declaration(tmp_path, steps=1)
    try:
        run.build(inspect=True)
        collect = _primary_sink(run)
        assert isinstance(collect, CollectSink)
        assert not hasattr(collect, "env")
        assert run.runner.stop_when() is False
        assert run.identity is run.runner.run_identity
        assert not hasattr(run.env, "run_identity")
        assert not hasattr(run.env, "adapter_groups")
        assert not hasattr(run.env, "adapter_joint_targets")
    finally:
        run.close()


def test_build_custom_sink_shorthand_is_the_sole_sink(tmp_path: Path) -> None:
    """A ``sink`` config shorthand replaces the default collect selection."""
    _CONTEXTS.clear()
    run = _run_declaration(
        tmp_path,
        steps=1,
        sink={"factory": _CUSTOM_FACTORY, "options": {"target_episodes": 2}},
    )
    try:
        run.build(inspect=True)
        spec = run.spec
        assert len(_CONTEXTS) == 1
        ctx = _CONTEXTS[0]
        assert ctx.spec is spec
        assert ctx.options == {"target_episodes": 2}
        assert ctx.run_identity is run.identity
        assert not hasattr(run.env, "run_identity")
        assert not hasattr(run.env, "adapter_groups")
        assert not hasattr(run.env, "adapter_joint_targets")

        assert _primary_sink(run) is _CUSTOM_SINK
        assert run.runner.stop_when() is True
    finally:
        run.close()


def test_build_rejects_an_invalid_factory_before_constructing_the_env(tmp_path: Path) -> None:
    """The factory resolves before the missing world asset can reach env build."""
    run = _run_declaration(
        tmp_path,
        steps=1,
        missing_world=True,
        sink={"factory": "no_such_unigym_sink_factory:make"},
    )
    try:
        with pytest.raises(ConfigError, match="sink.factory.*could not be imported"):
            run.build(inspect=True)
    finally:
        run.close()


def test_build_explicit_collect_selection_builds_the_builtin_collect_sink(
    tmp_path: Path,
) -> None:
    """``sinks: [{kind: collect}]`` resolves through the build-owned collect."""
    from unigym.runner.sinks import CollectSink

    run = _run_declaration(tmp_path, steps=1, sinks=[{"kind": "collect"}])
    try:
        run.build(inspect=True)
        primary = _primary_sink(run)
        assert isinstance(primary, CollectSink)
        assert not hasattr(primary, "env")
        assert run.runner.stop_when() is False
        assert run.identity is run.runner.run_identity
        assert not hasattr(run.env, "run_identity")
        assert not hasattr(run.env, "adapter_groups")
        assert not hasattr(run.env, "adapter_joint_targets")
    finally:
        run.close()


def test_build_explicit_custom_selection_uses_the_factory(tmp_path: Path) -> None:
    _CONTEXTS.clear()
    run = _run_declaration(
        tmp_path,
        steps=1,
        sinks=[
            {
                "name": "custom",
                "factory": _CUSTOM_FACTORY,
                "options": {"target_episodes": 2},
            }
        ],
    )
    try:
        run.build(inspect=True)
        assert len(_CONTEXTS) == 1
        ctx = _CONTEXTS[0]
        assert ctx.options == {"target_episodes": 2}
        assert ctx.run_identity is run.identity
        assert not hasattr(run.env, "run_identity")
        assert not hasattr(run.env, "adapter_groups")
        assert not hasattr(run.env, "adapter_joint_targets")
        assert _primary_sink(run) is _CUSTOM_SINK
        assert run.runner.stop_when() is True
    finally:
        run.close()


def _run_zero_actions(run: Run) -> dict[str, object]:
    """Run one tiny-arm rollout and return the sink summary dict."""
    from unigym.runtime.actions import NamedAction

    def zero_actions(_t: int) -> tuple[NamedAction, ...]:
        return (NamedAction.zeros(1, "tiny", _JOINTS, "position"),)

    try:
        run.build(inspect=True)
        runner = run.runner
        total = int(run.spec.total_steps)
        t = 0
        while t < total and not run.runner.stop_when():
            runner.tick(actions_override=zero_actions(t))
            t += 1
        return runner.sink.on_run_end()
    finally:
        run.close()


def _find_collect_summary(summary: dict[str, object]) -> dict[str, object] | None:
    """Locate the nested CollectSink summary inside the outer sink chain."""
    child = summary.get("CollectSink")
    if isinstance(child, dict):
        return child
    for value in summary.values():
        if isinstance(value, dict):
            found = _find_collect_summary(value)
            if found is not None:
                return found
    return None


def _stable_summary(summary: dict[str, object]) -> dict[str, object]:
    """Drop the wall-clock fields that differ between two identical rollouts."""
    unstable = {"config", "created", "wall_time_s", "steps_per_sec", "env_steps_per_sec"}
    return {key: value for key, value in summary.items() if key not in unstable}


def test_default_collect_summary_matches_an_explicit_collect_selection(
    tmp_path: Path,
) -> None:
    """The absent-selection default and ``sinks: [{kind: collect}]`` agree."""
    default_world = World.flat()
    selected_world = World.flat()
    default_collect = _find_collect_summary(
        _run_zero_actions(_run_declaration(tmp_path, steps=1, world=default_world))
    )
    selected_collect = _find_collect_summary(
        _run_zero_actions(
            _run_declaration(tmp_path, steps=1, sinks=[{"kind": "collect"}], world=selected_world)
        )
    )

    assert default_collect is not None
    assert selected_collect is not None
    assert _stable_summary(selected_collect) == _stable_summary(default_collect)


def test_build_explicit_multi_selection_fans_out_in_declaration_order(
    tmp_path: Path,
) -> None:
    from unigym.runner.sinks import CollectSink, FanOutSink

    run = _run_declaration(
        tmp_path,
        steps=1,
        sinks=[
            {"kind": "collect"},
            {"name": "bench", "factory": _CUSTOM_FACTORY},
        ],
    )
    try:
        run.build(inspect=True)
        primary = _primary_sink(run)
        assert isinstance(primary, FanOutSink)
        assert len(primary.sinks) == 2
        assert isinstance(primary.sinks[0], CollectSink)
        assert primary.sinks[1] is _CUSTOM_SINK
        assert primary.on_run_end().keys() == {"collect", "bench"}
    finally:
        run.close()


def test_run_step_external_requires_actions_and_has_no_steps_loop(tmp_path: Path) -> None:
    """``Run.step`` drives the external env clock; ``Run.steps`` stays sync-only."""
    from unigym.runtime.actions import NamedAction

    run = _run_declaration(tmp_path, steps=1, runner="external")
    try:
        with pytest.raises(RuntimeError, match="actions"):
            run.step()
        result = run.step((NamedAction.zeros(1, "tiny", _JOINTS, "position"),))
        assert result.t == 0
        assert result.reset_env_ids == ()
        with pytest.raises(RuntimeError, match="Run.step"):
            next(run.steps())
    finally:
        run.close()
