"""Explicit sink selection composition and stop-predicate wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.errors import ConfigError
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.run.build import (
    _combine_stop,
    _metrics_source_for,
    _sink_stop_when,
)
from unigym.run.sink import CollectSinkSpec, SinkSpec
from unigym.runner.sinks import CollectSink, FanOutSink
from unigym.runtime.actions import NamedAction, OrderedActionSpec, PolicyBinding
from unigym.world import World
from tests._support.fakes.external_sink import (
    MetricsFeedSink,
    NonCallableMetricsSink,
    RecordingSink,
    StopPollingSink,
)

TINY_ARM = Path(__file__).resolve().parents[2] / "_support" / "data" / "tiny_arm.xml"
JOINTS = ("shoulder", "elbow")
ACTION_SPEC = OrderedActionSpec.from_mapping(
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


def test_fanout_stop_when_ors_children_and_ignores_plain_sinks() -> None:
    """Children without the capability contribute nothing to the OR."""
    first = StopPollingSink(False)
    second = StopPollingSink(True)
    fanout = FanOutSink(RecordingSink("plain"), first, second)

    assert fanout.stop_when() is True
    assert first.polls == 1
    assert second.polls == 1


def test_fanout_stop_when_short_circuits_at_the_first_true_child() -> None:
    first = StopPollingSink(True)
    second = StopPollingSink(False)

    assert FanOutSink(first, second).stop_when() is True
    assert second.polls == 0


def test_fanout_stop_when_participates_through_a_nested_fanout() -> None:
    """The composite does not flatten children; nested fan-out recurses itself."""
    inner = FanOutSink(StopPollingSink(True))

    assert FanOutSink(RecordingSink("plain"), inner).stop_when() is True


def test_sink_stop_when_detects_the_optional_capability_only() -> None:
    assert _sink_stop_when(None) is None
    assert _sink_stop_when(RecordingSink("plain")) is None

    stopper = StopPollingSink(False)
    predicate = _sink_stop_when(stopper)

    assert predicate is not None
    assert predicate() is False
    assert stopper.polls == 1


def test_combine_stop_keeps_the_single_predicate_unchanged() -> None:
    predicate = StopPollingSink(False).stop_when

    assert _combine_stop(None, None) is None
    assert _combine_stop(predicate, None) is predicate
    assert _combine_stop(None, predicate) is predicate


def test_combine_stop_ors_in_argument_order_with_short_circuit() -> None:
    calls: list[str] = []

    def first() -> bool:
        calls.append("first")
        return True

    def second() -> bool:
        calls.append("second")
        return False

    combined = _combine_stop(first, second)

    assert combined is not None
    assert combined() is True
    assert calls == ["first"]


def test_combine_stop_evaluates_the_second_predicate_when_needed() -> None:
    calls: list[str] = []

    def first() -> bool:
        calls.append("first")
        return False

    def second() -> bool:
        calls.append("second")
        return True

    combined = _combine_stop(first, second)

    assert combined is not None
    assert combined() is True
    assert calls == ["first", "second"]


def test_metrics_source_requires_callable_feed_members() -> None:
    assert _metrics_source_for(None) is None
    assert _metrics_source_for(RecordingSink("plain")) is None
    assert _metrics_source_for(NonCallableMetricsSink()) is None

    feed = MetricsFeedSink()
    assert _metrics_source_for(feed) is feed


def _profile() -> RobotProfile:
    return RobotProfile(
        name="tiny",
        joint_sets={"body": JOINTS},
        default_joint_pos={"shoulder": 0.1, "elbow": -0.2},
        assets=AssetRef(mjcf=str(TINY_ARM)),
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
    sink: SinkSpec | None = None,
    sinks: tuple[CollectSinkSpec | SinkSpec, ...] | None = None,
) -> Run:
    return Run(
        world=World.base(mjcf=_floor_world(tmp_path)),
        robot=_profile(),
        backend="mujoco",
        observations={"robot": ["tiny"]},
        action_spec=ACTION_SPEC,
        policies=POLICIES,
        steps=1,
        inspect=True,
        sink=sink,
        sinks=sinks,
        discover_runtime=False,
    )


def _primary_sink(instance) -> object:
    """Strip the unchanged timeline/bridge tail to reach the primary composition."""
    outer = instance.sink
    assert isinstance(outer, FanOutSink)
    timeline_chain = outer.sinks[0]
    assert isinstance(timeline_chain, FanOutSink)
    return timeline_chain.sinks[0]


def test_build_defaults_to_one_collect_sink_and_stamps_run_identity(
    tmp_path: Path,
) -> None:
    """An absent selection keeps the built-in collect sink and the identity."""
    run = _run(tmp_path)
    try:
        instance = run.build(inspect=True)
        collect = _primary_sink(instance)
        assert isinstance(collect, CollectSink)
        assert not hasattr(collect, "env")
        assert instance.stop_when() is False
        assert instance.spec.sinks is None
        assert instance.spec.custom_sink is None
        assert getattr(instance.env, "run_identity", None) is not None
    finally:
        run.close()


def test_build_custom_sink_shorthand_is_the_sole_sink(tmp_path: Path) -> None:
    """A ``sink:`` shorthand replaces the default collect selection."""
    contexts = []
    custom_sink = StopPollingSink(True, label="custom")

    def factory(ctx):
        contexts.append(ctx)
        return custom_sink

    run = _run(
        tmp_path,
        sink=SinkSpec(factory=factory, options={"target_episodes": 2}),
    )
    try:
        instance = run.build(inspect=True)
        spec = run.spec
        assert len(contexts) == 1
        ctx = contexts[0]
        assert ctx.spec is spec
        assert ctx.options == {"target_episodes": 2}
        assert ctx.run_identity is not None
        assert ctx.run_identity is getattr(instance.env, "run_identity", None)

        assert _primary_sink(instance) is custom_sink
        assert instance.stop_when() is True
    finally:
        run.close()


def test_build_rejects_an_invalid_factory_before_constructing_the_env(tmp_path: Path) -> None:
    """The factory resolves before the missing world asset can reach env build."""
    run = Run(
        world=World.base(mjcf=tmp_path / "missing_world.xml"),
        robot=_profile(),
        backend="mujoco",
        observations={"robot": ["tiny"]},
        action_spec=ACTION_SPEC,
        policies=POLICIES,
        steps=1,
        inspect=True,
        sink="no_such_unigym_sink_factory:make",
        discover_runtime=False,
    )
    try:
        with pytest.raises(ConfigError, match="sink.factory.*could not be imported"):
            run.build(inspect=True)
    finally:
        run.close()


def test_build_explicit_collect_selection_builds_the_builtin_collect_sink(
    tmp_path: Path,
) -> None:
    """``sinks=[CollectSinkSpec()]`` resolves through the build-owned collect."""
    run = _run(tmp_path, sinks=(CollectSinkSpec(),))
    try:
        instance = run.build(inspect=True)
        primary = _primary_sink(instance)
        assert isinstance(primary, CollectSink)
        assert not hasattr(primary, "env")
        assert instance.stop_when() is False
        assert getattr(instance.env, "run_identity", None) is not None
    finally:
        run.close()


def test_build_explicit_custom_selection_uses_the_factory(tmp_path: Path) -> None:
    contexts = []
    custom_sink = StopPollingSink(True, label="custom")

    def factory(ctx):
        contexts.append(ctx)
        return custom_sink

    run = _run(
        tmp_path,
        sinks=(SinkSpec(factory=factory, options={"target_episodes": 2}),),
    )
    try:
        instance = run.build(inspect=True)
        assert len(contexts) == 1
        ctx = contexts[0]
        assert ctx.options == {"target_episodes": 2}
        assert ctx.run_identity is not None
        assert ctx.run_identity is getattr(instance.env, "run_identity", None)
        assert _primary_sink(instance) is custom_sink
        assert instance.stop_when() is True
    finally:
        run.close()


def _run_zero_actions(run: Run) -> dict:
    """Run one tiny-arm rollout and return the sink summary dict."""

    def zero_actions(_t: int) -> tuple[NamedAction, ...]:
        return (NamedAction.zeros(1, "tiny", JOINTS, "position"),)

    try:
        instance = run.build(inspect=True)
        runner = run.runner("sync")
        total = int(instance.spec.total_steps)
        t = 0
        while t < total and not instance.stop_when():
            runner.tick(actions_override=zero_actions(t))
            t += 1
        return runner.sink.on_run_end()
    finally:
        run.close()


def _find_collect_summary(summary: dict) -> dict | None:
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


def _stable_summary(summary: dict) -> dict:
    """Drop the wall-clock fields that differ between two identical rollouts."""
    unstable = {"created", "wall_time_s", "steps_per_sec", "env_steps_per_sec"}
    return {key: value for key, value in summary.items() if key not in unstable}


def test_default_collect_summary_matches_an_explicit_collect_selection(
    tmp_path: Path,
) -> None:
    """The absent-selection default and ``sinks=[CollectSinkSpec()]`` agree."""
    default_collect = _find_collect_summary(_run_zero_actions(_run(tmp_path)))
    selected_collect = _find_collect_summary(
        _run_zero_actions(_run(tmp_path, sinks=(CollectSinkSpec(),)))
    )

    assert default_collect is not None
    assert selected_collect is not None
    assert _stable_summary(selected_collect) == _stable_summary(default_collect)


def test_build_explicit_multi_selection_fans_out_in_declaration_order(
    tmp_path: Path,
) -> None:
    custom_sink = StopPollingSink(False, label="custom")

    def factory(ctx):
        del ctx
        return custom_sink

    run = _run(
        tmp_path,
        sinks=(
            CollectSinkSpec(),
            SinkSpec(factory=factory, name="bench"),
        ),
    )
    try:
        instance = run.build(inspect=True)
        primary = _primary_sink(instance)
        assert isinstance(primary, FanOutSink)
        assert len(primary.sinks) == 2
        assert isinstance(primary.sinks[0], CollectSink)
        assert primary.sinks[1] is custom_sink
        assert primary.on_run_end().keys() == {"collect", "bench"}
    finally:
        run.close()


def test_run_step_external_requires_actions_and_has_no_steps_loop(tmp_path: Path) -> None:
    """``Run.step`` drives the external env clock; ``Run.steps`` stays sync-only."""
    run = _run(tmp_path)
    try:
        run.runner("external")
        with pytest.raises(RuntimeError, match="actions"):
            run.step()
        result = run.step((NamedAction.zeros(1, "tiny", JOINTS, "position"),))
        assert result.t == 0
        assert result.terminated is None
        with pytest.raises(RuntimeError, match="Run.step"):
            next(run.steps())
    finally:
        run.close()
