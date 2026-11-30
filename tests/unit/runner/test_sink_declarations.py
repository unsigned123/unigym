"""Sink declaration data and resolved-factory contracts."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
from dataclasses import fields, replace

import pytest

from unigym._typing import JsonValue
from unigym.errors import ConfigError
from unigym.run.spec import build_spec
from unigym.runner.sinks import SinkContext, SinkFactory, SinkConfig
from unigym.runner.sinks.declarations import build_custom_sink, resolve_sink_factory
from unigym.sink import Sink
from unigym.values import ValueStore
from tests._support.fakes.external_sink import (
    DirectProviderSink,
    IncompleteRewindProvider,
    NamelessRewindProvider,
    NonCallableDrainSink,
    NonCallableRewindSink,
    NonCallableStopSink,
    PartialSink,
    ProviderSink,
    RecordingSink,
    RewindProvider,
)


def _cfg(**overrides: JsonValue) -> dict[str, JsonValue]:
    cfg: dict[str, JsonValue] = {
        "run_name": "r",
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
    }
    cfg.update(overrides)
    return cfg


def _args() -> Namespace:
    return Namespace(config="run.yaml", runner_kind="sync")


def _make_sink() -> object:
    """A never-called factory body; only the callable object matters here."""
    raise AssertionError("a sink factory must not be invoked at the spec boundary")


def test_sink_spec_accepts_import_paths_and_callables() -> None:
    """Both declaration forms are validated data, with no import or call."""
    by_path = SinkConfig(factory="acme.sinks:make_sink")
    by_callable = SinkConfig(factory=_make_sink)

    assert by_path.factory == "acme.sinks:make_sink"
    assert by_callable.factory is _make_sink
    assert SinkFactory == Callable[[SinkContext], Sink]


def test_sink_spec_copies_options_into_an_immutable_mapping() -> None:
    """Later mutation of the caller's mapping cannot change the run intent."""
    options: dict[str, JsonValue] = {"target_episodes": 3}
    spec = SinkConfig(factory=_make_sink, options=options)

    options["target_episodes"] = 99

    assert spec.options == {"target_episodes": 3}
    with pytest.raises(TypeError):
        spec.options["target_episodes"] = 1  # type: ignore[index]


def test_sink_context_carries_construction_metadata_and_the_publisher() -> None:
    """The context fields are exactly the accepted plan surface; values is write-only."""
    run_spec = build_spec(_cfg(), _args())
    options: dict[str, JsonValue] = {"report_name": "acme.json"}
    context = SinkContext(
        spec=run_spec,
        out_dir="data_out/r",
        num_envs=1,
        policy_dt=0.02,
        seed=0,
        action_groups=(),
        run_identity=None,
        options=options,
    )

    assert context.spec is run_spec
    assert (context.out_dir, context.num_envs) == ("data_out/r", 1)
    assert (context.policy_dt, context.seed, context.action_groups) == (0.02, 0, ())
    assert context.run_identity is None
    assert context.options is options
    assert context.values is None
    assert tuple(field.name for field in fields(SinkContext)) == (
        "spec",
        "out_dir",
        "num_envs",
        "policy_dt",
        "seed",
        "action_groups",
        "run_identity",
        "options",
        "values",
    )
    for live_field in ("env", "writer", "logger", "bridge"):
        assert not hasattr(context, live_field)

    store = ValueStore(num_envs=1, device="cpu")
    publisher = store.publisher("sink")
    assert replace(context, values=publisher).values is publisher


def test_resolve_sink_factory_returns_the_callable_unchanged() -> None:
    """An API-supplied callable is never imported or wrapped."""
    assert resolve_sink_factory(SinkConfig(factory=_make_sink), "run.yaml") is _make_sink


def test_resolve_sink_factory_imports_a_dotted_attribute() -> None:
    """A config path imports the target but does not call it."""
    factory = resolve_sink_factory(
        SinkConfig(factory="unigym.runner.sinks.declarations:SinkConfig"), "run.yaml"
    )
    nested = resolve_sink_factory(
        SinkConfig(factory="unigym.runner.sinks.declarations:SinkConfig.__init__"), "run.yaml"
    )

    assert factory is SinkConfig
    assert nested is SinkConfig.__init__


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        ("no_such_module_xyz:make_sink", "could not be imported"),
        ("unigym.runner.sinks.declarations:not_there", "has no attribute 'not_there'"),
        ("unigym.runner.sinks.declarations:__doc__", "is not callable"),
    ],
    ids=["import-failure", "missing-attribute", "not-callable"],
)
def test_resolve_sink_factory_reports_teaching_errors(factory: str, match: str) -> None:
    """Import/attribute/callable failures name the config path and value."""
    with pytest.raises(ConfigError, match=match) as info:
        resolve_sink_factory(SinkConfig(factory=factory), "run.yaml")

    assert "run.yaml" in str(info.value)
    assert factory in str(info.value)


def test_sink_spec_rejects_a_non_callable_non_string_factory() -> None:
    """The direct data boundary shares the config error vocabulary."""
    with pytest.raises(ConfigError, match="must be a non-empty"):
        SinkConfig(factory=5)  # type: ignore[arg-type]


def _context() -> SinkContext:
    spec = build_spec(_cfg(), _args())
    return SinkContext(
        spec=spec,
        out_dir="data_out/r",
        num_envs=1,
        policy_dt=0.02,
        seed=0,
        action_groups=(),
        run_identity=None,
        options={},
    )


def test_build_custom_sink_calls_the_factory_once_and_returns_its_sink() -> None:
    context = _context()
    sink = RecordingSink()
    calls: list[SinkContext] = []

    def factory(ctx: SinkContext) -> RecordingSink:
        calls.append(ctx)
        return sink

    assert build_custom_sink(factory, context) is sink
    assert calls == [context]


def test_build_custom_sink_reports_missing_required_callbacks() -> None:
    def factory(ctx: SinkContext) -> PartialSink:
        del ctx
        return PartialSink()

    with pytest.raises(TypeError, match="missing callbacks") as info:
        build_custom_sink(factory, _context())  # type: ignore[arg-type]

    message = str(info.value)
    assert "PartialSink" in message
    assert "on_episode_end" in message
    assert "on_step_end" in message
    assert "on_run_end" in message


@pytest.mark.parametrize(
    ("sink", "field"),
    [
        (NonCallableStopSink(), "stop_when"),
        (NonCallableRewindSink(), "on_rewind"),
        (NonCallableDrainSink(), "drain_terminations"),
    ],
    ids=["stop-when", "on-rewind", "drain-terminations"],
)
def test_build_custom_sink_requires_callable_optional_capabilities(sink, field) -> None:
    def factory(ctx: SinkContext) -> object:
        del ctx
        return sink

    with pytest.raises(TypeError, match=rf"{field} must be callable"):
        build_custom_sink(factory, _context())  # type: ignore[arg-type]


def test_build_custom_sink_accepts_a_valid_rewind_provider() -> None:
    sink = ProviderSink(RewindProvider())

    def factory(ctx: SinkContext) -> ProviderSink:
        del ctx
        return sink

    assert build_custom_sink(factory, _context()) is sink
    assert sink.supplier_calls == 0


def test_build_custom_sink_accepts_a_direct_rewind_provider_shape() -> None:
    sink = DirectProviderSink(RewindProvider())

    def factory(ctx: SinkContext) -> DirectProviderSink:
        del ctx
        return sink

    assert build_custom_sink(factory, _context()) is sink


@pytest.mark.parametrize(
    ("provider", "missing"),
    [
        (IncompleteRewindProvider(), "apply_rewind_state"),
        (NamelessRewindProvider(), "name"),
    ],
    ids=["missing-apply", "missing-name"],
)
def test_build_custom_sink_reports_an_invalid_rewind_provider(provider, missing) -> None:
    def factory(ctx: SinkContext) -> DirectProviderSink:
        del ctx
        return DirectProviderSink(provider)

    with pytest.raises(TypeError, match="rewind_provider is missing") as info:
        build_custom_sink(factory, _context())

    assert missing in str(info.value)
