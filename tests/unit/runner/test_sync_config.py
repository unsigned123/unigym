"""The runner-owned sync output/replay/sink config parser."""

from __future__ import annotations

from argparse import Namespace

import pytest

from unigym._typing import JsonValue
from unigym.errors import ConfigError
from unigym.runner.sinks import CollectSinkSpec, SinkSpec
from unigym.runner.sync_config import (
    SyncConfig,
    SyncOutputSpec,
    SyncReplaySpec,
    parse_sync_config,
)


def _cfg(**overrides: JsonValue) -> dict[str, JsonValue]:
    cfg: dict[str, JsonValue] = {"run_name": "r"}
    cfg.update(overrides)
    return cfg


def _args(**overrides: JsonValue) -> Namespace:
    values: dict[str, JsonValue] = {"config": "run.yaml"}
    values.update(overrides)
    return Namespace(**values)


def _parse(
    cfg: dict[str, JsonValue],
    *,
    args: Namespace | None = None,
    run_name: str = "r",
    runner_kind: str = "sync",
    direct: bool = False,
    bridges: dict[str, JsonValue] | None = None,
    recorder: dict[str, JsonValue] | None = None,
) -> SyncConfig:
    return parse_sync_config(
        cfg,
        _args() if args is None else args,
        run_name=run_name,
        runner_kind=runner_kind,
        direct=direct,
        bridges={} if bridges is None else bridges,
        recorder={} if recorder is None else recorder,
        config_path="run.yaml",
    )


def test_absent_sink_sections_leave_the_default_collect_selection() -> None:
    sync = _parse(_cfg())

    assert sync.sinks is None
    assert sync.custom_sink is None


def test_config_sinks_parse_to_an_ordered_tuple_of_declarations() -> None:
    sync = _parse(
        _cfg(
            sinks=[
                {"kind": "collect"},
                {
                    "name": "bench",
                    "factory": "acme.sinks:make_sink",
                    "options": {"target_episodes": 2},
                },
            ]
        )
    )

    assert isinstance(sync.sinks, tuple)
    assert isinstance(sync.sinks[0], CollectSinkSpec)
    assert (sync.sinks[0].kind, sync.sinks[0].name) == ("collect", "collect")
    assert isinstance(sync.sinks[1], SinkSpec)
    assert sync.sinks[1].name == "bench"
    assert sync.sinks[1].options == {"target_episodes": 2}
    assert sync.custom_sink is None


def test_single_custom_entry_may_omit_its_name() -> None:
    sync = _parse(_cfg(sinks=[{"factory": "acme.sinks:make_sink"}]))

    assert sync.sinks is not None
    assert len(sync.sinks) == 1
    assert isinstance(sync.sinks[0], SinkSpec)
    assert sync.sinks[0].name is None


def test_collect_entry_name_can_be_overridden() -> None:
    sync = _parse(_cfg(sinks=[{"kind": "collect", "name": "recorded"}]))

    assert sync.sinks is not None
    assert sync.sinks[0] == CollectSinkSpec(name="recorded")


def test_sink_shorthand_populates_the_custom_sink_slot() -> None:
    sync = _parse(_cfg(sink={"factory": "acme.sinks:make_sink"}))

    assert sync.sinks is None
    assert sync.custom_sink is not None
    assert sync.custom_sink.factory == "acme.sinks:make_sink"


@pytest.mark.parametrize(
    "sink",
    [{"factory": "acme.sinks:make_sink"}, None],
    ids=["mapping", "null"],
)
def test_declaring_both_sink_and_sinks_is_an_error(sink: JsonValue) -> None:
    with pytest.raises(ConfigError, match="not both"):
        _parse(_cfg(sink=sink, sinks=[{"kind": "collect"}]))


def test_only_one_builtin_collect_entry_is_allowed() -> None:
    with pytest.raises(ConfigError, match="only one collect entry is allowed"):
        _parse(
            _cfg(
                sinks=[
                    {"kind": "collect", "name": "first"},
                    {"kind": "collect", "name": "second"},
                ]
            )
        )


@pytest.mark.parametrize(
    ("sinks", "match"),
    [
        (None, "sinks must be a list"),
        ({}, "sinks must be a list"),
        ([], "at least one entry"),
        ([{"kind": "benchmark"}], "only core built-in kind"),
        (
            [{"kind": "collect", "factory": "acme.sinks:make_sink"}],
            "both 'kind' and 'factory'",
        ),
        ([{"name": "x"}], "needs one of"),
        ([{"factory": "acme.sinks:make_sink", "extra": 1}], r"\.extra is not supported"),
        ([{"kind": "collect", "options": {}}], r"\.options is not supported"),
        ([{"kind": "collect", "name": ""}], "name must be a non-empty string"),
        ([{"factory": "bad-path", "name": "x"}], "module:callable"),
        (
            [{"factory": "acme.sinks:make_sink", "options": [1]}],
            "options must be a string-keyed mapping",
        ),
        (
            [{"factory": "acme.sinks:make_sink", "options": {1: "x"}}],
            "options must be a string-keyed mapping",
        ),
        (["not-a-mapping"], "must be a mapping"),
    ],
    ids=[
        "null",
        "not-a-list",
        "empty",
        "unknown-kind",
        "kind-and-factory",
        "no-selector",
        "unknown-key",
        "collect-options",
        "empty-name",
        "bad-factory",
        "options-not-mapping",
        "options-non-string-key",
        "entry-not-mapping",
    ],
)
def test_invalid_sinks_fail_fast(sinks: JsonValue, match: str) -> None:
    with pytest.raises(ConfigError, match=match) as info:
        _parse(_cfg(sinks=sinks))

    assert "run.yaml" in str(info.value)


def test_multi_entry_requires_every_name() -> None:
    with pytest.raises(ConfigError, match="needs an explicit name") as info:
        _parse(
            _cfg(
                sinks=[
                    {"kind": "collect"},
                    {"factory": "acme.sinks:make_sink"},
                ]
            )
        )

    assert "run.yaml" in str(info.value)


def test_multi_entry_requires_unique_names() -> None:
    with pytest.raises(ConfigError, match="share the name 'collect'") as info:
        _parse(
            _cfg(
                sinks=[
                    {"kind": "collect"},
                    {"name": "collect", "factory": "acme.sinks:make_sink"},
                ]
            )
        )

    assert "run.yaml" in str(info.value)


@pytest.mark.parametrize(
    ("sink", "match"),
    [
        ("not-a-mapping", "sink must be a mapping with factory/options"),
        ({"factory": "acme.sinks:make_sink", "extra": 1}, r"sink\.extra is not supported"),
        ({}, r"sink\.factory must be a non-empty"),
        ({"factory": ""}, r"sink\.factory must be a non-empty"),
        ({"factory": 5}, r"sink\.factory=5 must be a non-empty"),
        ({"factory": "bad-path"}, r"must be 'module:callable'"),
        ({"factory": "a:b:c"}, r"must be 'module:callable'"),
        (
            {"factory": "acme.sinks:make_sink", "options": [1]},
            r"sink\.options must be a string-keyed mapping",
        ),
        (
            {"factory": "acme.sinks:make_sink", "options": {1: "x"}},
            r"sink\.options must be a string-keyed mapping",
        ),
    ],
    ids=[
        "not-a-mapping",
        "unknown-key",
        "factory-missing",
        "factory-empty",
        "factory-non-string",
        "factory-no-colon",
        "factory-two-colons",
        "options-not-a-mapping",
        "options-non-string-key",
    ],
)
def test_invalid_sink_shorthand_fails_fast(sink: JsonValue, match: str) -> None:
    """Every config-shape error names the sink field and the accepted form."""
    with pytest.raises(ConfigError, match=match) as info:
        _parse(_cfg(sink=sink))

    assert "run.yaml" in str(info.value)


def test_config_sink_keys_must_be_strings() -> None:
    """Mixed key types fail with a path-bearing ConfigError, not a raw TypeError."""
    cfg = _cfg()
    cfg["sink"] = {"factory": "acme.sinks:make_sink", 1: "x"}

    with pytest.raises(ConfigError, match="sink keys must be strings") as info:
        _parse(cfg)

    assert "run.yaml" in str(info.value)


def test_output_root_and_run_name_resolve_the_default_out_dir() -> None:
    sync = _parse(_cfg(output_root="runs"), run_name="alpha")

    assert sync.output == SyncOutputSpec(out_dir="runs/alpha", output_root="runs")


def test_output_dir_and_no_artifacts_override_the_output_spec() -> None:
    sync = _parse(_cfg(), args=_args(output_dir="chosen", no_artifacts=True))

    assert sync.output.out_dir == "chosen"
    assert sync.output.artifacts is False


def test_replay_flags_parse_into_the_replay_spec() -> None:
    sync = _parse(
        _cfg(),
        args=_args(
            replay="trace.jsonl",
            replay_mode="state",
            replay_key="obs",
            replay_strict=True,
            replay_freeze_rng=True,
        ),
    )

    assert sync.replay == SyncReplaySpec(
        path="trace.jsonl",
        mode="state",
        key="obs",
        strict=True,
        freeze_rng=True,
    )


def test_external_runner_rejects_sink_and_sinks() -> None:
    with pytest.raises(ConfigError, match="owns no output stack"):
        _parse(_cfg(sink={"factory": "acme.sinks:make_sink"}), runner_kind="external")
    with pytest.raises(ConfigError, match="owns no output stack"):
        _parse(_cfg(sinks=[{"kind": "collect"}]), runner_kind="external")


def test_external_runner_rejects_replay() -> None:
    with pytest.raises(ConfigError, match="replay:"):
        _parse(_cfg(), args=_args(replay="trace.jsonl"), runner_kind="external")


def test_external_runner_accepts_an_output_path_without_creating_a_stack() -> None:
    sync = _parse(
        _cfg(),
        args=_args(output_dir="chosen", no_artifacts=True),
        runner_kind="external",
    )

    assert sync.output.out_dir == "chosen"
    assert sync.output.artifacts is False
    assert sync.sinks is None
    assert sync.custom_sink is None
    assert sync.replay.path is None
