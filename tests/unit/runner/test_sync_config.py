"""The runner-owned sync output/replay config parser."""

from __future__ import annotations

from argparse import Namespace

import pytest

from unigym._typing import JsonValue
from unigym.errors import ConfigError
from unigym.runner.sync_config import SyncConfig, parse_sync_config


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
    bridges: dict[str, JsonValue] | None = None,
    recorder: dict[str, JsonValue] | None = None,
) -> SyncConfig:
    return parse_sync_config(
        cfg,
        _args() if args is None else args,
        run_name=run_name,
        runner_kind=runner_kind,
        bridges={} if bridges is None else bridges,
        recorder={} if recorder is None else recorder,
        config_path="run.yaml",
    )


@pytest.mark.parametrize(
    "key",
    ["sink", "sinks"],
    ids=["sink", "sinks"],
)
def test_removed_sink_grammar_fails_fast_with_a_teaching_error(key: str) -> None:
    """The old sink selection has no alias; every runner kind rejects it."""
    cfg = _cfg(**{key: {"factory": "acme.sinks:make_sink"}})
    with pytest.raises(ConfigError, match=r"top-level `.*:` was removed") as info:
        _parse(cfg)
    assert "built-in collect output component" in str(info.value)
    assert "run.yaml" in str(info.value)


def test_removed_sink_grammar_is_rejected_before_the_external_rejection() -> None:
    """A removed sink key is a config-shape error, not an external-run error."""
    with pytest.raises(ConfigError, match=r"top-level `sinks:` was removed"):
        _parse(_cfg(sinks=[{"kind": "collect"}]), runner_kind="external")


def test_output_root_and_run_name_resolve_the_default_out_dir() -> None:
    sync = _parse(_cfg(output_root="runs"), run_name="alpha")

    assert sync.out_dir == "runs/alpha"
    assert sync.output_root == "runs"


def test_output_dir_overrides_the_output_fields() -> None:
    sync = _parse(_cfg(), args=_args(output_dir="chosen"))

    assert sync.out_dir == "chosen"


def test_replay_flags_parse_into_the_replay_fields() -> None:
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

    assert sync.replay_path == "trace.jsonl"
    assert sync.replay_mode == "state"
    assert sync.replay_key == "obs"
    assert sync.replay_strict is True
    assert sync.replay_freeze_rng is True


def test_external_runner_rejects_replay() -> None:
    with pytest.raises(ConfigError, match="replay:"):
        _parse(_cfg(), args=_args(replay="trace.jsonl"), runner_kind="external")


def test_external_runner_accepts_an_output_path_without_creating_a_stack() -> None:
    sync = _parse(
        _cfg(),
        args=_args(output_dir="chosen"),
        runner_kind="external",
    )

    assert sync.out_dir == "chosen"
    assert sync.replay_path is None
