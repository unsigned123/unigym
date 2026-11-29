"""SyncRunner build configuration: output, replay and sink declarations.

The sync runner owns everything a run writes.  This module is the single
owner of the ``sink:`` / ``sinks:`` grammar, the ``output_root`` /
``output_dir`` / ``no_artifacts`` path knobs and the ``--replay*`` options,
plus the fail-fast rejection of output declarations an external run cannot
honour.  It reads raw config data and its CLI namespace; it never imports a
:class:`~unigym.run.spec.RunSpec` builder at runtime.

``SyncConfig`` is immutable build-boundary data.  It is not stored on
``SyncRunner``: the build consumes it, constructs the resources it names and
``Run`` drops it after a successful build.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from unigym._typing import JsonValue, is_json_list, is_json_object
from unigym.errors import ConfigError
from unigym.runner.sinks.declarations import (
    CollectSinkSpec,
    SinkDeclaration,
    SinkSpec,
    validate_sink_declarations,
)

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Mapping
    from types import SimpleNamespace

__all__ = [
    "SyncConfig",
    "SyncOutputSpec",
    "SyncReplaySpec",
    "parse_sync_config",
    "reject_external_outputs",
]


@dataclass(frozen=True)
class SyncOutputSpec:
    """Resolved output/artifacts wiring (lifecycle owns the final paths)."""

    out_dir: str | None = None
    artifacts_dir: str | None = None
    output_root: str = "data_out"
    artifacts: bool = True


@dataclass(frozen=True)
class SyncReplaySpec:
    """Trace replay options (toolkit B; docs/contracts/trace_contract.md §7)."""

    path: str | None = None
    mode: str = "action"
    key: str | None = None
    strict: bool = False
    freeze_rng: bool = False


@dataclass(frozen=True)
class SyncConfig:
    """The runner-owned output/replay/sink declaration set for one build."""

    output: SyncOutputSpec
    replay: SyncReplaySpec
    sinks: tuple[SinkDeclaration, ...] | None
    custom_sink: SinkSpec | None


def _parse_sink_section(sink_value: object, config_path: str) -> SinkSpec | None:
    """Normalize the optional top-level ``sink:`` declaration.

    The shape is closed: exactly ``factory`` (required) and ``options``
    (optional).  A custom sink is construction data at this boundary; the
    builder uses it as the sole sink when no explicit ``sinks:`` list is
    declared.
    """
    if sink_value is None:
        return None
    if not is_json_object(sink_value):
        raise ConfigError(f"{config_path}: sink must be a mapping with factory/options")
    for key in sink_value:
        if not isinstance(key, str):
            raise ConfigError(f"{config_path}: sink keys must be strings, got {key!r}")
    unknown = sorted(key for key in sink_value if key not in ("factory", "options"))
    if unknown:
        raise ConfigError(
            f"{config_path}: sink.{unknown[0]} is not supported (allowed: factory, options)"
        )
    if "factory" not in sink_value:
        raise ConfigError(
            f"{config_path}: sink.factory must be a non-empty 'module:callable' string"
        )
    factory = sink_value["factory"]
    if not isinstance(factory, str):
        raise ConfigError(
            f"{config_path}: sink.factory={factory!r} must be a non-empty "
            "'module:callable' string"
        )
    if not factory:
        raise ConfigError(
            f"{config_path}: sink.factory must be a non-empty 'module:callable' string"
        )
    options = sink_value.get("options", {})
    if not is_json_object(options):
        raise ConfigError(f"{config_path}: sink.options must be a string-keyed mapping")
    try:
        return SinkSpec(factory=factory, options=options)
    except ConfigError as exc:
        raise ConfigError(f"{config_path}: {exc}") from exc


def _parse_sink_entry(entry: object, index: int, config_path: str) -> SinkDeclaration:
    """Normalize one ``sinks[i]`` entry into inert declaration data.

    The shape is closed: exactly one of ``kind: collect`` (core built-in, no
    options) or ``factory: module:callable`` (custom).  ``name`` is optional
    per entry; :func:`validate_sink_declarations` enforces it for multi-sink
    runs.
    """
    where = f"{config_path}: sinks[{index}]"
    if not is_json_object(entry):
        raise ConfigError(f"{where} must be a mapping")
    for key in entry:
        if not isinstance(key, str):
            raise ConfigError(f"{where} keys must be strings, got {key!r}")

    has_kind = "kind" in entry
    has_factory = "factory" in entry
    if has_kind and has_factory:
        raise ConfigError(
            f"{where} declares both 'kind' and 'factory'; use exactly one "
            "(kind: collect or factory: module:callable)"
        )
    if not has_kind and not has_factory:
        raise ConfigError(f"{where} needs one of 'kind: collect' or 'factory: module:callable'")

    name_value = entry.get("name")
    if name_value is not None and (not isinstance(name_value, str) or not name_value):
        raise ConfigError(f"{where}.name must be a non-empty string")

    if has_kind:
        unknown = sorted(key for key in entry if key not in ("kind", "name"))
        if unknown:
            raise ConfigError(
                f"{where}.{unknown[0]} is not supported (allowed keys with kind: kind, name)"
            )
        kind = entry["kind"]
        if kind != "collect":
            raise ConfigError(
                f"{where}.kind={kind!r} is not supported (the only core built-in "
                "kind is 'collect')"
            )
        return CollectSinkSpec(kind="collect", name="collect" if name_value is None else name_value)

    unknown = sorted(key for key in entry if key not in ("factory", "options", "name"))
    if unknown:
        raise ConfigError(
            f"{where}.{unknown[0]} is not supported "
            "(allowed for a custom sink: factory, options, name)"
        )
    factory = entry["factory"]
    if not isinstance(factory, str):
        raise ConfigError(
            f"{where}.factory={factory!r} must be a non-empty 'module:callable' string"
        )
    options = entry.get("options", {})
    if not is_json_object(options):
        raise ConfigError(f"{where}.options must be a string-keyed mapping")
    try:
        return SinkSpec(factory=factory, options=options, name=name_value)
    except ConfigError as exc:
        raise ConfigError(f"{where}: {exc}") from exc


def _parse_sinks_section(value: object, config_path: str) -> tuple[SinkDeclaration, ...]:
    """Normalize the top-level ``sinks:`` list into ordered declarations."""
    if not is_json_list(value):
        raise ConfigError(
            f"{config_path}: sinks must be a list of entries "
            "(e.g. [{kind: collect}, {name: bench, factory: pkg.mod:make_sink}])"
        )
    if not value:
        raise ConfigError(f"{config_path}: sinks must declare at least one entry")
    declarations = tuple(
        _parse_sink_entry(entry, index, config_path) for index, entry in enumerate(value)
    )
    validate_sink_declarations(declarations, config_path)
    return declarations


def reject_external_outputs(
    *,
    runner_kind: str,
    sync: SyncConfig,
    direct: bool,
    bridges: Mapping[str, JsonValue],
    recorder: Mapping[str, JsonValue],
    config_path: str,
) -> None:
    """Fail fast when an external-only run is configured to create output.

    The external runner owns no sink, writer, logger, recorder, replay or
    bridge: its caller owns every output.  A config that asks for those faces
    would be a silent half-build, so the construction boundary rejects it
    instead.  Output path knobs are not an output stack: every build needs a
    resolved path for env scene-artifact resolution, so ``sync.output`` is
    accepted and unused by the external runner.
    """
    if runner_kind != "external":
        return

    if sync.sinks is not None or sync.custom_sink is not None or sync.replay.path is not None:
        raise ConfigError(
            f"{config_path}: runner='external' owns no output stack; remove the "
            "`sink:` / `sinks:` / `replay:` declaration | hint: the caller owns "
            "output for an external run, or construct the run with runner='sync'"
        )
    bridge_faces = [
        name
        for name in ("serve_camera", "serve_state_dir", "run_log", "serve_pause")
        if bridges.get(name)
    ]
    if direct or bridge_faces:
        requested = ", ".join((["direct"] if direct else []) + bridge_faces)
        raise ConfigError(
            f"{config_path}: runner='external' owns no bridge/director "
            f"(requested: {requested}); remove the bridge/director wiring | "
            "hint: use runner='sync' for the collect bridge"
        )
    if recorder.get("enabled"):
        raise ConfigError(
            f"{config_path}: runner='external' owns no recorder; remove "
            "`recorder.enabled` | hint: the caller records output for an "
            "external run, or construct the run with runner='sync'"
        )


def parse_sync_config(
    cfg: Mapping[str, JsonValue],
    args: Namespace | SimpleNamespace,
    *,
    run_name: str,
    runner_kind: str,
    direct: bool,
    bridges: Mapping[str, JsonValue],
    recorder: Mapping[str, JsonValue],
    config_path: str,
) -> SyncConfig:
    """Parse the runner-owned output/replay/sink declaration set.

    This is the only parser for ``sink:`` / ``sinks:``, ``output_root`` /
    ``output_dir`` / ``no_artifacts`` and ``--replay*``.  It fails fast before
    any engine object exists, including the external-only rejection.
    """
    if "sink" in cfg and "sinks" in cfg:
        raise ConfigError(
            f"{config_path}: declare either 'sink:' (one custom sink shorthand) or "
            "'sinks:' (an explicit list), not both"
        )
    custom_sink = _parse_sink_section(cfg.get("sink"), config_path)
    sinks = _parse_sinks_section(cfg.get("sinks"), config_path) if "sinks" in cfg else None

    output_root_value = cfg.get("output_root", "data_out")
    output_root = output_root_value if isinstance(output_root_value, str) else "data_out"
    requested_out = getattr(args, "output_dir", None)
    if requested_out is None:
        requested_out = os.path.join(output_root, run_name)
    output = SyncOutputSpec(
        out_dir=requested_out,
        artifacts_dir=None,
        output_root=output_root,
        artifacts=not bool(getattr(args, "no_artifacts", False)),
    )
    replay = SyncReplaySpec(
        path=getattr(args, "replay", None),
        mode=getattr(args, "replay_mode", "action"),
        key=getattr(args, "replay_key", None),
        strict=bool(getattr(args, "replay_strict", False)),
        freeze_rng=bool(getattr(args, "replay_freeze_rng", False)),
    )
    sync = SyncConfig(output=output, replay=replay, sinks=sinks, custom_sink=custom_sink)
    reject_external_outputs(
        runner_kind=runner_kind,
        sync=sync,
        direct=direct,
        bridges=bridges,
        recorder=recorder,
        config_path=config_path,
    )
    return sync
