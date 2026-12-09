"""Sync build configuration: output paths and replay declarations.

The sync runner owns everything a run writes.  This module owns the
``output_root`` / ``output_dir`` path knobs, the ``--replay*`` options and the
fail-fast rejection of removed output declarations an external run cannot
honour.  It reads raw config data and its CLI namespace; it never imports a
:class:`~unigym.run.spec.RunConfig` builder at runtime.

``SyncConfig`` is immutable build-boundary data.  It is not stored on
the runner: the build consumes it, constructs the resources it names and
``Run`` drops it after a successful build.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from unigym._typing import JsonValue
from unigym.errors import ConfigError

if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Mapping
    from types import SimpleNamespace

__all__ = [
    "SyncConfig",
    "parse_sync_config",
    "reject_external_outputs",
]


@dataclass(frozen=True)
class SyncConfig:
    """The runner-owned output/replay declaration set for one build."""

    out_dir: str | None = None
    output_root: str = "data_out"
    replay_path: str | None = None
    replay_mode: str = "action"
    replay_key: str | None = None
    replay_strict: bool = False
    replay_freeze_rng: bool = False


def _reject_removed_sink_keys(cfg: Mapping[str, JsonValue], config_path: str) -> None:
    """Fail fast for the removed ``sink:`` / ``sinks:`` output grammar."""
    for key in ("sink", "sinks"):
        if key in cfg:
            raise ConfigError(
                f"{config_path}: top-level `{key}:` was removed; core always "
                "builds the built-in collect output component and no custom sink "
                f"selection exists | hint: delete the `{key}:` block; pack output "
                "components are not selectable through core config"
            )


def reject_external_outputs(
    *,
    runner_kind: str,
    sync: SyncConfig,
    bridges: Mapping[str, JsonValue],
    recorder: Mapping[str, JsonValue],
    config_path: str,
) -> None:
    """Fail fast when an external-only run is configured to create output.

    The external runner owns no writer, logger, replay or bridge: its caller
    owns every output.  A config that asks for those faces would be a silent
    half-build, so the construction boundary rejects it instead.  Output path
    knobs are not an output stack, so they are accepted and unused by the
    external runner.
    """
    if runner_kind != "external":
        return

    if sync.replay_path is not None:
        raise ConfigError(
            f"{config_path}: runner='external' owns no output stack; remove the "
            "`replay:` declaration | hint: the caller owns output for an external "
            "run, or construct the run with runner='sync'"
        )
    bridge_faces = [
        name
        for name in ("serve_camera", "serve_state_dir", "run_log", "serve_pause")
        if bridges.get(name)
    ]
    if bridge_faces:
        requested = ", ".join(bridge_faces)
        raise ConfigError(
            f"{config_path}: runner='external' owns no bridge "
            f"(requested: {requested}); remove the bridge wiring | "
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
    bridges: Mapping[str, JsonValue],
    recorder: Mapping[str, JsonValue],
    config_path: str,
) -> SyncConfig:
    """Parse the runner-owned output/replay declaration set.

    This is the only parser for ``output_root`` / ``output_dir`` and
    ``--replay*``.  It fails fast before any engine object exists, including the
    external-only rejection and the removed sink grammar.
    """
    _reject_removed_sink_keys(cfg, config_path)

    output_root_value = cfg.get("output_root", "data_out")
    output_root = output_root_value if isinstance(output_root_value, str) else "data_out"
    requested_out = getattr(args, "output_dir", None)
    if requested_out is None:
        requested_out = os.path.join(output_root, run_name)
    sync = SyncConfig(
        out_dir=requested_out,
        output_root=output_root,
        replay_path=getattr(args, "replay", None),
        replay_mode=getattr(args, "replay_mode", "action"),
        replay_key=getattr(args, "replay_key", None),
        replay_strict=bool(getattr(args, "replay_strict", False)),
        replay_freeze_rng=bool(getattr(args, "replay_freeze_rng", False)),
    )
    reject_external_outputs(
        runner_kind=runner_kind,
        sync=sync,
        bridges=bridges,
        recorder=recorder,
        config_path=config_path,
    )
    return sync
