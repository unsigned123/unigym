"""Bridge request parsing and runtime bridge construction.

The ``bridges`` mapping is the frozen ``--serve-*`` / ``--run-log`` request
built by the run spec.  This module owns its closed key set and the one
:class:`~unigym.runtime.bridge.Bridge` construction call; the run build only
orchestrates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from unigym._typing import JsonValue
from unigym.errors import ConfigError

if TYPE_CHECKING:
    from unigym.runtime.bridge import Bridge, MetricsSource
    from unigym.runtime.metrics import StepClock

__all__ = ["BridgeConfig", "build_bridge", "parse_bridge_config"]

_BRIDGE_KEYS = frozenset(
    {"serve_camera", "serve_frame_mb", "serve_state_dir", "run_log", "serve_pause"}
)


def _str(value: JsonValue) -> str | None:
    """Narrow a bridge scalar to a string (None when absent/other)."""
    return value if isinstance(value, str) else None


def _float(value: JsonValue, default: float) -> float:
    """Narrow a bridge scalar to a float (the default when absent/other)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    return float(value)


def _bool(value: JsonValue, default: bool) -> bool:
    """Narrow a bridge scalar to a bool (the default when absent/other)."""
    return value if isinstance(value, bool) else default


@dataclass(frozen=True)
class BridgeConfig:
    """The parsed bridge request (JSON-safe values only)."""

    camera: str | None = None
    frame_capacity: int = 4 * 1024 * 1024
    state_dir: str | None = None
    paused: bool = False
    log_path: str | None = None


def parse_bridge_config(
    section: Mapping[str, JsonValue],
    *,
    config_path: str,
) -> BridgeConfig:
    """Parse the ``bridges`` request into a :class:`BridgeConfig`.

    The key set is closed: only the CLI-derived bridge knobs are accepted.
    ``serve_frame_mb`` is converted to the byte capacity the bridge uses.
    """
    unknown = sorted(
        str(key) for key in section if not isinstance(key, str) or key not in _BRIDGE_KEYS
    )
    if unknown:
        raise ConfigError(
            f"{config_path}: bridges.{unknown[0]} is not supported "
            f"(allowed: {sorted(_BRIDGE_KEYS)})"
        )
    camera = _str(section.get("serve_camera"))
    if camera is not None:
        raise ConfigError(
            f"{config_path}: bridges.serve_camera is not supported: the "
            "neutral MuJoCo path serves no cameras | hint: remove "
            "--serve_camera / serve_camera"
        )
    frame_mb = _float(section.get("serve_frame_mb", 4.0), 4.0)
    return BridgeConfig(
        camera=None,
        frame_capacity=int(frame_mb * 1024 * 1024),
        state_dir=_str(section.get("serve_state_dir")),
        paused=_bool(section.get("serve_pause", False), False),
        log_path=_str(section.get("run_log")),
    )


def build_bridge(
    config: BridgeConfig,
    *,
    run_name: str,
    config_path: str,
    out_dir: str,
    observation_keys: Sequence[str],
    metrics_source: MetricsSource | None,
    env: StepClock | None,
    config_doc: Mapping[str, JsonValue] | None,
) -> Bridge:
    """Construct the one runtime bridge from the parsed request."""
    import os

    from unigym.runtime.bridge import Bridge, make_run_id

    return Bridge(
        make_run_id(run_name),
        camera=config.camera,
        frame_capacity=config.frame_capacity,
        config=os.path.abspath(config_path),
        out_dir=out_dir,
        state_dir=config.state_dir,
        observation_keys=observation_keys,
        paused=config.paused,
        log_path=config.log_path,
        config_doc=config_doc,
        metrics_source=metrics_source,
        env=env,
    )
