"""Actuator-source config validation owned by the actuation domain."""

from __future__ import annotations

from collections.abc import Mapping

from unigym._typing import JsonValue

__all__ = ["reject_removed_actuator_sources"]


def reject_removed_actuator_sources(cfg: Mapping[str, JsonValue]) -> None:
    """Reject the removed top-level actuator/gain config sources."""
    if "actuator" in cfg:
        raise ValueError(
            "run config declares the removed top-level `actuator:` override; "
            "declare explicit `ActuationGroup` records on each "
            "`articulations[].actuation` instead"
        )
    env_value = cfg.get("env")
    env_cfg = env_value if isinstance(env_value, dict) else {}
    params_value = env_cfg.get("params")
    params = params_value if isinstance(params_value, dict) else {}
    removed = sorted(
        key for key in ("actuators", "kp", "kd", "hand_kp", "hand_kd") if key in params
    )
    if removed:
        raise ValueError(
            f"env.params declares removed actuator/gain keys {removed}; declare "
            f"explicit `ActuationGroup` records on each "
            f"`articulations[].actuation` instead"
        )
