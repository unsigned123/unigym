"""``recorder:`` section parsing.

The recorder binds an explicitly declared in-scene camera; this module owns
the closed config grammar.  The factory keeps the camera-ref/RGB validation.
"""

from __future__ import annotations

from dataclasses import dataclass

from unigym._typing import JsonValue

__all__ = ["RecorderConfig", "parse_recorder_config"]

_RECORDER_KEYS = frozenset({"enabled", "camera_ref", "record_env", "record_interval"})


@dataclass(frozen=True)
class RecorderConfig:
    """The parsed recorder request."""

    enabled: bool = False
    camera_ref: str | None = None
    record_env: int = 0
    record_interval: int = 1


def parse_recorder_config(
    section: JsonValue,
    *,
    config_path: str,
) -> RecorderConfig:
    """Parse the ``recorder:`` section into a :class:`RecorderConfig`.

    The key set is closed.  ``camera_ref`` presence and RGB capability are
    validated by :func:`unigym.recorder.build_recorder`, not here.
    """
    if section is None:
        return RecorderConfig()
    if not isinstance(section, dict):
        raise ValueError(f"{config_path}: recorder must be a mapping, got {type(section).__name__}")
    unknown = sorted(
        key for key in section if not isinstance(key, str) or key not in _RECORDER_KEYS
    )
    if unknown:
        raise ValueError(
            f"{config_path}: recorder.{unknown[0]} is not supported "
            f"(allowed: {sorted(_RECORDER_KEYS)})"
        )
    enabled = section.get("enabled", False)
    ref = section.get("camera_ref")
    record_env = section.get("record_env", 0)
    record_interval = section.get("record_interval", 1)
    return RecorderConfig(
        enabled=bool(enabled) if isinstance(enabled, bool) else False,
        camera_ref=ref if isinstance(ref, str) else None,
        record_env=int(record_env) if isinstance(record_env, int) else 0,
        record_interval=max(1, int(record_interval)) if isinstance(record_interval, int) else 1,
    )
