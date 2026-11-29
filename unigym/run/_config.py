"""Pure configuration helpers shared by the run authoring and build layers.

These helpers narrow raw JSON config values; they import only the standard
library and the shared JSON alias, so both :mod:`unigym.run._spec` and the
private build package can depend on them without an engine import.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from unigym._typing import JsonValue

_ISAACLAB_FAMILY_BACKENDS = frozenset({"isaaclab2", "isaaclab3_physx", "isaaclab3_newton"})


def _json_list(values: Iterable[JsonValue]) -> list[JsonValue]:
    """Materialize an iterable as a JSON list (the recursive alias's form)."""
    return list(values)


def _section(cfg: dict[str, JsonValue], key: str) -> dict[str, JsonValue]:
    """Return a nested config section, creating an empty mapping if absent."""
    value = cfg.get(key)
    if not isinstance(value, dict):
        value = {}
        cfg[key] = value
    return value


def _existing_section(
    cfg: dict[str, JsonValue],
    key: str,
) -> dict[str, JsonValue]:
    """Return a nested config section without creating it when absent."""
    value = cfg.get(key)
    return value if isinstance(value, dict) else {}


def _list_section(cfg: dict[str, JsonValue], key: str) -> list[JsonValue]:
    """Return a nested config list section, creating one if absent."""
    value = cfg.get(key)
    if not isinstance(value, list):
        value = []
        cfg[key] = value
    return value


def _config_int(value: JsonValue) -> int:
    """Narrow a config scalar to an int (bool/int/float/str only)."""
    if isinstance(value, bool) or isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"expected an integer config value, got {value!r}")


def _config_float(value: JsonValue) -> float:
    """Narrow a config scalar to a float (bool/int/float/str only)."""
    if isinstance(value, bool) or isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"expected a numeric config value, got {value!r}")


def _config_list(value: JsonValue) -> list[JsonValue] | None:
    """Narrow a config value to a list section (None when absent)."""
    return value if isinstance(value, list) else None


def _config_dict(value: JsonValue) -> dict[str, JsonValue] | None:
    """Narrow a config value to a mapping section (None when absent)."""
    return value if isinstance(value, dict) else None


def _config_str(value: JsonValue, default: str | None = None) -> str | None:
    """Narrow a config scalar to a string (default when absent/other)."""
    return value if isinstance(value, str) else default


def _config_bool(value: JsonValue, default: bool = False) -> bool:
    """Narrow a config scalar to a bool (default when absent/other)."""
    return value if isinstance(value, bool) else default


def _lighting_json(values: Mapping[str, float]) -> dict[str, JsonValue]:
    """Project a backend lighting default into the JSON config shape."""
    return {str(key): float(value) for key, value in values.items()}


def _policy_hz(policy_dt: float | None) -> float | None:
    """The wall render scheduler's clock (camera_contract §16).

    ``1 / policy_dt`` where ``policy_dt`` is the EFFECTIVE policy period
    (binding-declared or the adapter fallback); None when no positive period
    is declared (probe doubles).
    """
    dt = float(policy_dt or 0.0)
    return (1.0 / dt) if dt > 0 else None
