"""Effective environment lighting selection for a run.

A textured USD prop on IsaacLab without a scene fill light renders as a black
silhouette; the backend's declared default lighting fills that gap only when
the config declares no ``env.lighting`` and a USD prop is present.  An explicit
section always wins verbatim.
"""

from __future__ import annotations

from collections.abc import Mapping

from unigym._typing import JsonValue

__all__ = ["resolve_effective_lighting"]


def _lighting_json(values: Mapping[str, float]) -> dict[str, JsonValue]:
    """Project a backend lighting default into the JSON config shape."""
    return {str(key): float(value) for key, value in values.items()}


def resolve_effective_lighting(
    env_section: Mapping[str, JsonValue],
    *,
    default_lighting: Mapping[str, float] | None,
    has_usd_props: bool,
) -> JsonValue:
    """Return the run's effective ``env.lighting`` value.

    An explicit ``env.lighting`` always wins verbatim.  Otherwise the backend
    default applies only when a USD prop needs the fill light; without one the
    value stays ``None``.
    """
    declared = env_section.get("lighting")
    if declared is not None:
        return declared
    if default_lighting is not None and has_usd_props:
        print(
            "[collect] usd prop default lights: dome 600 + distant " "(override via env.lighting)",
            flush=True,
        )
        return _lighting_json(default_lighting)
    return None
