"""Canonical backend names for the one supported engine.

The retired multi-backend trait vocabulary (layout, camera, contact, director,
model-edit, query and native-handle traits) was removed with the NeutralEnv
cutover.  The neutral backend contract owns the capabilities an env actually
serves; this module only owns the canonical build spelling.

This module is **stdlib-only** and imports no backend module.
"""

from __future__ import annotations

__all__ = [
    "CANONICAL_BACKENDS",
    "build_name",
    "known_backends",
]

CANONICAL_BACKENDS: tuple[str, ...] = ("mujoco",)


def known_backends() -> list[str]:
    """Canonical backend names (registry order, no probing)."""
    return list(CANONICAL_BACKENDS)


def build_name(name: str) -> str:
    """Validate a canonical build spelling (no probing, no aliases).

    Only :data:`CANONICAL_BACKENDS` is accepted.  ``None``, ``""``,
    ``"isaaclab"``, ``"isaaclab3"`` and unknown spellings raise a teaching
    :class:`ValueError` listing the canonical names.
    """
    raw = "" if name is None else str(name).strip().lower()
    if raw in CANONICAL_BACKENDS:
        return raw
    raise ValueError(
        f"unknown env backend {name!r}; available backends: "
        f"{', '.join(CANONICAL_BACKENDS)} "
        f"(canonical names only; 'isaaclab'/'isaaclab3' aliases were removed)"
    )
