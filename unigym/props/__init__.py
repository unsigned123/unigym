"""Neutral prop declarations.

``PropConfig`` is the authoring declaration consumed by the MuJoCo scene
builder and programmatic world primitives.  There is no runtime prop manager
in the N1 neutral surface.
"""

from __future__ import annotations

from .base import (
    PropConfig,
    PropPlacement,
    quat_rotate,
    quat_rotate_inverse,
    validate_prop_type,
)

# provider registration side effect (the closed template registry fills
# here; templates never imports providers, so the arrow is one-way)
from . import providers  # noqa: F401

__all__ = [
    "PropConfig",
    "PropPlacement",
    "quat_rotate",
    "quat_rotate_inverse",
    "validate_prop_type",
]
