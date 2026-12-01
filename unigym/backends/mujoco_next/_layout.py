"""Private build-plan records shared by the builder and compiled scene.

The builder returns these names-only plans; the compiled scene resolves them
against a compiled model.  They are implementation details and are never
exported.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from unigym._typing import JsonValue
from unigym.backend_contract import PropKind

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _ArticulationPlan:
    """Names and declared bindings of one built articulation subtree."""

    name: str
    root_body: str
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    software_joint_names: tuple[str, ...]
    site_names: tuple[str, ...]
    geom_names: tuple[str, ...]
    camera_names: tuple[str, ...]
    base_body: str | None
    foot_bodies: tuple[str, ...] | None
    body_sets: Mapping[str, tuple[str, ...]] | None


@dataclass(frozen=True, slots=True)
class _PropPlan:
    """Names and optional runtime metadata of one built prop subtree."""

    name: str
    kind: PropKind
    is_free: bool
    root_body: str
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    site_names: tuple[str, ...]
    geom_names: tuple[str, ...]
    camera_names: tuple[str, ...]
    latch: Mapping[str, JsonValue] | None = None
