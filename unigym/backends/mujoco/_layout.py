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
from unigym.camera_contract import CameraConfig

from .camera import _CameraOwner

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


@dataclass(frozen=True, slots=True)
class _CameraPlan:
    """Names and authoring intrinsics of one injected declared camera."""

    name: str
    owner: _CameraOwner
    owner_name: str | None
    mount_body: str | None
    config: CameraConfig
