"""Composition bindings for the one supported backend.

The neutral MuJoCo path composes ``MujocoBackend``/``NeutralEnv`` directly in
:mod:`unigym.env.backends`; it needs no backend env class or feature factories.
The dataclass remains the composition boundary's typed shape and is populated
with ``None`` faces for the retired surfaces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from unigym.capabilities.traits import CANONICAL_BACKENDS, ModelEditField

if TYPE_CHECKING:
    from unigym.query.facade import QueryBackend

__all__ = ["BACKEND_BINDINGS", "BackendBindings", "ModelEditProvider"]


@dataclass(frozen=True)
class ModelEditProvider:
    """A backend's model-edit writer declaration (engine import stays lazy)."""

    fields: frozenset[ModelEditField]
    loader: Callable[[], object] = field(repr=False)


@dataclass(frozen=True)
class BackendBindings:
    """The construction callables of one backend (all imports stay lazy)."""

    scene_engine: Callable[[], object] | None = None
    env_class: Callable[[], type] | None = None
    model_provider: Callable[[], Callable[[], Any]] | None = None
    model_edit_provider: ModelEditProvider | None = None
    query_backend: Callable[[], QueryBackend] | None = None
    model_handle: Callable[[], Callable[[object], object | None]] | None = None
    prop_backend: Callable[[], object] | None = None
    camera_backend: Callable[[], Callable[..., object]] | None = None
    director_ops: Callable[[], object] | None = None
    contact_backend: Callable[[], object] | None = None
    env_kwargs: Callable[[], Callable[..., dict[str, object]]] | None = None
    build_terrain: Callable[[], Callable[..., object]] | None = None
    build_events: Callable[[], Callable[..., object]] | None = None
    content_router: Callable[[], Callable[..., object]] | None = None
    scene_ops: Callable[[], object] | None = None
    kit_launcher: Callable[[], Callable[..., tuple[Any, Any]]] | None = None
    robot_realizer: Callable[[], Callable[..., object]] | None = None


BACKEND_BINDINGS: Mapping[str, BackendBindings] = MappingProxyType({"mujoco": BackendBindings()})

if tuple(BACKEND_BINDINGS) != CANONICAL_BACKENDS:
    raise RuntimeError(
        "backend bindings order does not match "
        "unigym.capabilities.CANONICAL_BACKENDS: "
        f"{tuple(BACKEND_BINDINGS)} != {CANONICAL_BACKENDS}"
    )
