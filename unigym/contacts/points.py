"""Neutral ragged contact-point container and shared contact resolution.

The engine contact read is per-env ragged: each env has its own contact count
``K_e``.  :class:`ContactPoints` is the neutral list-of-arrays container for one
env, and this module owns the two resolutions both the quantity primitive and
the runtime query need: a declared contact group's sensor/filter body ids and
the neutral whole-scene body/geom names.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from unigym.contacts.base import ContactGroupConfig
from unigym.contacts.inventory import ContactInventory, resolve_refs
from unigym.model import ModelSet
from unigym.query.errors import QueryCapabilityError, QueryReferenceError, QueryShapeError

__all__ = ["ContactPoints", "resolve_group", "resolve_scene_names"]


class _BodyNameRow(Protocol):
    """One compiled body name row."""

    @property
    def name(self) -> str:
        """The compiled body name (empty when unnamed)."""
        ...


class _GeomNameRow(Protocol):
    """One compiled geom name row."""

    @property
    def name(self) -> str:
        """The compiled geom name (empty when unnamed)."""
        ...


class _ContactNameModel(Protocol):
    """The compiled model name table the contact helpers read."""

    @property
    def nbody(self) -> int:
        """Compiled body count."""
        ...

    @property
    def ngeom(self) -> int:
        """Compiled geom count."""
        ...

    def body(self, index: int, /) -> _BodyNameRow:
        """Resolve one body row by compiled id."""
        ...

    def geom(self, index: int, /) -> _GeomNameRow:
        """Resolve one geom row by compiled id."""
        ...


class _ContactBackendFace(Protocol):
    """The contact backend's resolved inventory face."""

    @property
    def inventory(self) -> ContactInventory | None:
        """The resolved native contact inventory, or ``None`` before bind."""
        ...


class _ContactManagerFace(Protocol):
    """The contact manager surface the group resolver reads."""

    @property
    def specs(self) -> Sequence[ContactGroupConfig]:
        """Declared contact group specs in run order."""
        ...

    @property
    def backend(self) -> _ContactBackendFace:
        """The bound contact backend."""
        ...


@dataclass(frozen=True)
class ContactPoints:
    """One env's ragged contact points as detached float64 arrays.

    Field meanings and the force convention are the :class:`ContactPoint`
    contract: forces and the contact frame follow ``mj_contactForce`` and
    ``contact.frame``.  Points preserve the backend contact order.
    """

    env_id: int
    pos: np.ndarray
    normal: np.ndarray
    frame: np.ndarray
    separation: np.ndarray
    normal_force: np.ndarray
    friction: np.ndarray
    contact_id: np.ndarray
    body1: tuple[str, ...]
    body2: tuple[str, ...]
    geom1: tuple[str | None, ...]
    geom2: tuple[str | None, ...]

    def __post_init__(self) -> None:
        """Validate the ragged shapes and store detached CPU copies."""
        env_id = int(self.env_id)
        if env_id < 0:
            raise ValueError(f"ContactPoints.env_id must be >= 0, got {env_id}")
        pos = _matrix("pos", self.pos, 3)
        count = pos.shape[0]
        normal = _matrix("normal", self.normal, 3, count)
        frame = _cube("frame", self.frame, count)
        separation = _vector("separation", self.separation, count)
        normal_force = _vector("normal_force", self.normal_force, count)
        friction = _matrix("friction", self.friction, 3, count)
        contact_id = _contact_ids("contact_id", self.contact_id, count)
        body1 = _required_names("body1", self.body1, count)
        body2 = _required_names("body2", self.body2, count)
        geom1 = _optional_names("geom1", self.geom1, count)
        geom2 = _optional_names("geom2", self.geom2, count)
        object.__setattr__(self, "env_id", env_id)
        object.__setattr__(self, "pos", pos)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "frame", frame)
        object.__setattr__(self, "separation", separation)
        object.__setattr__(self, "normal_force", normal_force)
        object.__setattr__(self, "friction", friction)
        object.__setattr__(self, "contact_id", contact_id)
        object.__setattr__(self, "body1", body1)
        object.__setattr__(self, "body2", body2)
        object.__setattr__(self, "geom1", geom1)
        object.__setattr__(self, "geom2", geom2)


def _float_copy(name: str, value: Sequence[float] | np.ndarray) -> np.ndarray:
    array = np.array(value, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"ContactPoints.{name} must be finite")
    return np.ascontiguousarray(array)


def _matrix(
    name: str,
    value: Sequence[float] | np.ndarray,
    width: int,
    rows: int | None = None,
) -> np.ndarray:
    array = _float_copy(name, value)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"ContactPoints.{name} must have shape (K, {width}), got {array.shape}")
    if rows is not None and array.shape[0] != rows:
        raise ValueError(f"ContactPoints.{name} must have {rows} rows, got {array.shape[0]}")
    return array


def _vector(name: str, value: Sequence[float] | np.ndarray, rows: int) -> np.ndarray:
    array = _float_copy(name, value)
    if array.shape != (rows,):
        raise ValueError(f"ContactPoints.{name} must have shape ({rows},), got {array.shape}")
    return array


def _cube(name: str, value: Sequence[float] | np.ndarray, rows: int) -> np.ndarray:
    array = _float_copy(name, value)
    if array.shape != (rows, 3, 3):
        raise ValueError(f"ContactPoints.{name} must have shape ({rows}, 3, 3), got {array.shape}")
    return array


def _contact_ids(name: str, value: Sequence[int] | np.ndarray, rows: int) -> np.ndarray:
    array = np.array(value, dtype=np.int64, copy=True)
    if array.shape != (rows,):
        raise ValueError(f"ContactPoints.{name} must have shape ({rows},), got {array.shape}")
    if (array < 0).any():
        raise ValueError(f"ContactPoints.{name} must be non-negative")
    return array


def _required_names(name: str, value: Sequence[str], rows: int) -> tuple[str, ...]:
    items = tuple(value)
    if len(items) != rows:
        raise ValueError(f"ContactPoints.{name} must have {rows} entries, got {len(items)}")
    for item in items:
        if not isinstance(item, str) or not item:
            raise ValueError(f"ContactPoints.{name} entries must be non-empty names")
    return items


def _optional_names(name: str, value: Sequence[str | None], rows: int) -> tuple[str | None, ...]:
    items = tuple(value)
    if len(items) != rows:
        raise ValueError(f"ContactPoints.{name} must have {rows} entries, got {len(items)}")
    for item in items:
        if item is not None and (not isinstance(item, str) or not item):
            raise ValueError(f"ContactPoints.{name} entries must be names or None")
    return items


def resolve_scene_names(
    model_set: ModelSet,
    model: _ContactNameModel,
) -> tuple[dict[int, str], dict[int, str]]:
    """Return ``(body id -> name, geom id -> name)`` for the whole scene.

    The merged IR is the neutral whole-scene name source.  A run without a
    lossless merge falls back to the union of its articulation IRs; bodies and
    geoms outside every articulation (world, props, supports) keep their
    compiled names, which is the neutral vocabulary for scene-owned geometry.
    """
    if model_set.merged is not None:
        irs = (model_set.merged,)
    else:
        irs = tuple(model_set.articulations.values())
    body_names: dict[int, str] = {}
    geom_names: dict[int, str] = {}
    for ir in irs:
        for body in ir.bodies:
            if body.body_id is not None:
                body_names.setdefault(int(body.body_id), body.name)
        for geom in ir.geoms:
            if geom.geom_id is not None:
                geom_names.setdefault(int(geom.geom_id), geom.name)
    for body_id in range(model.nbody):
        if body_id not in body_names:
            name = str(model.body(body_id).name)
            body_names[body_id] = name or f"<unnamed:body:{body_id}>"
    for geom_id in range(model.ngeom):
        if geom_id not in geom_names:
            name = str(model.geom(geom_id).name)
            if name:
                geom_names[geom_id] = name
    return body_names, geom_names


def resolve_group(
    manager: _ContactManagerFace | None,
    model: _ContactNameModel,
    group: str,
    *,
    backend: str,
) -> tuple[ContactGroupConfig, tuple[int, ...], tuple[int, ...]]:
    """Resolve one declared group to ``(spec, sensor body ids, filter body ids)``."""
    if not isinstance(group, str) or not group:
        raise QueryShapeError("group", "a non-empty group name", repr(group))
    if manager is None:
        raise QueryCapabilityError(
            backend,
            "contacts.manifold",
            "unsupported",
            "the run declares no contacts: groups",
        )
    available = [spec.name for spec in manager.specs]
    spec = next((entry for entry in manager.specs if entry.name == group), None)
    if spec is None:
        raise QueryReferenceError("contacts.manifold", group, available)
    inventory = getattr(manager.backend, "inventory", None)
    if inventory is None:
        raise QueryCapabilityError(
            backend,
            "contacts.manifold",
            "unsupported",
            f"contact group {group!r} is not bound to the env",
        )
    sensors = resolve_refs(inventory, spec.sensor_refs, axis="sensor_refs", group=group)
    filters = resolve_refs(inventory, spec.filter_refs, axis="filter_refs", group=group)
    if not sensors:
        raise QueryCapabilityError(
            backend,
            "contacts.manifold",
            "unsupported",
            f"contact group {group!r} resolved no sensor bodies",
        )
    body_ids = {
        str(model.body(body_id).name): body_id
        for body_id in range(model.nbody)
        if model.body(body_id).name
    }
    sensor_ids = tuple(_native_body_id(body_ids, row.native) for row in sensors)
    filter_ids = tuple(_native_body_id(body_ids, row.native) for row in filters)
    return spec, sensor_ids, filter_ids


def _native_body_id(body_ids: dict[str, int], native: str) -> int:
    try:
        return body_ids[native]
    except KeyError:
        raise QueryReferenceError("contacts.manifold", native, body_ids) from None
