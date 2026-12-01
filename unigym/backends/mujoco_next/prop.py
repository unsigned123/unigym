"""Backend-local prop descriptor.

``MujocoProp`` holds the compiled body/joint/actuator inventory and addresses of
one static or dynamic file-asset prop subtree.  It never holds an ``MjData`` or
reads/writes physics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from unigym._typing import JsonValue
from unigym.backend_contract import (
    BackendInvariantError,
    BackendProp,
    PropDescription,
    PropKind,
)

from ._index import (
    _from_joint_vector,
    _require_addresses,
    _require_id_map,
    _require_names,
    _resolve_joint_indices,
    _to_joint_vector,
)
from .native_actuator import MujocoNativeActuatorConfig, _require_native_actuators

__all__ = ["MujocoProp"]

_PROP_KINDS: tuple[PropKind, ...] = (
    "rigid",
    "sphere",
    "articulation",
    "free_articulation",
    "usd",
)


class MujocoProp(BackendProp):
    """Descriptor for one file-backed static or dynamic prop subtree."""

    def __init__(
        self,
        *,
        name: str,
        kind: PropKind,
        is_free: bool,
        body_names: Sequence[str],
        joint_names: Sequence[str],
        actuator_names: Sequence[str],
        root_body: str,
        root_body_id: int,
        free_joint_id: int | None,
        joint_qpos_addr: NDArray[np.int64],
        joint_dof_addr: NDArray[np.int64],
        body_ids: Mapping[str, int],
        site_ids: Mapping[str, int],
        site_names: Sequence[str] = (),
        geom_names: Sequence[str] = (),
        camera_names: Sequence[str] = (),
        native_actuators: Mapping[str, MujocoNativeActuatorConfig] | None = None,
        latch: Mapping[str, JsonValue] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"prop name must be non-empty, got {name!r}")
        if kind not in _PROP_KINDS:
            raise BackendInvariantError(f"prop kind must be one of {_PROP_KINDS!r}, got {kind!r}")
        if type(is_free) is not bool:
            raise BackendInvariantError(f"prop is_free must be bool, got {type(is_free).__name__}")
        self._name = name
        self._kind: PropKind = kind
        self._is_free = is_free
        self._body_names = _require_names(body_names, field="body_names")
        self._joint_names = _require_names(joint_names, field="joint_names", allow_empty=True)
        self._actuator_names = _require_names(
            actuator_names, field="actuator_names", allow_empty=True
        )
        self._site_names = _require_names(site_names, field="site_names", allow_empty=True)
        self._site_ids = _require_id_map(
            site_ids,
            names=self._site_names,
            field=f"prop {name!r} site_ids",
        )
        self._geom_names = _require_names(geom_names, field="geom_names", allow_empty=True)
        self._camera_names = _require_names(camera_names, field="camera_names", allow_empty=True)
        self._native_actuators = _require_native_actuators(
            native_actuators, joint_names=self._joint_names
        )
        if latch is not None and not isinstance(latch, Mapping):
            raise BackendInvariantError(
                f"prop latch must be a mapping or None, got {type(latch).__name__}"
            )
        self._latch = None if latch is None else MappingProxyType(dict(latch))
        if not isinstance(root_body, str) or not root_body:
            raise BackendInvariantError(f"prop root_body must be non-empty, got {root_body!r}")
        if isinstance(root_body_id, bool) or not isinstance(root_body_id, int):
            raise BackendInvariantError(
                f"prop root_body_id must be an int, got {type(root_body_id).__name__}"
            )
        if free_joint_id is not None and (
            isinstance(free_joint_id, bool) or not isinstance(free_joint_id, int)
        ):
            raise BackendInvariantError(
                f"prop free_joint_id must be an int or None, got {free_joint_id!r}"
            )
        if is_free != (free_joint_id is not None):
            raise BackendInvariantError(
                f"prop {name!r} is_free={is_free!r} disagrees with free_joint_id="
                f"{free_joint_id!r}"
            )
        joint_count = len(self._joint_names)
        self._joint_qpos_addr = _require_addresses(
            joint_qpos_addr, field="joint_qpos_addr", length=joint_count
        )
        self._joint_dof_addr = _require_addresses(
            joint_dof_addr, field="joint_dof_addr", length=joint_count
        )
        self._body_ids = MappingProxyType(dict(body_ids))
        if root_body not in self._body_ids:
            raise BackendInvariantError(
                f"prop {name!r} body_ids is missing its root body {root_body!r}"
            )
        self._root_body = root_body
        self._root_body_id = root_body_id
        self._free_joint_id = free_joint_id
        self._joint_index = {joint: index for index, joint in enumerate(self._joint_names)}

    @property
    def name(self) -> str:
        """The prop name."""
        return self._name

    @property
    def kind(self) -> PropKind:
        """The neutral prop kind."""
        return self._kind

    @property
    def is_free(self) -> bool:
        """Whether the prop has a free root joint."""
        return self._is_free

    @property
    def body_names(self) -> tuple[str, ...]:
        """Body names in declared order."""
        return self._body_names

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Scalar joint names in declared order; empty for rigid props."""
        return self._joint_names

    @property
    def actuator_names(self) -> tuple[str, ...]:
        """Actuator names in declared order."""
        return self._actuator_names

    @property
    def native_actuators(self) -> Mapping[str, MujocoNativeActuatorConfig] | None:
        """Compiled native joint actuators, or ``None`` when the prop has none."""
        return self._native_actuators

    @property
    def latch(self) -> Mapping[str, JsonValue] | None:
        """Declared latch metadata, or ``None`` when the prop has no latch."""
        return self._latch

    @property
    def site_names(self) -> tuple[str, ...]:
        """Site names in declared order."""
        return self._site_names

    @property
    def site_ids(self) -> Mapping[str, int]:
        """Compiled site ids keyed by site name."""
        return self._site_ids

    @property
    def geom_names(self) -> tuple[str, ...]:
        """Geometry names in declared order."""
        return self._geom_names

    @property
    def camera_names(self) -> tuple[str, ...]:
        """Camera names in declared order."""
        return self._camera_names

    @property
    def root_body(self) -> str:
        """The compiled root body name."""
        return self._root_body

    @property
    def root_body_id(self) -> int:
        """The compiled root body id."""
        return self._root_body_id

    @property
    def free_joint_id(self) -> int | None:
        """The compiled free-joint id, or ``None`` for a fixed prop."""
        return self._free_joint_id

    @property
    def body_ids(self) -> Mapping[str, int]:
        """Compiled body ids keyed by body name."""
        return self._body_ids

    @property
    def joint_qpos_addr(self) -> NDArray[np.int64]:
        """Compiled ``qpos`` addresses in declared joint order."""
        return np.array(self._joint_qpos_addr, dtype=np.int64, copy=True)

    @property
    def joint_dof_addr(self) -> NDArray[np.int64]:
        """Compiled ``dof`` addresses in declared joint order."""
        return np.array(self._joint_dof_addr, dtype=np.int64, copy=True)

    def resolve_joint_indices(self, names: Sequence[str]) -> NDArray[np.int64]:
        """Return indices into ``joint_names`` for the requested names."""
        return _resolve_joint_indices(names, self._joint_names, self._joint_index)

    def to_joint_vector(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        """Fill a declared-order vector from a name-to-value mapping."""
        return _to_joint_vector(values, self._joint_names, self._joint_index)

    def from_joint_vector(self, vector: NDArray[np.float64]) -> dict[str, float]:
        """Return the name-to-value mapping for a declared-order vector."""
        return _from_joint_vector(vector, self._joint_names)

    def describe(self) -> PropDescription:
        """Return the frozen neutral prop description."""
        return PropDescription(
            name=self._name,
            kind=self._kind,
            is_free=self._is_free,
            body_names=self._body_names,
            joint_names=self._joint_names,
            actuator_names=self._actuator_names,
        )
