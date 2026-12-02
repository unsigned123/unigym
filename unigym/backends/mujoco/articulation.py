"""Backend-local articulation descriptor.

``MujocoArticulation`` holds declared joint order, compiled addresses and the
native actuator map for one articulation subtree.  It never holds an ``MjData``
or reads/writes physics.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import BackendArticulation, BackendInvariantError

from ._index import (
    _from_joint_vector,
    _require_addresses,
    _require_id_map,
    _require_names,
    _require_vector,
    _resolve_joint_indices,
    _to_joint_vector,
)
from .native_actuator import MujocoNativeActuatorConfig, _require_native_actuators

__all__ = ["MujocoArticulation"]


class MujocoArticulation(BackendArticulation):
    """Declared-order descriptor for one articulation subtree."""

    def __init__(
        self,
        *,
        name: str,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        root_body: str | None,
        root_body_id: int,
        free_joint_id: int | None,
        default_joint_positions: NDArray[np.float64],
        lower_limits: NDArray[np.float64],
        upper_limits: NDArray[np.float64],
        joint_qpos_addr: NDArray[np.int64],
        joint_dof_addr: NDArray[np.int64],
        body_ids: Mapping[str, int],
        actuator_names: Sequence[str],
        native_actuators: Mapping[str, MujocoNativeActuatorConfig] | None,
        site_ids: Mapping[str, int],
        software_joint_names: Sequence[str] = (),
        site_names: Sequence[str] = (),
        geom_names: Sequence[str] = (),
        camera_names: Sequence[str] = (),
        base_body: str | None = None,
        foot_bodies: tuple[str, ...] | None = None,
        body_sets: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"articulation name must be non-empty, got {name!r}")
        self._name = name
        self._joint_names = _require_names(joint_names, field="joint_names")
        self._body_names = _require_names(body_names, field="body_names")
        if root_body is not None and (not isinstance(root_body, str) or not root_body):
            raise BackendInvariantError(
                f"root_body must be a non-empty str or None, got {root_body!r}"
            )
        self._root_body = root_body
        if isinstance(root_body_id, bool) or not isinstance(root_body_id, int):
            raise BackendInvariantError(
                f"root_body_id must be an int, got {type(root_body_id).__name__}"
            )
        if free_joint_id is not None and (
            isinstance(free_joint_id, bool) or not isinstance(free_joint_id, int)
        ):
            raise BackendInvariantError(
                f"free_joint_id must be an int or None, got {free_joint_id!r}"
            )
        self._root_body_id = root_body_id
        self._free_joint_id = free_joint_id
        joint_count = len(self._joint_names)
        self._default_joint_positions = _require_vector(
            default_joint_positions, field="default_joint_positions", length=joint_count
        )
        self._lower = _require_vector(lower_limits, field="lower_limits", length=joint_count)
        self._upper = _require_vector(upper_limits, field="upper_limits", length=joint_count)
        self._joint_qpos_addr = _require_addresses(
            joint_qpos_addr, field="joint_qpos_addr", length=joint_count
        )
        self._joint_dof_addr = _require_addresses(
            joint_dof_addr, field="joint_dof_addr", length=joint_count
        )
        self._body_ids = MappingProxyType(dict(body_ids))
        if self._root_body is not None and self._root_body not in self._body_ids:
            raise BackendInvariantError(
                f"articulation {name!r} body_ids is missing its root body {self._root_body!r}"
            )
        self._joint_index = {joint: index for index, joint in enumerate(self._joint_names)}
        self._actuator_names = _require_names(
            actuator_names, field="actuator_names", allow_empty=True
        )
        self._site_names = _require_names(site_names, field="site_names", allow_empty=True)
        self._site_ids = _require_id_map(
            site_ids,
            names=self._site_names,
            field=f"articulation {name!r} site_ids",
        )
        self._geom_names = _require_names(geom_names, field="geom_names", allow_empty=True)
        self._camera_names = _require_names(camera_names, field="camera_names", allow_empty=True)
        self._native_actuators = _require_native_actuators(
            native_actuators, joint_names=self._joint_names
        )
        self._software_joint_names = _require_names(
            software_joint_names, field="software_joint_names", allow_empty=True
        )
        unknown_software = sorted(set(self._software_joint_names) - set(self._joint_names))
        if unknown_software:
            raise BackendInvariantError(
                f"articulation {name!r} software_joint_names {unknown_software} are "
                "not declared joints"
            )
        self._base_body = base_body
        self._foot_bodies = foot_bodies
        self._body_sets = MappingProxyType(dict(body_sets)) if body_sets is not None else None

    @property
    def name(self) -> str:
        """The articulation name."""
        return self._name

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in declared order."""
        return self._joint_names

    @property
    def body_names(self) -> tuple[str, ...]:
        """Compiled body names belonging to this articulation."""
        return self._body_names

    @property
    def actuator_names(self) -> tuple[str, ...]:
        """Compiled actuator names belonging to this articulation."""
        return self._actuator_names

    @property
    def site_names(self) -> tuple[str, ...]:
        """Compiled site names belonging to this articulation."""
        return self._site_names

    @property
    def site_ids(self) -> Mapping[str, int]:
        """Compiled site ids keyed by site name."""
        return self._site_ids

    @property
    def geom_names(self) -> tuple[str, ...]:
        """Compiled geometry names belonging to this articulation."""
        return self._geom_names

    @property
    def camera_names(self) -> tuple[str, ...]:
        """Compiled camera names belonging to this articulation."""
        return self._camera_names

    @property
    def root_body(self) -> str | None:
        """The free-root body name, or ``None`` when the root is fixed."""
        return self._root_body

    @property
    def root_body_id(self) -> int:
        """The compiled body id of the articulation root."""
        return self._root_body_id

    @property
    def free_joint_id(self) -> int | None:
        """The compiled free-joint id, or ``None`` for a fixed root."""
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

    @property
    def default_joint_positions(self) -> NDArray[np.float64]:
        """The default joint positions from ``MjModel.qpos0`` in declared order."""
        return np.array(self._default_joint_positions, dtype=np.float64, copy=True, order="C")

    @property
    def native_actuators(self) -> Mapping[str, MujocoNativeActuatorConfig] | None:
        """Backend-local native actuator map, or ``None`` when there is none."""
        return self._native_actuators

    @property
    def software_joint_names(self) -> tuple[str, ...]:
        """Joints driven by software laws (``standard_pd``/``computed_torque_pd``).

        These joints have no generated MjSpec actuator; the runtime software
        control path owns them.
        """
        return self._software_joint_names

    @property
    def base_body(self) -> str | None:
        """The declared canonical base body, when the config overrides it."""
        return self._base_body

    @property
    def foot_bodies(self) -> tuple[str, ...] | None:
        """The declared canonical foot bodies, when the config overrides them."""
        return self._foot_bodies

    @property
    def body_sets(self) -> Mapping[str, tuple[str, ...]] | None:
        """The declared canonical body sets, when the config overrides them."""
        return self._body_sets

    @property
    def joint_limits(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """The compiled lower/upper joint limits; unlimited joints are ``+-inf``."""
        return (
            np.array(self._lower, dtype=np.float64, copy=True, order="C"),
            np.array(self._upper, dtype=np.float64, copy=True, order="C"),
        )

    def resolve_joint_indices(self, names: Sequence[str]) -> NDArray[np.int64]:
        """Return indices into ``joint_names`` for the requested names."""
        return _resolve_joint_indices(names, self._joint_names, self._joint_index)

    def to_joint_vector(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        """Fill a declared-order vector from a name-to-value mapping."""
        return _to_joint_vector(values, self._joint_names, self._joint_index)

    def from_joint_vector(self, vector: NDArray[np.float64]) -> dict[str, float]:
        """Return the name-to-value mapping for a declared-order vector."""
        return _from_joint_vector(vector, self._joint_names)
