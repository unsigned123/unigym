"""Pure descriptors for the MuJoCo reference backend.

The reference backend models one free-rooted (or fixed-rooted) MuJoCo
kinematic tree as one articulation.  The classes in this module are pure
records: they hold names, declared joint/actuator order, ``q0``, limits and
name translations.  They never hold an ``MjModel``/``MjData`` handle, read or
write physics, or step.

Only named MuJoCo entities enter the neutral inventory because the contract is
name-addressed.  Joints and actuators are the exception: they are
contract-addressable as a declared vector, so the backend builder rejects an
unnamed joint or actuator instead of silently shortening the vector.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import (
    BackendArticulation,
    BackendInvariantError,
    BackendScene,
    InvalidBackendRequest,
    SceneDescription,
    SceneEntity,
    UnknownEntityError,
)

__all__ = ["MjReferenceArticulation", "MjReferenceScene"]


def _require_names(names: Sequence[str], *, field: str) -> tuple[str, ...]:
    """Return a non-empty, unique tuple of non-empty names."""
    result = tuple(names)
    if not result:
        raise InvalidBackendRequest(
            field=field,
            expected="a non-empty sequence of str names",
            actual="an empty sequence",
        )
    if any(not isinstance(name, str) or not name for name in result):
        raise InvalidBackendRequest(
            field=field,
            expected="non-empty str names",
            actual=repr(result),
        )
    if len(set(result)) != len(result):
        raise InvalidBackendRequest(
            field=field,
            expected="duplicate-free names",
            actual=repr(result),
        )
    return result


def _require_vector(value: NDArray[np.float64], *, field: str, length: int) -> NDArray[np.float64]:
    """Return a C-contiguous float64 vector of the declared length."""
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float64):
        raise BackendInvariantError(f"{field} must be a float64 numpy array")
    if value.shape != (length,):
        raise BackendInvariantError(f"{field} must have shape ({length},), got {value.shape!r}")
    return np.ascontiguousarray(value, dtype=np.float64)


class MjReferenceArticulation(BackendArticulation):
    """Declared-order descriptor for the one reference articulation."""

    def __init__(
        self,
        *,
        name: str,
        joint_names: Sequence[str],
        actuator_names: Sequence[str],
        root_body: str | None,
        q0: NDArray[np.float64],
        lower_limits: NDArray[np.float64],
        upper_limits: NDArray[np.float64],
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"articulation name must be non-empty, got {name!r}")
        self._name = name
        self._joint_names = _require_names(joint_names, field="joint_names")
        self._actuator_names = _require_names(actuator_names, field="actuator_names")
        if root_body is not None and (not isinstance(root_body, str) or not root_body):
            raise BackendInvariantError(
                f"root_body must be a non-empty str or None, got {root_body!r}"
            )
        self._root_body = root_body
        joint_count = len(self._joint_names)
        self._q0 = _require_vector(q0, field="q0", length=joint_count)
        self._lower = _require_vector(lower_limits, field="lower_limits", length=joint_count)
        self._upper = _require_vector(upper_limits, field="upper_limits", length=joint_count)
        self._joint_index = {joint: index for index, joint in enumerate(self._joint_names)}

    @property
    def name(self) -> str:
        """The articulation name (the reference root body name)."""
        return self._name

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in MuJoCo compilation order."""
        return self._joint_names

    @property
    def actuator_names(self) -> tuple[str, ...]:
        """Actuator names in MuJoCo compilation order."""
        return self._actuator_names

    @property
    def root_body(self) -> str | None:
        """The free-root body name, or ``None`` when the root is fixed."""
        return self._root_body

    @property
    def q0(self) -> NDArray[np.float64]:
        """The declared initial joint pose from ``MjModel.qpos0``."""
        return np.array(self._q0, dtype=np.float64, copy=True, order="C")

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
        if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
            raise InvalidBackendRequest(
                field="names",
                expected="a sequence of joint names",
                actual=type(names).__name__,
            )
        missing = [name for name in names if name not in self._joint_index]
        if missing:
            raise UnknownEntityError(
                entity_kind="joint",
                name=missing[0],
                available=self._joint_names,
            )
        return np.array([self._joint_index[name] for name in names], dtype=np.int64)

    def to_joint_vector(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        """Fill a declared-order vector from a name-to-value mapping."""
        unknown = [name for name in values if name not in self._joint_index]
        if unknown:
            raise UnknownEntityError(
                entity_kind="joint",
                name=unknown[0],
                available=self._joint_names,
            )
        vector = np.zeros(len(self._joint_names), dtype=np.float64)
        for name, value in values.items():
            vector[self._joint_index[name]] = float(value)
        return vector

    def from_joint_vector(self, vector: NDArray[np.float64]) -> dict[str, float]:
        """Return the name-to-value mapping for a declared-order vector."""
        if not isinstance(vector, np.ndarray) or vector.dtype != np.dtype(np.float64):
            raise InvalidBackendRequest(
                field="vector",
                expected="a float64 numpy array",
                actual=type(vector).__name__,
            )
        if vector.shape != (len(self._joint_names),):
            raise InvalidBackendRequest(
                field="vector",
                expected=f"shape ({len(self._joint_names)},)",
                actual=f"shape {vector.shape!r}",
            )
        return {name: float(vector[index]) for index, name in enumerate(self._joint_names)}


class MjReferenceScene(BackendScene):
    """Pure inventory for the one-articulation, no-prop reference scene."""

    def __init__(
        self,
        *,
        name: str,
        num_envs: int,
        articulation: str,
        bodies: Sequence[str],
        articulation_bodies: Sequence[str],
        sites: Sequence[str],
        articulation_sites: Sequence[str],
        geoms: Sequence[str],
        articulation_geoms: Sequence[str],
        cameras: Sequence[str],
        articulation_cameras: Sequence[str],
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"scene name must be non-empty, got {name!r}")
        if not isinstance(articulation, str) or not articulation:
            raise BackendInvariantError(
                f"articulation name must be non-empty, got {articulation!r}"
            )
        self._name = name
        self._num_envs = num_envs
        self._articulation = articulation
        self._bodies = tuple(bodies)
        self._articulation_bodies = tuple(articulation_bodies)
        self._sites = tuple(sites)
        self._articulation_sites = tuple(articulation_sites)
        self._geoms = tuple(geoms)
        self._articulation_geoms = tuple(articulation_geoms)
        self._cameras = tuple(cameras)
        self._articulation_cameras = tuple(articulation_cameras)

    @property
    def name(self) -> str:
        """The canonical scene name."""
        return self._name

    @property
    def num_envs(self) -> int:
        """The fixed number of environments (always one in the reference)."""
        return self._num_envs

    def articulations(self) -> tuple[str, ...]:
        """Declared articulation names (exactly one)."""
        return (self._articulation,)

    def props(self) -> tuple[str, ...]:
        """Declared prop names (none in the reference slice)."""
        return ()

    def _check_owner(self, articulation: str | None, prop: str | None) -> None:
        if articulation is not None and prop is not None:
            raise InvalidBackendRequest(
                field="owner",
                expected="one of articulation or prop",
                actual="both articulation and prop",
            )
        if articulation is not None and articulation != self._articulation:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=articulation,
                available=(self._articulation,),
            )
        if prop is not None:
            raise UnknownEntityError(entity_kind="prop", name=prop, available=())

    def bodies(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named body names for one owner, or every named body."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulation_bodies
        return self._bodies

    def sites(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named site names for one owner, or every named site."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulation_sites
        return self._sites

    def geoms(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named geometry names for one owner, or every named geometry."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulation_geoms
        return self._geoms

    def cameras(self) -> tuple[str, ...]:
        """Declared camera names in MuJoCo compilation order."""
        return self._cameras

    def contact_groups(self) -> tuple[str, ...]:
        """Declared contact groups (none in the reference slice)."""
        return ()

    def describes(self) -> SceneDescription:
        """Return a frozen neutral inventory of the scene."""
        entities = [SceneEntity(self._articulation, "articulation", None)]
        entities.extend(
            SceneEntity(body, "body", self._articulation) for body in self._articulation_bodies
        )
        entities.extend(
            SceneEntity(
                site,
                "site",
                self._articulation if site in self._articulation_sites else None,
            )
            for site in self._sites
        )
        entities.extend(
            SceneEntity(
                geom,
                "geom",
                self._articulation if geom in self._articulation_geoms else None,
            )
            for geom in self._geoms
        )
        entities.extend(
            SceneEntity(
                camera,
                "camera",
                self._articulation if camera in self._articulation_cameras else None,
            )
            for camera in self._cameras
        )
        return SceneDescription(name=self._name, entities=tuple(entities))
