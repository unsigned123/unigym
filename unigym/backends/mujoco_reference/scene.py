"""Pure descriptors for the MuJoCo reference backend.

The reference backend models one free-rooted (or fixed-rooted) MuJoCo
kinematic tree as one articulation.  The classes in this module are pure
records: they hold names, declared joint order, ``default_joint_positions``,
limits, name translations and the backend-local native actuator map.  They
never hold an ``MjModel``/``MjData`` handle, read or write physics, or step.

Only named MuJoCo entities enter the neutral inventory because the contract is
name-addressed.  Joints are contract-addressable as a declared vector, so the
backend builder rejects an unnamed joint instead of silently shortening the
vector.  Actuators are backend-local but must still be named because the
native map is keyed by name.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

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

__all__ = [
    "MujocoArticulation",
    "MujocoNativeActuatorConfig",
    "MjReferenceScene",
]

NativeTargetKind = Literal["position", "velocity", "torque"]
_NATIVE_TARGET_KINDS: tuple[NativeTargetKind, ...] = ("position", "velocity", "torque")


@dataclass(frozen=True, slots=True)
class MujocoNativeActuatorConfig:
    """One compiled MuJoCo actuator that carries a native joint target.

    This is backend-local data: the neutral contract never sees actuator names
    or control indices.  ``ctrl_index`` is the actuator's first ``ctrl`` slot
    and ``gear`` is its compiled first gear ratio; ``ctrl_range`` is the
    compiled control range when the actuator is control-limited.
    """

    name: str
    joint_name: str
    target_kind: NativeTargetKind
    ctrl_index: int
    gear: float = 1.0
    ctrl_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise BackendInvariantError(
                f"native actuator name must be non-empty, got {self.name!r}"
            )
        if not isinstance(self.joint_name, str) or not self.joint_name:
            raise BackendInvariantError(
                f"native actuator joint_name must be non-empty, got {self.joint_name!r}"
            )
        if self.target_kind not in _NATIVE_TARGET_KINDS:
            raise BackendInvariantError(
                f"native actuator target_kind must be one of {_NATIVE_TARGET_KINDS!r}, "
                f"got {self.target_kind!r}"
            )
        if isinstance(self.ctrl_index, bool) or not isinstance(self.ctrl_index, int):
            raise BackendInvariantError(
                f"native actuator ctrl_index must be an int, got {type(self.ctrl_index).__name__}"
            )
        if self.ctrl_index < 0:
            raise BackendInvariantError(
                f"native actuator ctrl_index must be non-negative, got {self.ctrl_index!r}"
            )
        if isinstance(self.gear, bool) or not isinstance(self.gear, (int, float)):
            raise BackendInvariantError(
                f"native actuator gear must be a finite number, got {type(self.gear).__name__}"
            )
        gear = float(self.gear)
        if not math.isfinite(gear) or gear == 0.0:
            raise BackendInvariantError(
                f"native actuator gear must be finite and non-zero, got {gear!r}"
            )
        if self.ctrl_range is not None:
            lower, upper = self.ctrl_range
            if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
                raise BackendInvariantError(
                    f"native actuator ctrl_range must be a pair of numbers, got {self.ctrl_range!r}"
                )
            if (
                not math.isfinite(float(lower))
                or not math.isfinite(float(upper))
                or not float(lower) < float(upper)
            ):
                raise BackendInvariantError(
                    f"native actuator ctrl_range must be finite with lower < upper, "
                    f"got {self.ctrl_range!r}"
                )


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


def _require_native_actuators(
    value: Mapping[str, MujocoNativeActuatorConfig] | None,
    *,
    joint_names: tuple[str, ...],
) -> Mapping[str, MujocoNativeActuatorConfig] | None:
    """Return an immutable, consistent native actuator map, or ``None``."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise BackendInvariantError(
            f"native_actuators must be a mapping or None, got {type(value).__name__}"
        )
    if not value:
        raise BackendInvariantError(
            "native_actuators must be a non-empty mapping or None; use None for no native control"
        )
    joint_set = set(joint_names)
    pairs: set[tuple[str, str]] = set()
    result: dict[str, MujocoNativeActuatorConfig] = {}
    for key, config in value.items():
        if not isinstance(key, str) or not key:
            raise BackendInvariantError(
                f"native actuator keys must be non-empty str names, got {key!r}"
            )
        if not isinstance(config, MujocoNativeActuatorConfig):
            raise BackendInvariantError(
                f"native_actuators[{key!r}] must be a MujocoNativeActuatorConfig, "
                f"got {type(config).__name__}"
            )
        if config.name != key:
            raise BackendInvariantError(
                f"native actuator key {key!r} does not match config name {config.name!r}"
            )
        if config.joint_name not in joint_set:
            raise BackendInvariantError(
                f"native actuator {key!r} targets unknown joint {config.joint_name!r}; "
                f"available: {list(joint_names)!r}"
            )
        pair = (config.joint_name, config.target_kind)
        if pair in pairs:
            raise BackendInvariantError(
                f"multiple native {config.target_kind!r} actuators target joint "
                f"{config.joint_name!r}; the neutral joint-addressed path is ambiguous"
            )
        pairs.add(pair)
        result[key] = config
    return MappingProxyType(result)


class MujocoArticulation(BackendArticulation):
    """Declared-order descriptor for the one reference articulation."""

    def __init__(
        self,
        *,
        name: str,
        joint_names: Sequence[str],
        root_body: str | None,
        default_joint_positions: NDArray[np.float64],
        lower_limits: NDArray[np.float64],
        upper_limits: NDArray[np.float64],
        native_actuators: Mapping[str, MujocoNativeActuatorConfig] | None,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"articulation name must be non-empty, got {name!r}")
        self._name = name
        self._joint_names = _require_names(joint_names, field="joint_names")
        if root_body is not None and (not isinstance(root_body, str) or not root_body):
            raise BackendInvariantError(
                f"root_body must be a non-empty str or None, got {root_body!r}"
            )
        self._root_body = root_body
        joint_count = len(self._joint_names)
        self._default_joint_positions = _require_vector(
            default_joint_positions, field="default_joint_positions", length=joint_count
        )
        self._lower = _require_vector(lower_limits, field="lower_limits", length=joint_count)
        self._upper = _require_vector(upper_limits, field="upper_limits", length=joint_count)
        self._joint_index = {joint: index for index, joint in enumerate(self._joint_names)}
        self._native_actuators = _require_native_actuators(
            native_actuators, joint_names=self._joint_names
        )

    @property
    def name(self) -> str:
        """The articulation name (the reference root body name)."""
        return self._name

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in MuJoCo compilation order."""
        return self._joint_names

    @property
    def root_body(self) -> str | None:
        """The free-root body name, or ``None`` when the root is fixed."""
        return self._root_body

    @property
    def default_joint_positions(self) -> NDArray[np.float64]:
        """The default joint positions from ``MjModel.qpos0`` in declared order."""
        return np.array(self._default_joint_positions, dtype=np.float64, copy=True, order="C")

    @property
    def native_actuators(self) -> Mapping[str, MujocoNativeActuatorConfig] | None:
        """Backend-local native actuator map, or ``None`` when there is none."""
        return self._native_actuators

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
