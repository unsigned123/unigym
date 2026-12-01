"""Compiled MuJoCo scene and backend-local descriptors.

``MujocoScene`` owns the compiled ``MjModel`` plus one descriptor per
articulation and per dynamic asset prop.  The descriptors hold only names,
declared joint order, compiled addresses and the backend-local native actuator
map; they never hold an ``MjData``, read or write physics, or step.

A scene is built from neutral authoring data through
:meth:`MujocoScene.from_descriptions`: ``Scene`` (scene IR) plus
``ArticulationConfig`` records become a ``MjSpec`` through the private
``_MjSpecBuilder``, are compiled, and are resolved into descriptors here.  No
path in this module interprets an arbitrary pre-existing ``MjModel`` as the
main construction route.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import mujoco
import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import (
    BackendArticulation,
    BackendInvariantError,
    BackendProp,
    BackendScene,
    InvalidBackendRequest,
    PropDescription,
    PropKind,
    SceneDescription,
    SceneEntity,
    UnknownEntityError,
)
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

__all__ = [
    "MujocoArticulation",
    "MujocoNativeActuatorConfig",
    "MujocoProp",
    "MujocoScene",
    "MujocoSceneOptions",
    "UnsupportedSceneFeature",
]

NativeTargetKind = Literal["position", "velocity", "torque"]
_NATIVE_TARGET_KINDS: tuple[NativeTargetKind, ...] = ("position", "velocity", "torque")
_PROP_KINDS: tuple[PropKind, ...] = (
    "rigid",
    "sphere",
    "articulation",
    "free_articulation",
    "usd",
)


class UnsupportedSceneFeature(NotImplementedError):
    """A neutral authoring feature has no mapping in the MuJoCo builder.

    The message always names the authoring field and the unsupported feature so
    callers can fix the declaration instead of guessing.  No builder path
    silently drops or downgrades a feature.
    """

    def __init__(
        self,
        feature: str,
        *,
        field: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.feature = feature
        self.field = field
        location = field if field is not None else "scene"
        message = f"{location}: unsupported MuJoCo scene feature: {feature}"
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class MujocoSceneOptions:
    """Explicit backend-local build options for :meth:`MujocoScene.from_descriptions`.

    ``name`` defaults to the neutral scene name.  ``num_envs`` is fixed at one
    for the current MuJoCo backend slice; a larger value is rejected rather
    than silently served by a single ``MjData``.  ``timestep`` overrides an
    authored ``engine_hints["timestep"]``.
    """

    name: str | None = None
    num_envs: int = 1
    timestep: float | None = None

    def __post_init__(self) -> None:
        if self.name is not None and (not isinstance(self.name, str) or not self.name):
            raise BackendInvariantError(
                f"scene option name must be a non-empty str, got {self.name!r}"
            )
        if isinstance(self.num_envs, bool) or not isinstance(self.num_envs, int):
            raise BackendInvariantError(
                f"scene option num_envs must be an int, got {type(self.num_envs).__name__}"
            )
        if self.num_envs < 1:
            raise BackendInvariantError(
                f"scene option num_envs must be >= 1, got {self.num_envs!r}"
            )
        if self.timestep is not None:
            if isinstance(self.timestep, bool) or not isinstance(self.timestep, (int, float)):
                raise BackendInvariantError(
                    f"scene option timestep must be a finite number, "
                    f"got {type(self.timestep).__name__}"
                )
            value = float(self.timestep)
            if not math.isfinite(value) or value <= 0.0:
                raise BackendInvariantError(
                    f"scene option timestep must be finite and > 0, got {value!r}"
                )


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
    """Names of one built dynamic/static file-asset prop subtree."""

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


@dataclass(frozen=True, slots=True)
class _MujocoSceneLayout:
    """Pure build layout handed from the builder to the compiled scene."""

    articulations: tuple[_ArticulationPlan, ...]
    props: tuple[_PropPlan, ...]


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


def _require_names(
    names: Sequence[str],
    *,
    field: str,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    """Return a unique tuple of non-empty names (optionally empty)."""
    result = tuple(names)
    if not result and not allow_empty:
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


def _require_addresses(value: NDArray[np.int64], *, field: str, length: int) -> NDArray[np.int64]:
    """Return a C-contiguous int64 address vector of the declared length."""
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.int64):
        raise BackendInvariantError(f"{field} must be an int64 numpy array")
    if value.shape != (length,):
        raise BackendInvariantError(f"{field} must have shape ({length},), got {value.shape!r}")
    return np.ascontiguousarray(value, dtype=np.int64)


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


def _native_target_kind(model: mujoco.MjModel, actuator: int) -> NativeTargetKind:
    """Classify one compiled actuator's native control law as a joint target kind.

    MuJoCo does not retain the XML shortcut tag, so the compiled fixed-gain and
    bias coefficients are the authority: ``bias=none`` with unit gain is a
    torque/force actuator, and an affine bias is a position or velocity servo
    only when it is exactly a shortcut signature.
    """
    gain = int(model.actuator_gaintype[actuator])
    bias = int(model.actuator_biastype[actuator])
    gain_scale = float(model.actuator_gainprm[actuator, 0])
    if gain != int(mujoco.mjtGain.mjGAIN_FIXED):
        raise BackendInvariantError(
            "the mujoco_next backend supports only fixed-gain actuators; "
            f"actuator id {actuator} has gain type {gain}"
        )
    if bias == int(mujoco.mjtBias.mjBIAS_NONE):
        if gain_scale != 1.0:
            raise BackendInvariantError(
                "a native torque actuator must compile with gainprm[0] == 1 so "
                f"ctrl is a joint-space torque; actuator id {actuator} has "
                f"gainprm[0] {gain_scale!r}"
            )
        return "torque"
    if bias == int(mujoco.mjtBias.mjBIAS_AFFINE):
        biasprm = model.actuator_biasprm[actuator]
        offset = float(biasprm[0])
        position_coeff = float(biasprm[1])
        velocity_coeff = float(biasprm[2])
        if offset == 0.0:
            if position_coeff != 0.0 and velocity_coeff == 0.0 and gain_scale == -position_coeff:
                return "position"
            if velocity_coeff != 0.0 and position_coeff == 0.0 and gain_scale == -velocity_coeff:
                return "velocity"
    raise BackendInvariantError(
        "the mujoco_next backend supports only native position, velocity or "
        f"torque actuators; actuator id {actuator} has gain type {gain}, "
        f"bias type {bias}, gainprm[0] {gain_scale!r} and "
        f"biasprm {[float(value) for value in model.actuator_biasprm[actuator, :3]]!r}"
    )


def _object_id(model: mujoco.MjModel, objtype: int, name: str, *, kind: str) -> int:
    """Resolve a required named MuJoCo object and fail fast when absent."""
    object_id = int(mujoco.mj_name2id(model, objtype, name))
    if object_id < 0:
        raise BackendInvariantError(
            f"compiled scene is missing {kind} {name!r}; the builder layout and "
            "the compiled model disagree"
        )
    return object_id


def _resolve_joint_indices(
    names: Sequence[str],
    joint_names: tuple[str, ...],
    joint_index: Mapping[str, int],
) -> NDArray[np.int64]:
    """Return indices into *joint_names* for the requested names."""
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise InvalidBackendRequest(
            field="names",
            expected="a sequence of joint names",
            actual=type(names).__name__,
        )
    missing = [name for name in names if name not in joint_index]
    if missing:
        raise UnknownEntityError(
            entity_kind="joint",
            name=missing[0],
            available=joint_names,
        )
    return np.array([joint_index[name] for name in names], dtype=np.int64)


def _to_joint_vector(
    values: Mapping[str, float],
    joint_names: tuple[str, ...],
    joint_index: Mapping[str, int],
) -> NDArray[np.float64]:
    """Fill a declared-order vector from a name-to-value mapping."""
    unknown = [name for name in values if name not in joint_index]
    if unknown:
        raise UnknownEntityError(
            entity_kind="joint",
            name=unknown[0],
            available=joint_names,
        )
    vector = np.zeros(len(joint_names), dtype=np.float64)
    for name, value in values.items():
        vector[joint_index[name]] = float(value)
    return vector


def _from_joint_vector(
    vector: NDArray[np.float64],
    joint_names: tuple[str, ...],
) -> dict[str, float]:
    """Return the name-to-value mapping for a declared-order vector."""
    if not isinstance(vector, np.ndarray) or vector.dtype != np.dtype(np.float64):
        raise InvalidBackendRequest(
            field="vector",
            expected="a float64 numpy array",
            actual=type(vector).__name__,
        )
    if vector.shape != (len(joint_names),):
        raise InvalidBackendRequest(
            field="vector",
            expected=f"shape ({len(joint_names)},)",
            actual=f"shape {vector.shape!r}",
        )
    return {name: float(vector[index]) for index, name in enumerate(joint_names)}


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
        site_names: Sequence[str] = (),
        geom_names: Sequence[str] = (),
        camera_names: Sequence[str] = (),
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
        self._geom_names = _require_names(geom_names, field="geom_names", allow_empty=True)
        self._camera_names = _require_names(camera_names, field="camera_names", allow_empty=True)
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
    def site_names(self) -> tuple[str, ...]:
        """Site names in declared order."""
        return self._site_names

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


def _named(model: mujoco.MjModel, objtype: int) -> list[str]:
    """Return every named object name of one MuJoCo object type."""
    names: list[str] = []
    if objtype == int(mujoco.mjtObj.mjOBJ_BODY):
        count = int(model.nbody)
        start = 1
    elif objtype == int(mujoco.mjtObj.mjOBJ_SITE):
        count = int(model.nsite)
        start = 0
    elif objtype == int(mujoco.mjtObj.mjOBJ_GEOM):
        count = int(model.ngeom)
        start = 0
    elif objtype == int(mujoco.mjtObj.mjOBJ_CAMERA):
        count = int(model.ncam)
        start = 0
    else:
        raise BackendInvariantError(f"unsupported object type {objtype}")
    for index in range(start, count):
        name = mujoco.mj_id2name(model, objtype, index)
        if name is not None:
            names.append(name)
    return names


def _free_joint_id(model: mujoco.MjModel, root_body_id: int) -> int | None:
    """Return the single free joint attached to *root_body_id*, if any."""
    matches = [
        joint
        for joint in range(int(model.njnt))
        if int(model.jnt_bodyid[joint]) == root_body_id
        and int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    if len(matches) > 1:
        raise BackendInvariantError(
            f"root body id {root_body_id} carries {len(matches)} free joints; "
            "the neutral root state is ambiguous"
        )
    return matches[0] if matches else None


def _joint_rows(
    model: mujoco.MjModel,
    joint_names: tuple[str, ...],
) -> tuple[
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Resolve qpos/dof addresses, defaults and limits for scalar joints."""
    qpos = np.empty(len(joint_names), dtype=np.int64)
    dof = np.empty(len(joint_names), dtype=np.int64)
    default = np.empty(len(joint_names), dtype=np.float64)
    lower = np.empty(len(joint_names), dtype=np.float64)
    upper = np.empty(len(joint_names), dtype=np.float64)
    for index, name in enumerate(joint_names):
        joint = _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name, kind="joint")
        qpos[index] = int(model.jnt_qposadr[joint])
        dof[index] = int(model.jnt_dofadr[joint])
        default[index] = float(model.qpos0[int(model.jnt_qposadr[joint])])
        if bool(model.jnt_limited[joint]):
            lower[index] = float(model.jnt_range[joint, 0])
            upper[index] = float(model.jnt_range[joint, 1])
        else:
            lower[index] = -np.inf
            upper[index] = np.inf
    return qpos, dof, default, lower, upper


def _native_map(
    model: mujoco.MjModel,
    actuator_names: tuple[str, ...],
    joint_names: tuple[str, ...],
) -> Mapping[str, MujocoNativeActuatorConfig] | None:
    """Resolve compiled actuators into the backend-local native map."""
    if not actuator_names:
        return None
    joint_name_by_id = {
        _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name, kind="joint"): name
        for name in joint_names
    }
    result: dict[str, MujocoNativeActuatorConfig] = {}
    seen: set[tuple[str, str]] = set()
    for name in actuator_names:
        actuator = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), name, kind="actuator")
        transmission = int(model.actuator_trntype[actuator])
        if transmission != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise BackendInvariantError(
                "the mujoco_next backend supports only joint-transmission "
                f"actuators; actuator {name!r} uses transmission {transmission}"
            )
        joint_id = int(model.actuator_trnid[actuator, 0])
        joint_name = joint_name_by_id.get(joint_id)
        if joint_name is None:
            raise BackendInvariantError(
                "the mujoco_next backend requires actuators to target a declared "
                f"scalar joint; actuator {name!r} targets joint id {joint_id}"
            )
        if int(model.actuator_ctrlnum[actuator]) != 1:
            raise BackendInvariantError(
                "the mujoco_next backend supports only single-input actuators; "
                f"actuator {name!r} has {int(model.actuator_ctrlnum[actuator])} ctrl inputs"
            )
        target_kind = _native_target_kind(model, actuator)
        pair = (joint_name, target_kind)
        if pair in seen:
            raise BackendInvariantError(
                f"multiple native {target_kind!r} actuators target joint {joint_name!r}; "
                "the neutral joint-addressed path is ambiguous"
            )
        seen.add(pair)
        ctrl_range = (
            (
                float(model.actuator_ctrlrange[actuator, 0]),
                float(model.actuator_ctrlrange[actuator, 1]),
            )
            if bool(model.actuator_ctrllimited[actuator])
            else None
        )
        result[name] = MujocoNativeActuatorConfig(
            name=name,
            joint_name=joint_name,
            target_kind=target_kind,
            ctrl_index=int(model.actuator_ctrladr[actuator]),
            gear=float(model.actuator_gear[actuator, 0]),
            ctrl_range=ctrl_range,
        )
    return MappingProxyType(result)


class MujocoScene(BackendScene):
    """Compiled MuJoCo scene inventory plus per-entity descriptors and owner map."""

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        name: str,
        num_envs: int,
        articulations: Mapping[str, MujocoArticulation],
        props: Mapping[str, MujocoProp],
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"scene name must be non-empty, got {name!r}")
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise BackendInvariantError(f"scene num_envs must be a positive int, got {num_envs!r}")
        self._model = model
        self._name = name
        self._num_envs = num_envs
        self._articulations = MappingProxyType(dict(articulations))
        self._props = MappingProxyType(dict(props))
        self._bodies = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_BODY)))
        self._sites = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_SITE)))
        self._geoms = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_GEOM)))
        self._cameras = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_CAMERA)))
        body_owner: dict[str, str] = {}
        joint_owner: dict[str, str] = {}
        actuator_owner: dict[str, str] = {}
        site_owner: dict[str, str] = {}
        geom_owner: dict[str, str] = {}
        camera_owner: dict[str, str] = {}
        for articulation in self._articulations.values():
            for body in articulation.body_names:
                body_owner[body] = articulation.name
            for joint in articulation.joint_names:
                joint_owner[joint] = articulation.name
            for actuator in articulation.actuator_names:
                actuator_owner[actuator] = articulation.name
            for site in articulation.site_names:
                site_owner[site] = articulation.name
            for geom in articulation.geom_names:
                geom_owner[geom] = articulation.name
            for camera in articulation.camera_names:
                camera_owner[camera] = articulation.name
        for prop in self._props.values():
            for body in prop.body_names:
                body_owner[body] = prop.name
            for joint in prop.joint_names:
                joint_owner[joint] = prop.name
            for actuator in prop.actuator_names:
                actuator_owner[actuator] = prop.name
            for site in prop.site_names:
                site_owner[site] = prop.name
            for geom in prop.geom_names:
                geom_owner[geom] = prop.name
            for camera in prop.camera_names:
                camera_owner[camera] = prop.name
        self._body_owner = MappingProxyType(body_owner)
        self._joint_owner = MappingProxyType(joint_owner)
        self._actuator_owner = MappingProxyType(actuator_owner)
        self._site_owner = MappingProxyType(site_owner)
        self._geom_owner = MappingProxyType(geom_owner)
        self._camera_owner = MappingProxyType(camera_owner)
        for descriptors, kind in (
            (self._articulations, "articulation"),
            (self._props, "prop"),
        ):
            for key, descriptor in descriptors.items():
                if key != descriptor.name:
                    raise BackendInvariantError(
                        f"{kind} mapping key {key!r} does not match descriptor "
                        f"name {descriptor.name!r}"
                    )

    @classmethod
    def from_descriptions(
        cls,
        scene: Scene,
        articulations: Sequence[ArticulationConfig],
        *,
        options: MujocoSceneOptions | None = None,
    ) -> MujocoScene:
        """Build, compile and describe a scene from neutral authoring data.

        ``scene`` is a :class:`unigym.scenes.scene_ir.Scene` and
        ``articulations`` is a sequence of
        :class:`unigym.scenes.articulation.ArticulationConfig`.  The private
        builder turns both into one ``MjSpec``; this method compiles it and
        resolves the descriptor/owner layout.

        Raises:
            UnsupportedSceneFeature: an authoring feature has no MuJoCo
                mapping.  No feature is silently dropped.
        """
        from ._builder import _MjSpecBuilder

        build_options = options if options is not None else MujocoSceneOptions()
        builder = _MjSpecBuilder(options=build_options)
        spec, layout = builder.build(scene, articulations)
        model = spec.compile()
        return cls._from_compiled(
            model,
            layout,
            name=build_options.name if build_options.name is not None else scene.name,
            num_envs=build_options.num_envs,
        )

    @classmethod
    def _from_compiled(
        cls,
        model: mujoco.MjModel,
        layout: _MujocoSceneLayout,
        *,
        name: str,
        num_envs: int,
    ) -> MujocoScene:
        """Resolve a compiled model against the builder's explicit layout."""
        if int(model.na) != 0:
            raise BackendInvariantError(
                "the mujoco_next backend supports stateless joint actuators only; "
                f"the model declares {int(model.na)} actuator activation state(s) "
                "(actuator dyntype/filter; B2a stateless actuator rule)"
            )
        articulation_map: dict[str, MujocoArticulation] = {}
        for plan in layout.articulations:
            root_body_id = _object_id(
                model, int(mujoco.mjtObj.mjOBJ_BODY), plan.root_body, kind="root body"
            )
            free_joint_id = _free_joint_id(model, root_body_id)
            if plan.root_body is not None and free_joint_id is None:
                root_body = None
            else:
                root_body = plan.root_body
            qpos, dof, default, lower, upper = _joint_rows(model, plan.joint_names)
            body_ids = {
                body: _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), body, kind="body")
                for body in plan.body_names
            }
            articulation_map[plan.name] = MujocoArticulation(
                name=plan.name,
                joint_names=plan.joint_names,
                body_names=plan.body_names,
                root_body=root_body,
                root_body_id=root_body_id,
                free_joint_id=free_joint_id,
                default_joint_positions=default,
                lower_limits=lower,
                upper_limits=upper,
                joint_qpos_addr=qpos,
                joint_dof_addr=dof,
                body_ids=body_ids,
                actuator_names=plan.actuator_names,
                native_actuators=_native_map(model, plan.actuator_names, plan.joint_names),
                software_joint_names=plan.software_joint_names,
                site_names=plan.site_names,
                geom_names=plan.geom_names,
                camera_names=plan.camera_names,
                base_body=plan.base_body,
                foot_bodies=plan.foot_bodies,
                body_sets=plan.body_sets,
            )
        prop_map: dict[str, MujocoProp] = {}
        for plan in layout.props:
            root_body_id = _object_id(
                model, int(mujoco.mjtObj.mjOBJ_BODY), plan.root_body, kind="prop body"
            )
            free_joint_id = _free_joint_id(model, root_body_id)
            qpos, dof, _default, _lower, _upper = _joint_rows(model, plan.joint_names)
            body_ids = {
                body: _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), body, kind="prop body")
                for body in plan.body_names
            }
            prop_map[plan.name] = MujocoProp(
                name=plan.name,
                kind=plan.kind,
                is_free=plan.is_free,
                body_names=plan.body_names,
                joint_names=plan.joint_names,
                actuator_names=plan.actuator_names,
                root_body=plan.root_body,
                root_body_id=root_body_id,
                free_joint_id=free_joint_id,
                joint_qpos_addr=qpos,
                joint_dof_addr=dof,
                body_ids=body_ids,
                site_names=plan.site_names,
                geom_names=plan.geom_names,
                camera_names=plan.camera_names,
            )
        return cls(
            model=model,
            name=name,
            num_envs=num_envs,
            articulations=articulation_map,
            props=prop_map,
        )

    @property
    def model(self) -> mujoco.MjModel:
        """The compiled model owned by this scene (never an ``MjData``)."""
        return self._model

    @property
    def name(self) -> str:
        """The canonical scene name."""
        return self._name

    @property
    def num_envs(self) -> int:
        """The fixed number of environments in the scene."""
        return self._num_envs

    def articulation_descriptors(self) -> Mapping[str, MujocoArticulation]:
        """Backend-local articulation descriptors keyed by name."""
        return self._articulations

    def prop_descriptors(self) -> Mapping[str, MujocoProp]:
        """Backend-local prop descriptors keyed by name."""
        return self._props

    def get_articulation(self, name: str) -> MujocoArticulation:
        """Return one articulation descriptor or raise ``UnknownEntityError``."""
        if not isinstance(name, str) or not name:
            raise InvalidBackendRequest(
                field="articulation",
                expected="a non-empty str name",
                actual=repr(name),
            )
        descriptor = self._articulations.get(name)
        if descriptor is None:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=name,
                available=tuple(self._articulations),
            )
        return descriptor

    def get_prop(self, name: str) -> MujocoProp:
        """Return one prop descriptor or raise ``UnknownEntityError``."""
        if not isinstance(name, str) or not name:
            raise InvalidBackendRequest(
                field="prop",
                expected="a non-empty str name",
                actual=repr(name),
            )
        descriptor = self._props.get(name)
        if descriptor is None:
            raise UnknownEntityError(
                entity_kind="prop",
                name=name,
                available=tuple(self._props),
            )
        return descriptor

    def owner_of_body(self, body: str) -> str | None:
        """Return the articulation/prop owner of *body*, or ``None`` when static."""
        if body not in self._bodies:
            raise UnknownEntityError(entity_kind="body", name=body, available=self._bodies)
        return self._body_owner.get(body)

    def owner_of_joint(self, joint: str) -> str | None:
        """Return the articulation/prop owner of *joint*, or ``None`` when free."""
        if joint in self._joint_owner:
            return self._joint_owner[joint]
        joint_id = int(mujoco.mj_name2id(self._model, int(mujoco.mjtObj.mjOBJ_JOINT), joint))
        if joint_id < 0:
            raise UnknownEntityError(
                entity_kind="joint", name=joint, available=tuple(self._joint_owner)
            )
        return None

    def owner_of_actuator(self, actuator: str) -> str | None:
        """Return the articulation/prop owner of *actuator*, or ``None``."""
        if actuator not in self._actuator_owner:
            if int(mujoco.mj_name2id(self._model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), actuator)) < 0:
                raise UnknownEntityError(
                    entity_kind="actuator",
                    name=actuator,
                    available=tuple(self._actuator_owner),
                )
            return None
        return self._actuator_owner[actuator]

    def articulations(self) -> tuple[str, ...]:
        """Declared articulation names in build order."""
        return tuple(self._articulations)

    def props(self) -> tuple[str, ...]:
        """Declared prop names in build order."""
        return tuple(self._props)

    def _check_owner(self, articulation: str | None, prop: str | None) -> None:
        if articulation is not None and prop is not None:
            raise InvalidBackendRequest(
                field="owner",
                expected="one of articulation or prop",
                actual="both articulation and prop",
            )
        if articulation is not None:
            self.get_articulation(articulation)
        if prop is not None:
            self.get_prop(prop)

    def bodies(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named body names for one owner, or every named body."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulations[articulation].body_names
        if prop is not None:
            return self._props[prop].body_names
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
            return self._articulations[articulation].site_names
        if prop is not None:
            return self._props[prop].site_names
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
            return self._articulations[articulation].geom_names
        if prop is not None:
            return self._props[prop].geom_names
        return self._geoms

    def cameras(self) -> tuple[str, ...]:
        """Declared camera names in compiled order."""
        return self._cameras

    def contact_groups(self) -> tuple[str, ...]:
        """Declared contact groups (none in this backend slice)."""
        return ()

    def describes(self) -> SceneDescription:
        """Return a frozen neutral inventory of the scene."""
        entities: list[SceneEntity] = []
        for articulation in self._articulations.values():
            entities.append(SceneEntity(articulation.name, "articulation", None))
        for prop in self._props.values():
            entities.append(SceneEntity(prop.name, "prop", None))
        entities.extend(
            SceneEntity(body, "body", self._body_owner.get(body)) for body in self._bodies
        )
        entities.extend(
            SceneEntity(site, "site", self._site_owner.get(site)) for site in self._sites
        )
        entities.extend(
            SceneEntity(geom, "geom", self._geom_owner.get(geom)) for geom in self._geoms
        )
        entities.extend(
            SceneEntity(camera, "camera", self._camera_owner.get(camera))
            for camera in self._cameras
        )
        return SceneDescription(name=self._name, entities=tuple(entities))
