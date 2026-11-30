"""Neutral write request union, receipt and pure request validator.

One request is written per call.  ``validate_write_request`` normalizes env ids,
checks array shape/dtype/contiguity/finiteness and name tuples, and returns the
receipt the backend should return.  State and model writes require a follow-up
``on_reset``; actuator target writes do not.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract.errors import InvalidBackendRequest
from unigym.backend_contract.settings import EnvIds, normalize_env_ids

__all__ = [
    "ActuatorTargetWrite",
    "JointStateWrite",
    "ModelParameterWrite",
    "RootStateWrite",
    "WriteKind",
    "WriteReceipt",
    "WriteRequest",
    "validate_write_request",
]


class WriteKind(StrEnum):
    """The neutral quantities a backend can write."""

    JOINT_STATE = "joint_state"
    ROOT_STATE = "root_state"
    ACTUATOR_TARGET = "actuator_target"
    MODEL_PARAMETER = "model_parameter"


@dataclass(frozen=True, slots=True)
class JointStateWrite:
    """Absolute joint position/velocity write in declared joint order."""

    env_ids: EnvIds | None
    articulation: str
    joint_names: tuple[str, ...]
    position: NDArray[np.float64]
    velocity: NDArray[np.float64] | None
    kind: ClassVar[WriteKind] = WriteKind.JOINT_STATE


@dataclass(frozen=True, slots=True)
class RootStateWrite:
    """World-frame root pose and velocity write with a ``wxyz`` quaternion."""

    env_ids: EnvIds | None
    name: str
    position: NDArray[np.float64]
    quaternion_wxyz: NDArray[np.float64]
    linear_velocity: NDArray[np.float64]
    angular_velocity: NDArray[np.float64]
    kind: ClassVar[WriteKind] = WriteKind.ROOT_STATE


@dataclass(frozen=True, slots=True)
class ActuatorTargetWrite:
    """Engine-neutral actuator target write in declared actuator order."""

    env_ids: EnvIds | None
    articulation: str
    actuator_names: tuple[str, ...]
    target: NDArray[np.float64]
    kind: ClassVar[WriteKind] = WriteKind.ACTUATOR_TARGET


@dataclass(frozen=True, slots=True)
class ModelParameterWrite:
    """Provisional global model parameter write.

    There is no env selection in v1; the write applies to the whole model and
    the receipt reports every env id.
    """

    name: str
    fields: Mapping[str, float | NDArray[np.float64]]
    kind: ClassVar[WriteKind] = WriteKind.MODEL_PARAMETER

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))


WriteRequest = JointStateWrite | RootStateWrite | ActuatorTargetWrite | ModelParameterWrite


@dataclass(frozen=True, slots=True)
class WriteReceipt:
    """The normalized ids a write touched and its follow-up requirement."""

    kind: WriteKind
    env_ids: EnvIds
    requires_on_reset: bool


def _validate_name(name: str, *, field: str) -> None:
    if not isinstance(name, str) or not name:
        raise InvalidBackendRequest(
            field=field,
            expected="a non-empty str",
            actual=repr(name),
        )


def _validate_names(names: tuple[str, ...], *, field: str) -> None:
    if not isinstance(names, tuple) or not names:
        raise InvalidBackendRequest(
            field=field,
            expected="a non-empty tuple of names",
            actual=repr(names),
        )
    if any(not isinstance(name, str) or not name for name in names):
        raise InvalidBackendRequest(
            field=field,
            expected="non-empty str names",
            actual=repr(names),
        )
    if len(set(names)) != len(names):
        raise InvalidBackendRequest(
            field=field,
            expected="duplicate-free names",
            actual=repr(names),
        )


def _require_matrix(value: NDArray[np.float64], *, field: str, rows: int, columns: int) -> None:
    if not isinstance(value, np.ndarray):
        raise InvalidBackendRequest(
            field=field,
            expected="a numpy.ndarray with dtype float64",
            actual=type(value).__name__,
        )
    if value.dtype != np.dtype(np.float64):
        raise InvalidBackendRequest(
            field=field,
            expected="dtype float64",
            actual=f"dtype {value.dtype!r}",
        )
    if value.ndim != 2 or value.shape != (rows, columns):
        raise InvalidBackendRequest(
            field=field,
            expected=f"shape ({rows}, {columns})",
            actual=f"shape {value.shape!r}",
        )
    if not bool(value.flags["C_CONTIGUOUS"]):
        raise InvalidBackendRequest(
            field=field,
            expected="a C-contiguous array",
            actual="a non-contiguous array",
        )
    if not bool(np.isfinite(value).all()):
        raise InvalidBackendRequest(
            field=field,
            expected="finite values",
            actual="NaN or Inf present",
        )


def _require_quaternion_rows(value: NDArray[np.float64]) -> None:
    norms = np.linalg.norm(value, axis=1)
    if bool((norms == 0.0).any()):
        raise InvalidBackendRequest(
            field="quaternion_wxyz",
            expected="every quaternion row has non-zero norm",
            actual="a zero-norm quaternion row",
        )


def validate_write_request(request: WriteRequest, *, num_envs: int) -> WriteReceipt:
    """Validate one write request and return its receipt.

    A backend calls this before touching the engine.  It raises
    :class:`~unigym.backend_contract.errors.InvalidBackendRequest` with the
    offending field and expected/actual values.
    """
    if isinstance(request, JointStateWrite):
        env_ids = normalize_env_ids(request.env_ids, num_envs)
        _validate_name(request.articulation, field="articulation")
        _validate_names(request.joint_names, field="joint_names")
        rows = int(env_ids.shape[0])
        columns = len(request.joint_names)
        _require_matrix(request.position, field="position", rows=rows, columns=columns)
        if request.velocity is not None:
            _require_matrix(request.velocity, field="velocity", rows=rows, columns=columns)
        return WriteReceipt(
            kind=WriteKind.JOINT_STATE,
            env_ids=env_ids,
            requires_on_reset=True,
        )
    if isinstance(request, RootStateWrite):
        env_ids = normalize_env_ids(request.env_ids, num_envs)
        _validate_name(request.name, field="name")
        rows = int(env_ids.shape[0])
        _require_matrix(request.position, field="position", rows=rows, columns=3)
        _require_matrix(
            request.quaternion_wxyz,
            field="quaternion_wxyz",
            rows=rows,
            columns=4,
        )
        _require_matrix(
            request.linear_velocity,
            field="linear_velocity",
            rows=rows,
            columns=3,
        )
        _require_matrix(
            request.angular_velocity,
            field="angular_velocity",
            rows=rows,
            columns=3,
        )
        _require_quaternion_rows(request.quaternion_wxyz)
        return WriteReceipt(
            kind=WriteKind.ROOT_STATE,
            env_ids=env_ids,
            requires_on_reset=True,
        )
    if isinstance(request, ActuatorTargetWrite):
        env_ids = normalize_env_ids(request.env_ids, num_envs)
        _validate_name(request.articulation, field="articulation")
        _validate_names(request.actuator_names, field="actuator_names")
        rows = int(env_ids.shape[0])
        columns = len(request.actuator_names)
        _require_matrix(request.target, field="target", rows=rows, columns=columns)
        return WriteReceipt(
            kind=WriteKind.ACTUATOR_TARGET,
            env_ids=env_ids,
            requires_on_reset=False,
        )
    if isinstance(request, ModelParameterWrite):
        _validate_name(request.name, field="name")
        if not request.fields:
            raise InvalidBackendRequest(
                field="fields",
                expected="a non-empty mapping",
                actual="an empty mapping",
            )
        for key, value in request.fields.items():
            if not isinstance(key, str) or not key:
                raise InvalidBackendRequest(
                    field="fields",
                    expected="non-empty str field names",
                    actual=repr(key),
                )
            if isinstance(value, np.ndarray):
                if value.dtype != np.dtype(np.float64):
                    raise InvalidBackendRequest(
                        field=f"fields[{key!r}]",
                        expected="dtype float64",
                        actual=f"dtype {value.dtype!r}",
                    )
                if not bool(np.isfinite(value).all()):
                    raise InvalidBackendRequest(
                        field=f"fields[{key!r}]",
                        expected="finite values",
                        actual="NaN or Inf present",
                    )
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvalidBackendRequest(
                    field=f"fields[{key!r}]",
                    expected="a float or float64 array",
                    actual=type(value).__name__,
                )
            elif not math.isfinite(float(value)):
                raise InvalidBackendRequest(
                    field=f"fields[{key!r}]",
                    expected="a finite float",
                    actual=repr(value),
                )
        return WriteReceipt(
            kind=WriteKind.MODEL_PARAMETER,
            env_ids=np.arange(num_envs, dtype=np.int64),
            requires_on_reset=True,
        )
    raise InvalidBackendRequest(
        field="request",
        expected="one of the neutral write request types",
        actual=type(request).__name__,
    )
