"""Neutral read selectors, results and the pure result validator.

A read request selects one :class:`ReadKind`, optional env ids, an entity target
and optional sub-selector fields.  A read result carries the normalized ids, the
required arrays and JSON-only metadata.  ``validate_read_result`` checks shapes,
dtypes, finiteness, env-row order and contiguity without touching an engine.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from unigym._typing import JsonValue
from unigym.backend_contract.errors import BackendInvariantError
from unigym.backend_contract.settings import EnvIds

__all__ = [
    "READ_REQUIRED_KEYS",
    "ReadKind",
    "ReadRequest",
    "ReadResult",
    "validate_read_result",
]


class ReadKind(StrEnum):
    """The neutral quantities a backend can read."""

    JOINT_STATE = "joint_state"
    ROOT_STATE = "root_state"
    BODY_POSE = "body_pose"
    SITE_POSE = "site_pose"
    COM_STATE = "com_state"
    CAMERA_FRAME = "camera_frame"
    CONTACT_MANIFOLD = "contact_manifold"
    JACOBIAN = "jacobian"
    GEOMETRY = "geometry"


@dataclass(frozen=True, slots=True)
class ReadRequest:
    """A frozen neutral read selector."""

    kind: ReadKind
    env_ids: EnvIds | None = None
    target: str | None = None
    fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReadResult:
    """Frozen neutral read output: arrays, normalized ids and JSON meta.

    The ``values`` and ``meta`` mappings are frozen at construction so callers
    cannot add or remove backend-owned entries.
    """

    kind: ReadKind
    env_ids: EnvIds
    values: Mapping[str, NDArray[np.float64] | NDArray[np.uint8]]
    meta: Mapping[str, JsonValue]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))
        object.__setattr__(self, "meta", MappingProxyType(dict(self.meta)))


READ_REQUIRED_KEYS: Mapping[ReadKind, tuple[str, ...]] = MappingProxyType(
    {
        ReadKind.JOINT_STATE: ("position", "velocity"),
        ReadKind.ROOT_STATE: (
            "position",
            "quaternion_wxyz",
            "linear_velocity",
            "angular_velocity",
        ),
        ReadKind.BODY_POSE: ("position", "quaternion_wxyz"),
        ReadKind.SITE_POSE: ("position", "quaternion_wxyz"),
        ReadKind.COM_STATE: ("position", "linear_velocity"),
        ReadKind.CAMERA_FRAME: ("rgb",),
        ReadKind.CONTACT_MANIFOLD: ("position", "normal", "force"),
        ReadKind.JACOBIAN: ("jacobian",),
        ReadKind.GEOMETRY: (),
    }
)


def _check_array(
    values: Mapping[str, NDArray[np.float64] | NDArray[np.uint8]],
    kind: ReadKind,
    key: str,
    *,
    dtype: type[np.float64] | type[np.uint8],
    ndim: int,
    leading: int | None,
    trailing: tuple[int, ...] | None,
    finite: bool,
) -> NDArray[np.float64] | NDArray[np.uint8]:
    array = values[key]
    expected_dtype = np.dtype(dtype)
    if not isinstance(array, np.ndarray):
        raise BackendInvariantError(
            f"{kind.value} result key {key!r} must be a numpy array, got " f"{type(array).__name__}"
        )
    if array.dtype != expected_dtype:
        raise BackendInvariantError(
            f"{kind.value} result key {key!r} must have dtype "
            f"{expected_dtype!r}, got {array.dtype!r}"
        )
    if array.ndim != ndim:
        raise BackendInvariantError(
            f"{kind.value} result key {key!r} must be {ndim}-D, got " f"{array.ndim}-D"
        )
    if leading is not None and int(array.shape[0]) != leading:
        raise BackendInvariantError(
            f"{kind.value} result key {key!r} must have {leading} env rows, got "
            f"{int(array.shape[0])}"
        )
    if trailing is not None and tuple(array.shape[1:]) != trailing:
        raise BackendInvariantError(
            f"{kind.value} result key {key!r} must have trailing shape "
            f"{trailing}, got {tuple(array.shape[1:])}"
        )
    if not bool(array.flags["C_CONTIGUOUS"]):
        raise BackendInvariantError(f"{kind.value} result key {key!r} must be C-contiguous")
    if finite and not bool(np.isfinite(array).all()):
        raise BackendInvariantError(
            f"{kind.value} result key {key!r} must contain only finite values"
        )
    return array


def validate_read_result(
    result: ReadResult,
    *,
    expected_env_ids: EnvIds | None = None,
) -> None:
    """Validate a read result's ids, keys, shapes, dtypes and finiteness.

    This is the pure conformance checker used by fakes and tests; a real backend
    may call it in a debug build.  It raises
    :class:`~unigym.backend_contract.errors.BackendInvariantError` naming the
    kind, key and mismatch.
    """
    kind = result.kind
    if not isinstance(kind, ReadKind):
        raise BackendInvariantError(f"read result kind must be a ReadKind, got {kind!r}")
    env_ids = result.env_ids
    if (
        not isinstance(env_ids, np.ndarray)
        or env_ids.dtype != np.dtype(np.int64)
        or env_ids.ndim != 1
    ):
        raise BackendInvariantError(f"{kind.value} result env_ids must be a 1-D int64 array")
    if not bool(env_ids.flags["C_CONTIGUOUS"]):
        raise BackendInvariantError(f"{kind.value} result env_ids must be C-contiguous")
    if expected_env_ids is not None and not np.array_equal(env_ids, expected_env_ids):
        raise BackendInvariantError(
            f"{kind.value} result env_ids {env_ids.tolist()!r} do not match "
            f"request ids {expected_env_ids.tolist()!r}"
        )
    count = int(env_ids.shape[0])
    values = result.values
    for key in READ_REQUIRED_KEYS[kind]:
        if key not in values:
            raise BackendInvariantError(f"{kind.value} result is missing required key {key!r}")

    if kind is ReadKind.JOINT_STATE:
        position = _check_array(
            values,
            kind,
            "position",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=None,
            finite=True,
        )
        velocity = _check_array(
            values,
            kind,
            "velocity",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=None,
            finite=True,
        )
        if position.shape[1] != velocity.shape[1]:
            raise BackendInvariantError(
                f"{kind.value} position and velocity column counts differ: "
                f"{int(position.shape[1])} != {int(velocity.shape[1])}"
            )
    elif kind is ReadKind.ROOT_STATE:
        _check_array(
            values,
            kind,
            "position",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(3,),
            finite=True,
        )
        _check_array(
            values,
            kind,
            "quaternion_wxyz",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(4,),
            finite=True,
        )
        _check_array(
            values,
            kind,
            "linear_velocity",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(3,),
            finite=True,
        )
        _check_array(
            values,
            kind,
            "angular_velocity",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(3,),
            finite=True,
        )
    elif kind is ReadKind.BODY_POSE or kind is ReadKind.SITE_POSE:
        _check_array(
            values,
            kind,
            "position",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(3,),
            finite=True,
        )
        _check_array(
            values,
            kind,
            "quaternion_wxyz",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(4,),
            finite=True,
        )
    elif kind is ReadKind.COM_STATE:
        _check_array(
            values,
            kind,
            "position",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(3,),
            finite=True,
        )
        _check_array(
            values,
            kind,
            "linear_velocity",
            dtype=np.float64,
            ndim=2,
            leading=count,
            trailing=(3,),
            finite=True,
        )
    elif kind is ReadKind.CAMERA_FRAME:
        rgb = _check_array(
            values,
            kind,
            "rgb",
            dtype=np.uint8,
            ndim=4,
            leading=count,
            trailing=None,
            finite=False,
        )
        if rgb.shape[3] != 3:
            raise BackendInvariantError(
                f"{kind.value} result key 'rgb' must have 3 colour channels, got "
                f"{int(rgb.shape[3])}"
            )
        if "depth" in values:
            _check_array(
                values,
                kind,
                "depth",
                dtype=np.float64,
                ndim=3,
                leading=count,
                trailing=None,
                finite=True,
            )
    elif kind is ReadKind.CONTACT_MANIFOLD:
        for key in ("position", "normal", "force"):
            _check_array(
                values,
                kind,
                key,
                dtype=np.float64,
                ndim=2,
                leading=None,
                trailing=(3,),
                finite=True,
            )
    elif kind is ReadKind.JACOBIAN:
        jacobian = _check_array(
            values,
            kind,
            "jacobian",
            dtype=np.float64,
            ndim=3,
            leading=count,
            trailing=None,
            finite=True,
        )
        if jacobian.shape[1] != 6:
            raise BackendInvariantError(
                f"{kind.value} result key 'jacobian' must have 6 rows, got "
                f"{int(jacobian.shape[1])}"
            )
    elif kind is ReadKind.GEOMETRY:
        if "distance" in values:
            _check_array(
                values,
                kind,
                "distance",
                dtype=np.float64,
                ndim=1,
                leading=count,
                trailing=None,
                finite=True,
            )
        elif "aabb" in values:
            _check_array(
                values,
                kind,
                "aabb",
                dtype=np.float64,
                ndim=2,
                leading=count,
                trailing=(6,),
                finite=True,
            )
        else:
            raise BackendInvariantError(f"{kind.value} result needs a 'distance' or 'aabb' array")
