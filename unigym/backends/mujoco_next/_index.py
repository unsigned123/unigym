"""Model id, address and joint-name helpers for the compiled MuJoCo scene.

This private module owns the low-level bridge from neutral names to compiled
``MjModel`` ids/addresses and the shared name/vector validators used by the
articulation and prop descriptors.  It never holds per-entity policy.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import mujoco
import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import (
    BackendInvariantError,
    InvalidBackendRequest,
    UnknownEntityError,
)

__all__: list[str] = []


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


def _require_id_map(
    ids: Mapping[str, int],
    *,
    names: Sequence[str],
    field: str,
) -> Mapping[str, int]:
    """Validate a name-to-compiled-id map against one descriptor's names."""
    result = dict(ids)
    bad_keys = [key for key in result if not isinstance(key, str) or not key]
    if bad_keys:
        raise BackendInvariantError(f"{field} keys must be non-empty str names, got {bad_keys!r}")
    missing = sorted(set(names) - set(result))
    extra = sorted(set(result) - set(names))
    if missing or extra:
        raise BackendInvariantError(
            f"{field} keys disagree with the declared names "
            f"(missing={missing!r}, extra={extra!r})"
        )
    for key, value in result.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise BackendInvariantError(f"{field}[{key!r}] must be an int >= 0, got {value!r}")
    return MappingProxyType(result)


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


def _object_id(model: mujoco.MjModel, objtype: int, name: str, *, kind: str) -> int:
    """Resolve a required named MuJoCo object and fail fast when absent."""
    object_id = int(mujoco.mj_name2id(model, objtype, name))
    if object_id < 0:
        raise BackendInvariantError(
            f"compiled scene is missing {kind} {name!r}; the builder's declared "
            "names and the compiled model disagree"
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
