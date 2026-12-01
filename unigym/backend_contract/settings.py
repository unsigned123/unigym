"""Backend identity, env shape and neutral env-id normalization.

``settings.py`` owns the env-id domain because it already owns ``num_envs``.
The result is always a CPU ``int64`` array; no tensor or device object crosses
the contract.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract.errors import (
    BackendInvariantError,
    InvalidBackendRequest,
)

__all__ = ["BackendSettings", "EnvIds", "normalize_env_ids"]

EnvIds = NDArray[np.int64]


def normalize_env_ids(
    env_ids: EnvIds | Sequence[int] | None,
    num_envs: int,
    *,
    multi_env: bool = False,
    field: str = "env_ids",
) -> EnvIds:
    """Return CPU ``int64`` env ids for a request, preserving order.

    ``None`` selects every env as ``arange(num_envs)``.  Explicit ids keep their
    given order and must be duplicate-free, one-dimensional, integer and in
    ``[0, num_envs)``.  Strings, bytes, floats, bools, objects and 2-D inputs
    are rejected.

    A single-env backend (``multi_env=False``) accepts only ``None`` or ``[0]``
    and cannot be combined with ``num_envs > 1``; an empty selection is
    rejected.  Optional backends (``multi_env=True``) accept any order-preserving
    duplicate-free subset, including the empty no-op.
    """
    if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
        raise BackendInvariantError(f"num_envs must be an int >= 1, got {num_envs!r}")
    if not multi_env and num_envs != 1:
        raise BackendInvariantError(f"multi_env=False requires num_envs == 1, got {num_envs!r}")
    if env_ids is None:
        return np.arange(num_envs, dtype=np.int64)
    if isinstance(env_ids, (str, bytes)):
        raise InvalidBackendRequest(
            field=field,
            expected="a 1-D sequence of integer env ids or None",
            actual=repr(env_ids),
        )
    array = np.asarray(env_ids)
    if array.ndim == 1 and array.size == 0:
        if not multi_env:
            raise InvalidBackendRequest(
                field=field,
                expected="None or [0] for a single-env backend",
                actual=np.array2string(array),
            )
        return np.empty(0, dtype=np.int64)
    if array.ndim != 1:
        raise InvalidBackendRequest(
            field=field,
            expected="a 1-D integer array",
            actual=f"shape {array.shape!r}",
        )
    if array.dtype.kind not in ("i", "u"):
        raise InvalidBackendRequest(
            field=field,
            expected="an integer array",
            actual=f"dtype {array.dtype!r}",
        )
    if int(array.min()) < 0 or int(array.max()) >= num_envs:
        raise InvalidBackendRequest(
            field=field,
            expected=f"ids in [0, {num_envs})",
            actual=np.array2string(array),
        )
    if np.unique(array).size != array.size:
        raise InvalidBackendRequest(
            field=field,
            expected="duplicate-free env ids",
            actual=np.array2string(array),
        )
    if not multi_env:
        if array.size != 1 or int(array[0]) != 0:
            raise InvalidBackendRequest(
                field=field,
                expected="None or [0] for a single-env backend",
                actual=np.array2string(array),
            )
    return np.array(array, dtype=np.int64, copy=True, order="C")


@dataclass(frozen=True, slots=True)
class BackendSettings:
    """Immutable backend identity, env shape and physics step."""

    name: str
    num_envs: int
    physics_dt: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise BackendInvariantError(
                f"name must be a non-empty str, got {type(self.name).__name__}"
            )
        if not self.name or self.name.strip() != self.name:
            raise BackendInvariantError(
                f"name must be non-empty without surrounding whitespace, " f"got {self.name!r}"
            )
        if (
            isinstance(self.num_envs, bool)
            or not isinstance(self.num_envs, int)
            or self.num_envs < 1
        ):
            raise BackendInvariantError(f"num_envs must be an int >= 1, got {self.num_envs!r}")
        if isinstance(self.physics_dt, bool) or not isinstance(self.physics_dt, (int, float)):
            raise BackendInvariantError(
                f"physics_dt must be a finite number > 0, got " f"{type(self.physics_dt).__name__}"
            )
        physics_dt = float(self.physics_dt)
        if not math.isfinite(physics_dt) or physics_dt <= 0.0:
            raise BackendInvariantError(f"physics_dt must be finite and > 0, got {physics_dt!r}")
        object.__setattr__(self, "physics_dt", physics_dt)

    @property
    def env_ids(self) -> EnvIds:
        """Every env id in ascending order as CPU ``int64``."""
        return np.arange(self.num_envs, dtype=np.int64)
