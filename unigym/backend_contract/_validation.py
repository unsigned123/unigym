"""Internal validation helpers for neutral backend implementations.

Implementations call these helpers at the method boundary so the contract's
name, shape, dtype, layout, finiteness and quaternion rules are stated once.
This module owns no request/result wrapper and no dispatch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract.errors import InvalidBackendRequest

__all__ = [
    "require_matrix",
    "require_model_fields",
    "require_name",
    "require_names",
    "require_optional_names",
    "require_quaternion_rows",
]


def require_name(name: str, *, field: str) -> str:
    """Return a non-empty string name or raise ``InvalidBackendRequest``."""
    if not isinstance(name, str) or not name:
        raise InvalidBackendRequest(
            field=field,
            expected="a non-empty str",
            actual=repr(name),
        )
    return name


def require_names(names: Sequence[str], *, field: str) -> tuple[str, ...]:
    """Return a non-empty, duplicate-free tuple of non-empty names."""
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise InvalidBackendRequest(
            field=field,
            expected="a non-empty sequence of str names",
            actual=type(names).__name__,
        )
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


def require_optional_names(
    names: Sequence[str] | None,
    *,
    field: str,
) -> tuple[str, ...] | None:
    """Validate optional names; ``None`` means the declared full order."""
    if names is None:
        return None
    return require_names(names, field=field)


def require_matrix(
    value: NDArray[np.float64],
    *,
    field: str,
    rows: int,
    columns: int,
) -> None:
    """Require a finite, C-contiguous ``(rows, columns)`` float64 array."""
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


def require_quaternion_rows(value: NDArray[np.float64], *, field: str) -> None:
    """Reject a quaternion matrix with any zero-norm row."""
    norms = np.linalg.norm(value, axis=1)
    if bool((norms == 0.0).any()):
        raise InvalidBackendRequest(
            field=field,
            expected="every quaternion row has non-zero norm",
            actual="a zero-norm quaternion row",
        )


def require_model_fields(fields: Mapping[str, float | NDArray[np.float64]]) -> None:
    """Require a non-empty mapping of finite float or float64-array fields."""
    if not isinstance(fields, Mapping):
        raise InvalidBackendRequest(
            field="fields",
            expected="a mapping of model fields",
            actual=type(fields).__name__,
        )
    if not fields:
        raise InvalidBackendRequest(
            field="fields",
            expected="a non-empty mapping",
            actual="an empty mapping",
        )
    for key, value in fields.items():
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
