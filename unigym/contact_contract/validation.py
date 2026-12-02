"""Validation helpers for the neutral contact contract.

This module is the single owner of the record and config invariants used by
:mod:`unigym.contact_contract.data`.  It imports only the standard library and
numpy; it never imports an engine, a backend or another ``unigym`` package.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "ContactContractError",
    "require_body_match",
    "require_bool",
    "require_bool_mask",
    "require_counts",
    "require_env_ids",
    "require_float64_matrix",
    "require_float64_vector",
    "require_name",
    "require_name_rows",
    "require_names",
    "require_non_negative_int",
    "require_optional_float64_matrix",
    "require_optional_float64_vector",
    "require_optional_name_rows",
    "require_optional_positive_int",
    "require_point_ids",
    "require_positive_float",
    "require_positive_int",
]


class ContactContractError(ValueError):
    """A contact-contract invariant failed, naming field, expected and actual."""

    def __init__(self, *, field: str, expected: str, actual: str) -> None:
        self.field = field
        self.expected = expected
        self.actual = actual
        super().__init__(f"{field}: expected {expected}, got {actual}")


def _describe(value: object) -> str:
    """Return a short actual-value description for an error message."""
    if isinstance(value, np.ndarray):
        return f"ndarray(dtype={value.dtype}, shape={value.shape})"
    return f"{type(value).__name__}({value!r})"


def require_bool(value: object, *, field: str) -> bool:
    """Return ``value`` as an exact ``bool`` or raise ``ContactContractError``."""
    if type(value) is not bool:
        raise ContactContractError(field=field, expected="bool", actual=type(value).__name__)
    return value


def require_body_match(value: object, *, field: str) -> str:
    """Return ``"any"`` or ``"both"``; reject every other value."""
    if not isinstance(value, str) or value not in ("any", "both"):
        raise ContactContractError(
            field=field,
            expected='"any" or "both"',
            actual=_describe(value),
        )
    return value


def require_positive_float(value: object, *, field: str) -> float:
    """Return a finite float > 0; reject bool and non-numeric values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContactContractError(
            field=field,
            expected="a finite positive float",
            actual=_describe(value),
        )
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ContactContractError(
            field=field,
            expected="a finite positive float",
            actual=repr(number),
        )
    return number


def _require_int(value: object, *, field: str) -> int:
    """Return ``value`` as a builtin ``int`` (never a ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContactContractError(field=field, expected="int", actual=type(value).__name__)
    return value


def require_non_negative_int(value: object, *, field: str) -> int:
    """Return ``value`` as an ``int`` greater than or equal to zero."""
    number = _require_int(value, field=field)
    if number < 0:
        raise ContactContractError(field=field, expected=">= 0", actual=repr(number))
    return number


def require_positive_int(value: object, *, field: str) -> int:
    """Return ``value`` as an ``int`` greater than zero."""
    number = _require_int(value, field=field)
    if number <= 0:
        raise ContactContractError(field=field, expected="> 0", actual=repr(number))
    return number


def require_optional_positive_int(value: object, *, field: str) -> int | None:
    """Return ``None`` or a positive ``int``."""
    if value is None:
        return None
    return require_positive_int(value, field=field)


def require_name(value: object, *, field: str) -> str:
    """Return a non-empty, already-trimmed ``str``."""
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ContactContractError(
            field=field,
            expected="non-empty trimmed str",
            actual=_describe(value),
        )
    return value


def require_names(value: object, *, field: str, allow_empty: bool = False) -> tuple[str, ...]:
    """Return a duplicate-free tuple of names in request order."""
    if not isinstance(value, tuple):
        raise ContactContractError(
            field=field,
            expected="tuple of names",
            actual=type(value).__name__,
        )
    if not value and not allow_empty:
        raise ContactContractError(
            field=field,
            expected="non-empty tuple of names",
            actual="()",
        )
    names = tuple(require_name(entry, field=field) for entry in value)
    if len(set(names)) != len(names):
        raise ContactContractError(
            field=field,
            expected="duplicate-free names",
            actual=repr(names),
        )
    return names


def require_name_rows(value: object, *, field: str, rows: int) -> tuple[str, ...]:
    """Return a tuple of exactly ``rows`` names."""
    if not isinstance(value, tuple):
        raise ContactContractError(
            field=field,
            expected=f"tuple of {rows} names",
            actual=type(value).__name__,
        )
    if len(value) != rows:
        raise ContactContractError(
            field=field,
            expected=f"{rows} name entries",
            actual=f"{len(value)} entries",
        )
    return tuple(require_name(entry, field=field) for entry in value)


def require_optional_name_rows(
    value: object, *, field: str, rows: int
) -> tuple[str | None, ...] | None:
    """Return ``None`` or a row-aligned tuple of names and ``None`` entries."""
    if value is None:
        return None
    if not isinstance(value, tuple):
        raise ContactContractError(
            field=field,
            expected=f"None or tuple of {rows} optional names",
            actual=type(value).__name__,
        )
    if len(value) != rows:
        raise ContactContractError(
            field=field,
            expected=f"{rows} name entries",
            actual=f"{len(value)} entries",
        )
    validated: list[str | None] = []
    for entry in value:
        if entry is None:
            validated.append(None)
        else:
            validated.append(require_name(entry, field=field))
    return tuple(validated)


def _require_int64_vector(value: object, *, field: str) -> NDArray[np.int64]:
    """Return a one-dimensional, C-contiguous ``int64`` array."""
    if not isinstance(value, np.ndarray):
        raise ContactContractError(
            field=field,
            expected="numpy.ndarray",
            actual=type(value).__name__,
        )
    if value.dtype != np.dtype(np.int64):
        raise ContactContractError(
            field=field,
            expected="int64",
            actual=str(value.dtype),
        )
    if value.ndim != 1:
        raise ContactContractError(
            field=field,
            expected="one-dimensional",
            actual=f"shape {value.shape}",
        )
    if not value.flags["C_CONTIGUOUS"]:
        raise ContactContractError(
            field=field,
            expected="C-contiguous",
            actual="strided view",
        )
    return value


def require_env_ids(value: object, *, field: str = "env_ids") -> NDArray[np.int64]:
    """Return duplicate-free ``int64`` env ids; empty is valid."""
    env_ids = _require_int64_vector(value, field=field)
    if np.unique(env_ids).size != env_ids.size:
        raise ContactContractError(
            field=field,
            expected="duplicate-free env ids",
            actual=np.array2string(env_ids),
        )
    return env_ids


def require_counts(value: object, *, field: str, env_count: int) -> NDArray[np.int64]:
    """Return per-env non-negative ``int64`` counts of length ``env_count``."""
    counts = _require_int64_vector(value, field=field)
    if len(counts) != env_count:
        raise ContactContractError(
            field=field,
            expected=f"{env_count} counts",
            actual=f"{len(counts)} counts",
        )
    if np.any(counts < 0):
        raise ContactContractError(
            field=field,
            expected="non-negative counts",
            actual=np.array2string(counts),
        )
    return counts


def require_point_ids(value: object, *, field: str, counts: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return non-negative point ids unique within each env block."""
    point_id = _require_int64_vector(value, field=field)
    total = int(counts.sum())
    if len(point_id) != total:
        raise ContactContractError(
            field=field,
            expected=f"{total} point ids",
            actual=f"{len(point_id)} ids",
        )
    if np.any(point_id < 0):
        raise ContactContractError(
            field=field,
            expected="non-negative point ids",
            actual=np.array2string(point_id),
        )
    offset = 0
    for count in counts.tolist():
        end = offset + int(count)
        block = point_id[offset:end]
        if np.unique(block).size != block.size:
            raise ContactContractError(
                field=field,
                expected="unique point ids within each env block",
                actual=f"duplicate in rows {offset}:{end}",
            )
        offset = end
    return point_id


def require_bool_mask(value: object, *, field: str, rows: int, columns: int) -> NDArray[np.bool_]:
    """Return a C-contiguous ``bool_`` mask of shape ``(rows, columns)``."""
    if not isinstance(value, np.ndarray):
        raise ContactContractError(
            field=field,
            expected="numpy.ndarray",
            actual=type(value).__name__,
        )
    if value.dtype != np.dtype(np.bool_):
        raise ContactContractError(
            field=field,
            expected="bool_",
            actual=str(value.dtype),
        )
    if value.shape != (rows, columns):
        raise ContactContractError(
            field=field,
            expected=f"shape ({rows}, {columns})",
            actual=f"shape {value.shape}",
        )
    if not value.flags["C_CONTIGUOUS"]:
        raise ContactContractError(
            field=field,
            expected="C-contiguous",
            actual="strided view",
        )
    return value


def _require_float64_array(
    value: object, *, field: str, shape: tuple[int, ...]
) -> NDArray[np.float64]:
    """Return a finite, C-contiguous ``float64`` array of exact ``shape``."""
    if not isinstance(value, np.ndarray):
        raise ContactContractError(
            field=field,
            expected="numpy.ndarray",
            actual=type(value).__name__,
        )
    if value.dtype != np.dtype(np.float64):
        raise ContactContractError(
            field=field,
            expected="float64",
            actual=str(value.dtype),
        )
    if value.shape != shape:
        raise ContactContractError(
            field=field,
            expected=f"shape {shape}",
            actual=f"shape {value.shape}",
        )
    if not value.flags["C_CONTIGUOUS"]:
        raise ContactContractError(
            field=field,
            expected="C-contiguous",
            actual="strided view",
        )
    if not np.isfinite(value).all():
        raise ContactContractError(
            field=field,
            expected="finite values",
            actual="non-finite entry",
        )
    return value


def _require_float64_cube(
    value: object, *, field: str, rows: int, columns: int, depth: int
) -> NDArray[np.float64]:
    """Return a finite, C-contiguous ``float64`` array of shape ``(rows, columns, depth)``."""
    return _require_float64_array(value, field=field, shape=(rows, columns, depth))


def require_float64_vector(value: object, *, field: str, rows: int) -> NDArray[np.float64]:
    """Return a finite, C-contiguous ``float64`` vector of length ``rows``."""
    return _require_float64_array(value, field=field, shape=(rows,))


def require_optional_float64_vector(
    value: object, *, field: str, rows: int
) -> NDArray[np.float64] | None:
    """Return ``None`` or a finite, C-contiguous ``float64`` vector."""
    if value is None:
        return None
    return require_float64_vector(value, field=field, rows=rows)


def require_float64_matrix(
    value: object, *, field: str, rows: int, columns: int
) -> NDArray[np.float64]:
    """Return a finite, C-contiguous ``float64`` matrix of ``(rows, columns)``."""
    return _require_float64_array(value, field=field, shape=(rows, columns))


def require_optional_float64_matrix(
    value: object, *, field: str, rows: int, columns: int
) -> NDArray[np.float64] | None:
    """Return ``None`` or a finite, C-contiguous ``float64`` matrix."""
    if value is None:
        return None
    return require_float64_matrix(value, field=field, rows=rows, columns=columns)
