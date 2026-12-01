"""Small frozen neutral payloads for reads that carry optional fields or labels.

The fixed-shape reads return tuples of arrays directly; these records exist only
where a bare tuple would hide an optional member or ordering labels.  They are
plain data owned by the backend and never mutate engine state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract.errors import BackendInvariantError

__all__ = ["CameraFrame", "ContactManifold"]


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """A neutral camera frame ``(N, H, W, 3)`` with optional depth."""

    rgb: NDArray[np.uint8]
    depth: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class ContactManifold:
    """Env-major contact points with the body labels needed to reconstruct each pair.

    ``counts[i]`` gives the number of rows in block ``i``; that block belongs to
    ``env_ids[i]``.  The arrays concatenate blocks in env order and the body
    labels align row by row.  A single-env manifold has ``N == 1``; an empty
    selection has ``N == 0``, zero counts, ``(0, 3)`` arrays and empty labels.
    """

    env_ids: NDArray[np.int64]
    counts: NDArray[np.int64]
    position: NDArray[np.float64]
    normal: NDArray[np.float64]
    force: NDArray[np.float64]
    body_a: tuple[str, ...]
    body_b: tuple[str, ...]

    def __post_init__(self) -> None:
        for field, array in (("env_ids", self.env_ids), ("counts", self.counts)):
            if not isinstance(array, np.ndarray):
                raise BackendInvariantError(
                    f"{field} must be a numpy int64 array, got {type(array).__name__}"
                )
            if array.dtype != np.dtype(np.int64):
                raise BackendInvariantError(f"{field} must be int64, got {array.dtype!r}")
            if array.ndim != 1:
                raise BackendInvariantError(
                    f"{field} must be one-dimensional, got shape {array.shape!r}"
                )
            if not array.flags["C_CONTIGUOUS"]:
                raise BackendInvariantError(f"{field} must be C-contiguous")
        if len(self.counts) != len(self.env_ids):
            raise BackendInvariantError(
                "counts must have one entry per env id, got "
                f"{len(self.counts)} counts for {len(self.env_ids)} ids"
            )
        if np.any(self.counts < 0):
            raise BackendInvariantError(
                f"counts must be non-negative, got {np.array2string(self.counts)}"
            )
        if np.unique(self.env_ids).size != self.env_ids.size:
            raise BackendInvariantError(
                f"env_ids must be duplicate-free, got {np.array2string(self.env_ids)}"
            )
        total = int(self.counts.sum())
        for field, array in (
            ("position", self.position),
            ("normal", self.normal),
            ("force", self.force),
        ):
            if not isinstance(array, np.ndarray):
                raise BackendInvariantError(
                    f"{field} must be a numpy float64 array, got {type(array).__name__}"
                )
            if array.dtype != np.dtype(np.float64):
                raise BackendInvariantError(f"{field} must be float64, got {array.dtype!r}")
            if array.shape != (total, 3):
                raise BackendInvariantError(
                    f"{field} must have shape ({total}, 3), got {array.shape!r}"
                )
            if not array.flags["C_CONTIGUOUS"]:
                raise BackendInvariantError(f"{field} must be C-contiguous")
            if not np.isfinite(array).all():
                raise BackendInvariantError(f"{field} must be finite")
        for field, labels in (("body_a", self.body_a), ("body_b", self.body_b)):
            if not isinstance(labels, tuple):
                raise BackendInvariantError(
                    f"{field} must be a tuple of str, got {type(labels).__name__}"
                )
            if len(labels) != total:
                raise BackendInvariantError(f"{field} must have {total} labels, got {len(labels)}")
            for label in labels:
                if not isinstance(label, str) or not label:
                    raise BackendInvariantError(
                        f"{field} labels must be non-empty str, got {label!r}"
                    )
