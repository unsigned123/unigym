"""Small frozen neutral payloads for reads that carry optional fields or labels.

The fixed-shape reads return tuples of arrays directly; these records exist only
where a bare tuple would hide an optional member or ordering labels.  They are
plain data owned by the backend and never mutate engine state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["CameraFrame"]


@dataclass(frozen=True, slots=True)
class CameraFrame:
    """A neutral camera frame ``(N, H, W, 3)`` with optional depth."""

    rgb: NDArray[np.uint8]
    depth: NDArray[np.float64] | None = None
