"""Neutral, engine-free camera contract (``CONTRACT_API_VERSION = 1``).

``CameraConfig`` describes camera intrinsics and mount-local extrinsics only.
This package is a pure leaf: it imports no ``unigym`` module, engine, backend or
renderer.  The legacy ``unigym.cameras`` stack stays live until the neutral
contract is proven; import this class by its package-qualified name to keep it
distinct from the old ``unigym.cameras.config.CameraConfig``.
"""

from __future__ import annotations

from unigym.camera_contract.config import (
    CAMERA_STREAMS,
    CameraConfig,
    CameraStream,
    validate_cameras,
)

CONTRACT_API_VERSION = 1

__all__ = [
    "CAMERA_STREAMS",
    "CONTRACT_API_VERSION",
    "CameraConfig",
    "CameraStream",
    "validate_cameras",
]
