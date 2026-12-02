"""Neutral, engine-free camera contract (``CONTRACT_API_VERSION = 1``).

``CameraConfig`` describes camera intrinsics and mount-local extrinsics only.
This package is a pure leaf: it imports no ``unigym`` module, engine, backend or
renderer.  Declaring containers enforce mount presence at construction: world
cameras have ``body=None`` and body cameras name a mount body.  Body membership,
cross-owner mounts and global camera-name uniqueness need the compiled body tree
and stay with the builder.  The legacy ``unigym.cameras`` stack stays live until
the neutral contract is proven; import this class by its package-qualified name
to keep it distinct from the old ``unigym.cameras.config.CameraConfig``.
"""

from __future__ import annotations

from unigym.camera_contract.capabilities import RendererCapabilities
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
    "RendererCapabilities",
    "validate_cameras",
]
