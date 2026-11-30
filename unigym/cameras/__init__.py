"""cameras: config-selected multi-camera obs system.

Public surface:

* :func:`build_camera_manager` — collect.py entry point; builds a
  :class:`CameraManager` from the yaml ``cameras:`` section + the run's
  ``observations.camera`` selection.
* :class:`CameraManager` — key space ``cam/<name>/<rgb|depth>``, interval
  sampling, placeholder fallback frames.
* :class:`cameras.base.CameraRigConfig` — yaml-declarable camera rig spec.

The package is numpy/torch-only at import time; every isaaclab import is
lazy (inside ``backends/isaaclab2/cameras`` / rig scene methods), mirroring the
``robots/`` convention.  Contract docs: ``docs/contracts/camera_contract.md``.
"""

from __future__ import annotations

from .base import CameraRig, CameraRigConfig, depth_key, rgb_key
from .manager import CameraManager, build_camera_manager

__all__ = [
    "CameraManager",
    "CameraRig",
    "CameraRigConfig",
    "build_camera_manager",
    "depth_key",
    "rgb_key",
]
