"""Stdlib-only MuJoCo version probe.

The retired multi-engine probes (Isaac Lab, MuJoCo Warp, Newton, Warp) were
removed with the single-backend cutover.  The probe is side-effect free at
import time and uses only the standard library.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re

__all__ = ["mujoco_version"]


def _dist_version(dist: str) -> tuple[int, int] | None:
    """(major, minor) of an installed distribution, else None."""
    try:
        raw = importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None
    nums = re.findall(r"\d+", raw)
    if len(nums) >= 2:
        return (int(nums[0]), int(nums[1]))
    if len(nums) == 1:
        return (int(nums[0]), 0)
    return None


def _import_version(module: str) -> tuple[int, int] | None:
    """Fallback probe: guarded import + ``__version__``."""
    try:
        mod = importlib.import_module(module)
    except Exception:  # noqa: BLE001 — any failure means "not usable here"
        return None
    raw = getattr(mod, "__version__", None)
    if not raw:
        return None
    nums = re.findall(r"\d+", str(raw))
    if len(nums) >= 2:
        return (int(nums[0]), int(nums[1]))
    return None


def mujoco_version() -> tuple[int, int] | None:
    """Return the MuJoCo (major, minor) version probe."""
    return _dist_version("mujoco") or _import_version("mujoco")
