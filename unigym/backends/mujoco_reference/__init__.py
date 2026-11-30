"""Minimal MuJoCo reference backend for the neutral backend contract.

The package is a proving ground, not a product backend: it is deliberately not
wired into ``Run``/``Runner``, observations, queries or the existing
``unigym.backends.mujoco.MujocoEnv``.  Import it directly when exercising the
neutral contract against a real ``MjModel``.
"""

from __future__ import annotations

from unigym.backends.mujoco_reference.backend import MujocoReferenceBackend

__all__ = ["MujocoReferenceBackend"]
