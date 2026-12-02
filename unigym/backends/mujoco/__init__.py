"""Minimal MuJoCo backend (``mujoco``) for the neutral backend contract.

The package is a proving ground, not a product backend: it is deliberately not
wired into ``Run``/``Runner``, observations, queries or the existing
``unigym.backends.mujoco.MujocoEnv``.  Import it directly when exercising the
neutral contract against a real compiled scene.

Construction goes through :meth:`MujocoScene.from_descriptions`, which builds a
compiled scene from the neutral ``Scene`` + ``ArticulationConfig`` authoring
data.  The private ``_MjSpecBuilder`` is deliberately not re-exported.
"""

from __future__ import annotations

from unigym.backends.mujoco.articulation import MujocoArticulation
from unigym.backends.mujoco.backend import MujocoBackend
from unigym.backends.mujoco.native_actuator import MujocoNativeActuatorConfig
from unigym.backends.mujoco.prop import MujocoProp
from unigym.backends.mujoco.scene import (
    MujocoScene,
    UnsupportedSceneFeature,
)

__all__ = [
    "MujocoArticulation",
    "MujocoBackend",
    "MujocoNativeActuatorConfig",
    "MujocoProp",
    "MujocoScene",
    "UnsupportedSceneFeature",
]
