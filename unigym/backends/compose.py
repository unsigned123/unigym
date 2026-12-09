"""Composition root: the canonical backend metadata.

:class:`BackendRuntime` is the composition-facing value object: the pure
:class:`~unigym.capabilities.specs.BackendSpec` of one canonical backend.
Only composition code (``run._build``, ``env.backends``) may import this
module; neutral layers use the spec metadata directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from unigym.capabilities.selection import canonical_or_error
from unigym.capabilities.specs import BACKEND_SPECS, BackendSpec

if TYPE_CHECKING:
    from unigym.backend_contract import Backend
    from unigym.props.base import PropConfig
    from unigym.robots.base import RobotProfile
    from unigym.runtime.controllers import ArticulationRuntime
    from unigym.scenes.articulation import ArticulationConfig
    from unigym.scenes.scene_ir import Scene

__all__ = [
    "BackendRuntime",
    "BuiltBackend",
    "backend_runtime",
    "build_backend",
]


@dataclass(frozen=True)
class BackendRuntime:
    """One backend's pure spec."""

    spec: BackendSpec


@dataclass(frozen=True)
class BuiltBackend:
    """One compiled backend plus its neutral runtime articulation descriptors.

    ``backend`` is the sole engine owner.  ``articulations`` are neutral
    build-time descriptors (joint order, defaults, spawn, bodies) consumed by
    the reset writer and the output boundary; they hold no engine handle.
    """

    backend: Backend
    articulations: Mapping[str, ArticulationRuntime]


def backend_runtime(name: str) -> BackendRuntime:
    """Return the composition runtime for canonical backend *name*.

    Raises:
        BackendSelectionError: *name* is not a canonical backend name.
    """
    canonical = canonical_or_error(name)
    return BackendRuntime(spec=BACKEND_SPECS[canonical])


def build_backend(
    *,
    scene: Scene,
    articulations: Sequence[ArticulationConfig],
    profiles: Mapping[str, RobotProfile],
    sim_dt: float,
    num_envs: int = 1,
    props: Sequence[PropConfig] = (),
) -> BuiltBackend:
    """Compile the declared scene and return the sole engine owner.

    ``sim_dt`` is written to ``Scene.engine_hints['timestep']`` before the
    scene is compiled, so the backend physics step and the policy clock agree.
    The concrete engine import stays inside this composition function; the
    module remains importable without MuJoCo or torch.
    """
    from unigym.backends.mujoco import MujocoBackend, MujocoScene
    from unigym.env.backends import build_neutral_articulations

    hints = dict(scene.engine_hints)
    hints["timestep"] = sim_dt
    timed_scene = replace(scene, engine_hints=hints)
    compiled = MujocoScene.from_descriptions(timed_scene, articulations, props)
    backend = MujocoBackend(compiled, num_envs=num_envs)
    try:
        runtimes = build_neutral_articulations(compiled, articulations, profiles, num_envs)
    except Exception:
        backend.close()
        raise
    return BuiltBackend(backend=backend, articulations=runtimes)
