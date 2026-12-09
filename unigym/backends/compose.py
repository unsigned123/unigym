"""Composition root: the canonical backend metadata.

:class:`BackendRuntime` is the composition-facing value object: the pure
:class:`~unigym.capabilities.specs.BackendSpec` of one canonical backend.
Only composition code (``run._build``) imports this module; neutral layers use
the spec metadata directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from unigym.capabilities.selection import canonical_or_error
from unigym.capabilities.specs import BACKEND_SPECS, BackendSpec

if TYPE_CHECKING:
    from unigym.backend_contract import Backend
    from unigym.backends.mujoco import MujocoScene
    from unigym.contact_contract import BackendContactConfig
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
    "build_articulation_runtimes",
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


def build_articulation_runtimes(
    scene: MujocoScene,
    configs: Sequence[ArticulationConfig],
    profiles: Mapping[str, RobotProfile],
    num_envs: int,
) -> dict[str, ArticulationRuntime]:
    """Copy only neutral facts from a compiled scene into runtime descriptors.

    Compiled addresses, ``MjModel`` handles and builder plans never reach the
    runtime.  Engine facts (joint order, q0, root, limits) come from the
    descriptor; authored metadata (spawn, body identity, contacts) comes from
    the config/profile at the composition boundary.
    """
    import torch

    from unigym.robots.base import CanonicalBodyId
    from unigym.runtime.controllers import ArticulationRuntime

    descriptors = scene.articulation_descriptors()
    runtimes: dict[str, ArticulationRuntime] = {}
    for config in configs:
        descriptor = descriptors.get(config.name)
        if descriptor is None:
            raise ValueError(
                f"compiled scene has no articulation {config.name!r}; "
                f"declared: {sorted(descriptors)}"
            )
        profile = profiles.get(config.name)
        limits = descriptor.joint_limits
        if limits is None:
            joint_limits = None
        else:
            lower = torch.as_tensor(limits[0], dtype=torch.float32)
            upper = torch.as_tensor(limits[1], dtype=torch.float32)
            joint_limits = (
                lower.unsqueeze(0).expand(num_envs, -1).clone(),
                upper.unsqueeze(0).expand(num_envs, -1).clone(),
            )
        base_body_id = config.base_body
        if base_body_id is None and profile is not None and profile.base_body:
            base_body_id = CanonicalBodyId(profile.base_body)
        foot_bodies = config.foot_bodies
        if foot_bodies is None:
            foot_bodies = () if profile is None else profile.foot_bodies
        body_sets = config.body_sets
        if body_sets is None:
            body_sets = {} if profile is None else profile.body_sets
        runtimes[config.name] = ArticulationRuntime(
            name=config.name,
            model=config.model,
            root="free" if descriptor.root_body is not None else "fixed",
            joint_names=tuple(descriptor.joint_names),
            q0=torch.as_tensor(descriptor.default_joint_positions, dtype=torch.float32),
            foot_bodies=tuple(foot_bodies),
            spawn=config.spawn,
            base_body=descriptor.root_body or "",
            base_body_id=base_body_id,
            body_sets=body_sets,
            joint_pos_limits=joint_limits,
            contacts=config.contacts,
            profile=profile,
        )
    return runtimes


def build_backend(
    *,
    scene: Scene,
    articulations: Sequence[ArticulationConfig],
    profiles: Mapping[str, RobotProfile],
    sim_dt: float,
    num_envs: int = 1,
    props: Sequence[PropConfig] = (),
    contact: BackendContactConfig | None = None,
) -> BuiltBackend:
    """Compile the declared scene and return the sole engine owner.

    ``sim_dt`` is written to ``Scene.engine_hints['timestep']`` before the
    scene is compiled, so the backend physics step and the policy clock agree.
    The concrete engine import stays inside this composition function; the
    module remains importable without MuJoCo or torch.
    """
    from unigym.backends.mujoco import MujocoBackend, MujocoScene

    hints = dict(scene.engine_hints)
    hints["timestep"] = sim_dt
    timed_scene = replace(scene, engine_hints=hints)
    compiled = MujocoScene.from_descriptions(timed_scene, articulations, props)
    backend = MujocoBackend(compiled, num_envs=num_envs, contact=contact)
    try:
        runtimes = build_articulation_runtimes(compiled, articulations, profiles, num_envs)
    except Exception:
        backend.close()
        raise
    return BuiltBackend(backend=backend, articulations=runtimes)
