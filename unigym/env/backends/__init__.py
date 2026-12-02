"""Neutral env composition over the one MuJoCo backend.

This module owns the only construction seam that imports the concrete engine
and :class:`~unigym.env.neutral.NeutralEnv` together.  Importing it stays
engine-free; the engine import happens inside :func:`build_neutral_env`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from unigym.capabilities.traits import known_backends as _runtime_known

if TYPE_CHECKING:
    from unigym.backends.mujoco import MujocoScene
    from unigym.env.neutral import NeutralEnv
    from unigym.env.obs import ObservationConfig
    from unigym.props.base import PropConfig
    from unigym.robots.base import RobotProfile
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.controllers import (
        ArticulationRuntime,
        ControlRuntime,
        ControlSet,
    )
    from unigym.scenes.articulation import ArticulationConfig
    from unigym.scenes.scene_ir import Scene


def known_backends() -> list[str]:
    """Registered canonical backend names (no engine import)."""
    return sorted(_runtime_known())


def build_neutral_articulations(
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


def build_neutral_env(
    *,
    scene: Scene,
    articulations: Sequence[ArticulationConfig],
    profiles: Mapping[str, RobotProfile],
    controls: Sequence[ControlRuntime],
    observations: ObservationConfig,
    decimation: int,
    sim_dt: float,
    num_envs: int = 1,
    pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None = None,
    props: Sequence[PropConfig] = (),
    action_groups: Sequence[OrderedActionGroup] = (),
    control_plan: ControlSet | None = None,
) -> NeutralEnv:
    """Compose the MuJoCo engine and NeutralEnv for one run.

    ``sim_dt`` is written to ``Scene.engine_hints['timestep']`` before the
    scene is compiled, so the backend physics step and the policy clock agree.
    """
    from unigym.backends.mujoco import MujocoBackend, MujocoScene
    from unigym.env.neutral import NeutralEnv

    hints = dict(scene.engine_hints)
    hints["timestep"] = sim_dt
    timed_scene = replace(scene, engine_hints=hints)
    compiled = MujocoScene.from_descriptions(timed_scene, articulations, props)
    backend = MujocoBackend(compiled, num_envs=num_envs)
    runtimes = build_neutral_articulations(compiled, articulations, profiles, num_envs)
    try:
        return NeutralEnv(
            backend,
            articulations=runtimes,
            controls=controls,
            observations=observations,
            decimation=decimation,
            pd_gains=pd_gains,
            action_groups=action_groups,
            control_plan=control_plan,
        )
    except Exception:
        backend.close()
        raise
