"""Env backend composition (engine imports lazy via the bindings table).

Canonical names, the build-name spelling and the pure spec metadata live in
:mod:`unigym.capabilities`; the lazy env factory comes from
:mod:`unigym.backends.compose`.  This module keeps only the build face
(``build_env_backend``) and the PEP 562 materialization of
``BACKEND_REGISTRY``; importing it never imports an engine (the factories
perform those imports on first use).

Usage (collect.py):

    from unigym.env.backends import build_env_backend
    env = build_env_backend(cfg["env"]["backend"],  # required canonical name
                            robot_profile=profile, adapter=adapter, ...)

There is no default backend: the caller must pass one of the canonical
registry names (``mujoco`` / ``mjwarp`` / ``isaaclab2`` /
``isaaclab3_physx`` / ``isaaclab3_newton``).
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from unigym.backends.compose import backend_runtime
from unigym.capabilities.traits import build_name, known_backends as _runtime_known

if TYPE_CHECKING:
    from unigym.backends.mujoco_next import MujocoScene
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

    from .base import EnvBackend


def known_backends() -> list[str]:
    """Registered canonical backend names (no engine import)."""
    return sorted(_runtime_known())


def _env_class(name: str) -> type:
    """Resolve *name*'s env class through the composition bindings (lazy)."""
    env_class = backend_runtime(name).bindings.env_class
    if env_class is None:
        raise ValueError(f"env backend {name!r} declares no env_class factory")
    return env_class()


def __getattr__(name: str) -> Any:
    if name == "BACKEND_REGISTRY":
        # materialized {canonical name: env class} — imports every backend
        registry = {key: _env_class(key) for key in _runtime_known()}
        globals()["BACKEND_REGISTRY"] = registry
        return registry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + ["BACKEND_REGISTRY"])


def build_env_backend(name: str, **kwargs: object) -> EnvBackend:
    """Build a collection backend by canonical registry name.

    *name* is required (no default).  The registry's :func:`build_name`
    validates the canonical spelling only; it performs no probing.

    Order of operations (before any sim state exists):
      1. canonical-name validation (unknown/non-canonical -> ``ValueError``);
      2. capability gate: a yaml/adapter request for a capability the backend
         lacks -> ``NotImplementedError``;
      3. construct the backend env class with the caller's kwargs;
      4. :func:`unigym.env.backends.base.assert_backend_contract`
         structural validation (contract violation -> ``BackendContractError``).
    """
    from .base import assert_backend_contract, gate_capabilities

    canonical = build_name(name)
    env_cls = _env_class(canonical)
    mod = sys.modules.get(env_cls.__module__) or importlib.import_module(env_cls.__module__)
    caps = getattr(mod, "BACKEND_CAPABILITIES", None)
    if caps is not None:
        gate_capabilities(canonical, caps, kwargs, num_envs=kwargs.get("num_envs"))
    env = env_cls(**kwargs)
    assert_backend_contract(env)
    return cast("EnvBackend", env)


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
    from unigym.backends.mujoco_next import MujocoBackend, MujocoScene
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
