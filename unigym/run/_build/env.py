"""Backend env compile and command/language sampler construction."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue
from unigym.packs.actuators import materialize_pack_actuators

from unigym.run._config import (
    _config_dict,
    _config_float,
    _config_int,
)
from unigym.runtime.action_plan import effective_policy_dt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from unigym.adapters.base import Adapter
    from unigym.backends.compose import BackendRuntime, BuiltBackend
    from unigym.commands.base import CommandSampler
    from unigym.env.obs import ObservationConfig, ObservationSchema
    from unigym.language.base import LanguageGenerator
    from unigym.robots.base import RobotProfile
    from unigym.actuators.ir import ResolvedActuationGroup
    from unigym.run.spec import RunConfig
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.controllers import ControlRuntime, ControlSet

    from ._shared import RunEnv


class _EnvBundle(TypedDict):
    env: RunEnv
    sampler: CommandSampler | None
    command_dim: int
    policy_dt: float
    language_gen: LanguageGenerator | None
    lang_interval: int


class _ComponentEnvBundle(TypedDict):
    built: BuiltBackend
    observations: ObservationConfig
    schema: ObservationSchema
    sampler: CommandSampler | None
    command_dim: int
    policy_dt: float
    language_gen: LanguageGenerator | None
    lang_interval: int


class _SamplerBundle(TypedDict):
    sampler: CommandSampler | None
    command_dim: int
    policy_dt: float
    language_gen: LanguageGenerator | None
    lang_interval: int


def _adapter_self_command_dim(adapter: Adapter) -> int:
    """The adapter's self-generated command width (0 when undeclared)."""
    value = getattr(adapter, "self_command_dim", 0)
    return int(value) if isinstance(value, (int, float, str)) else 0


def _resolve_gain(raw: object, which: str, joints: list[str]) -> list[float]:
    """Resolve a scalar/joint-regex-map/vector gain into per-joint floats."""
    import re

    from unigym._typing import is_json_list, is_json_object

    if isinstance(raw, bool):
        raise ValueError(f"gain {which!r} must be numeric, got a bool")
    if isinstance(raw, (int, float)):
        return [float(raw)] * len(joints)
    if is_json_object(raw):
        table: dict[str, float] = {}
        for key, value in raw.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"gain {which!r}[{key!r}] must be numeric, got {value!r}"
                )
            table[key] = float(value)
        out: list[float] = []
        for joint in joints:
            hit = table.get(joint)
            if hit is None:
                for expr, value in table.items():
                    if re.fullmatch(expr, joint):
                        hit = value
                        break
            if hit is None:
                raise ValueError(f"gain {which!r} has no entry for joint {joint!r}")
            out.append(hit)
        return out
    if is_json_list(raw):
        values: list[float] = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"gain {which!r} must contain numbers, got {value!r}")
            values.append(float(value))
        if len(values) != len(joints):
            raise ValueError(
                f"gain {which!r} has {len(values)} values for {len(joints)} joints"
            )
        return values
    raise ValueError(f"gain {which!r} has unsupported type {type(raw).__name__}")


def _pd_gains_for_controls(
    controls: Sequence[ControlRuntime],
    actuation_plans: Mapping[str, tuple[ResolvedActuationGroup, ...]] | None,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Resolve scalar (kp, kd) pairs for every software-PD control joint."""
    gains: dict[tuple[str, str], tuple[float, float]] = {}
    for control in controls:
        if control.drive != "position_pd":
            continue
        groups = (actuation_plans or {}).get(control.articulation, ())
        covered: set[str] = set()
        for resolved in groups:
            group = resolved.group
            if group.law != "standard_pd":
                continue
            joints = list(resolved.joint_names)
            raw = dict(group.gains)
            if "kp" not in raw or "kd" not in raw:
                raise NotImplementedError(
                    f"control {control.name!r} uses software PD but actuation "
                    f"group {group.name!r} declares no explicit kp/kd"
                )
            kp = _resolve_gain(raw["kp"], "kp", joints)
            kd = _resolve_gain(raw["kd"], "kd", joints)
            for joint, kp_value, kd_value in zip(joints, kp, kd):
                gains[(resolved.articulation, joint)] = (float(kp_value), float(kd_value))
                covered.add(joint)
        missing = [joint for joint in control.joint_names if joint not in covered]
        if missing:
            raise NotImplementedError(
                f"control {control.name!r} uses software PD but joints {missing} "
                "have no standard_pd actuation group"
            )
    return gains


def _reject_neutral_unsupported(
    cfg: dict[str, JsonValue],
    *,
    spec: RunConfig,
) -> None:
    """Fail fast for features the MuJoCo NeutralEnv does not serve in N1."""
    checks = (
        (bool(cfg.get("cameras")), "cameras"),
        (bool(cfg.get("contacts")), "contacts"),
        (bool(cfg.get("props")) or bool(cfg.get("objects")), "props/objects"),
        (cfg.get("terrain") is not None, "terrain"),
        (cfg.get("randomization") is not None, "randomization"),
        (cfg.get("init_pose") is not None, "init_pose"),
    )
    for requested, feature in checks:
        if requested:
            raise NotImplementedError(
                f"the mujoco NeutralEnv path does not support {feature} in N1; "
                "no compatibility fallback is provided"
            )
    observations = spec.observations
    for section in ("contact", "object", "camera", "site"):
        if getattr(observations, section):
            raise NotImplementedError(
                f"the mujoco NeutralEnv path does not support observations.{section} "
                "in N1"
            )


def _build_neutral_mujoco(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    env_cfg: dict[str, JsonValue],
    device: str,
    num_envs: int,
    profile: RobotProfile,
    profiles: Mapping[str, RobotProfile],
    controls: Sequence[ControlRuntime] | None,
    actuation_plans: Mapping[str, tuple[ResolvedActuationGroup, ...]] | None,
    observations: ObservationConfig | None,
    action_groups: Sequence[OrderedActionGroup] = (),
    control_plan: ControlSet | None = None,
) -> RunEnv:
    """Compose the neutral MuJoCo env from the declared provider scene."""
    from unigym.env.backends import build_neutral_env
    from unigym.env.obs import ObservationConfig as _ObservationConfig
    from unigym.scenes.providers import build_scene_from_provider

    if controls is None or not controls:
        raise NotImplementedError(
            "the mujoco NeutralEnv path requires explicit control runtimes"
        )
    params = env_cfg.get("params")
    if not isinstance(params, dict):
        params = {}
    provider = params.get("scene_provider")
    if not isinstance(provider, str) or not provider:
        raise NotImplementedError(
            "the mujoco NeutralEnv path requires a scene provider "
            "(scene_preset); arbitrary world_base MJCF composition was removed "
            "in N1"
        )
    raw_provider_params = params.get("scene_provider_params")
    provider_params = _config_dict(raw_provider_params) or {}
    raw_preset = params.get("scene_provider_preset")
    preset = str(raw_preset) if raw_preset is not None else None
    scene = build_scene_from_provider(
        provider,
        provider_params,
        preset=preset,
    )
    if observations is None:
        raw_obs = cfg.get("observations")
        observations = _ObservationConfig.from_mapping(raw_obs)
    declared = tuple(config.name for config in spec.articulations)
    if tuple(observations.robot) != declared:
        raise NotImplementedError(
            "the mujoco NeutralEnv path requires observations.robot to name "
            f"exactly the declared articulation(s) {declared}; got "
            f"{observations.robot!r}"
        )
    return build_neutral_env(
        scene=scene,
        articulations=spec.articulations,
        profiles=profiles,
        controls=controls,
        observations=observations,
        decimation=_config_int(env_cfg.get("decimation", 4)),
        sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
        num_envs=num_envs,
        pd_gains=_pd_gains_for_controls(controls, actuation_plans),
        action_groups=action_groups,
        control_plan=control_plan,
    )


def _build_sampler_parts(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    num_envs: int,
    device: str,
    policy_dt: float | None,
    adapter: Adapter,
) -> _SamplerBundle:
    """Build the command sampler + language generator for one run."""
    from unigym.commands import build_sampler
    from unigym.language import build_generator

    command_section = _config_dict(cfg.get("command"))
    if command_section is None:
        raise TypeError("run config 'command' section must be a mapping")
    sampler = (
        None
        if bool(adapter.generates_command)
        else build_sampler(command_section, num_envs=num_envs, device=device)
    )
    command_dim = sampler.dim if sampler is not None else _adapter_self_command_dim(adapter)
    if policy_dt is None:
        adapter_name = (
            spec.adapter_name
            or getattr(adapter, "_unigym_name", None)
            or type(adapter).__name__
        )
        policy_dt = effective_policy_dt(
            spec.policies,
            adapter_name=str(adapter_name),
            adapter_control_dt=getattr(adapter, "control_dt", None),
        )
    language_section = _config_dict(cfg.get("language"))
    language_gen = build_generator(language_section)
    lang_interval = _config_int((language_section or {}).get("interval_steps", 1))
    if language_gen is not None:
        print(
            f"[collect] language generator: {type(language_gen).__name__} "
            f"(interval={lang_interval})",
            flush=True,
        )
    return {
        "sampler": sampler,
        "command_dim": command_dim,
        "policy_dt": policy_dt,
        "language_gen": language_gen,
        "lang_interval": lang_interval,
    }


def _build_sampler_bundle(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    env: RunEnv,
    num_envs: int,
    device: str,
    policy_dt: float | None,
    adapter: Adapter,
) -> _EnvBundle:
    """Build the command sampler + language generator around a live env."""
    parts = _build_sampler_parts(spec, cfg, num_envs, device, policy_dt, adapter)
    return {"env": env, **parts}


def _reject_component_unsupported(cfg: dict[str, JsonValue], *, spec: RunConfig) -> None:
    """Fail fast for features the neutral component path does not serve in N1."""
    _reject_neutral_unsupported(cfg, spec=spec)


def _build_component_env(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    env_cfg: dict[str, JsonValue],
    *,
    device: str,
    num_envs: int,
    profiles: Mapping[str, RobotProfile],
    observations: ObservationConfig | None,
    controls: Sequence[ControlRuntime] | None,
    adapter: Adapter,
    policy_dt: float | None,
    action_groups: Sequence[OrderedActionGroup] = (),
) -> _ComponentEnvBundle:
    """Compose the neutral backend and the observation/reset build facts."""
    from unigym.backends.compose import build_backend
    from unigym.env.obs import ObservationConfig as _ObservationConfig
    from unigym.env.obs import build_observation_schema
    from unigym.scenes.providers import build_scene_from_provider

    del device
    if controls is None or not controls:
        raise NotImplementedError(
            "the mujoco component path requires explicit control runtimes"
        )
    _reject_component_unsupported(cfg, spec=spec)
    if observations is None:
        observations = _ObservationConfig.from_mapping(cfg.get("observations"))
    params = env_cfg.get("params")
    if not isinstance(params, dict):
        params = {}
    provider = params.get("scene_provider")
    if not isinstance(provider, str) or not provider:
        raise NotImplementedError(
            "the mujoco component path requires a scene provider "
            "(scene_preset); arbitrary world_base MJCF composition was removed "
            "in N1"
        )
    raw_provider_params = params.get("scene_provider_params")
    provider_params = _config_dict(raw_provider_params) or {}
    raw_preset = params.get("scene_provider_preset")
    preset = str(raw_preset) if raw_preset is not None else None
    scene = build_scene_from_provider(
        provider,
        provider_params,
        preset=preset,
    )
    declared = tuple(config.name for config in spec.articulations)
    if tuple(observations.robot) != declared:
        raise NotImplementedError(
            "the mujoco component path requires observations.robot to name "
            f"exactly the declared articulation(s) {declared}; got "
            f"{observations.robot!r}"
        )
    built = build_backend(
        scene=scene,
        articulations=spec.articulations,
        profiles=profiles,
        sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
        num_envs=num_envs,
    )
    full_joint_names = {
        name: tuple(descriptor.joint_names)
        for name, descriptor in built.backend.articulations.items()
    }
    policy_joint_names = {
        control.articulation: tuple(control.joint_names)
        for control in controls
        if control.role == "body"
    }
    schema = build_observation_schema(
        observations,
        full_joint_names=full_joint_names,
        policy_joint_names=policy_joint_names,
        include_applied_torque=False,
    )
    parts = _build_sampler_parts(
        spec,
        cfg,
        num_envs,
        "cpu",
        policy_dt,
        adapter,
    )
    return {
        "built": built,
        "observations": observations,
        "schema": schema,
        **parts,
    }

def _build_env_and_sampler(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    env_cfg: dict[str, JsonValue],
    runtime: BackendRuntime,
    device: str,
    num_envs: int,
    profile: RobotProfile,
    adapter: Adapter,
    policy_dt: float | None = None,
    controls: Sequence[ControlRuntime] | None = None,
    profiles: Mapping[str, RobotProfile] | None = None,
    actuation_plans: Mapping[str, tuple[ResolvedActuationGroup, ...]] | None = None,
    observations: ObservationConfig | None = None,
    action_groups: Sequence[OrderedActionGroup] = (),
    control_plan: ControlSet | None = None,
) -> _EnvBundle:
    """Step 3: env compile + sampler/language wiring."""
    from unigym.registration import RegistrationPhase, at_least_phase

    at_least_phase(RegistrationPhase.BACKEND_BUILD)
    if runtime.spec.name != "mujoco":
        raise NotImplementedError(
            f"env backend {runtime.spec.name!r} has no neutral build path; "
            "only 'mujoco' is a canonical backend"
        )
    materialize_pack_actuators(spec.pack_runtime, runtime.spec.name)
    _reject_neutral_unsupported(cfg, spec=spec)
    env = _build_neutral_mujoco(
        spec,
        cfg,
        env_cfg,
        device,
        num_envs,
        profile,
        profiles or {},
        controls,
        actuation_plans,
        observations,
        action_groups,
        control_plan,
    )
    return _build_sampler_bundle(
        spec,
        cfg,
        env,
        num_envs,
        device,
        policy_dt,
        adapter,
    )
