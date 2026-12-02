"""Backend env compile and command/language sampler construction."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from unigym._typing import JsonValue
from unigym.env.backends import build_env_backend
from unigym.packs.actuators import materialize_pack_actuators

from unigym.run._config import (
    _ISAACLAB_FAMILY_BACKENDS,
    _config_dict,
    _config_float,
    _config_int,
)
from unigym.runtime.action_plan import effective_policy_dt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from unigym.adapters.base import Adapter
    from unigym.assets.plan import AssetResolver
    from unigym.backends.compose import BackendRuntime
    from unigym.cameras.manager import CameraManager
    from unigym.commands.base import CommandSampler
    from unigym.contacts.manager import ContactManager
    from unigym.env.obs import ObservationConfig
    from unigym.language.base import LanguageGenerator
    from unigym.props.base import PropManager
    from unigym.recorder import Recorder
    from unigym.robots.base import RobotProfile
    from unigym.actuators.ir import ResolvedActuationGroup
    from unigym.run.spec import RunConfig
    from unigym.runtime.controllers import ControlRuntime

    from ._shared import RunEnv


class _EnvBundle(TypedDict):
    env: RunEnv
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
    prop_manager: PropManager | None,
    terrain: object | None,
    camera_manager: CameraManager | None,
    contact_manager: ContactManager | None,
    director_cfg: dict[str, JsonValue] | None,
    events_cfg: object | None,
    recorder: Recorder | None,
) -> None:
    """Fail fast for features the MuJoCo NeutralEnv does not serve in N1."""
    checks = (
        (
            camera_manager is not None or bool(cfg.get("cameras")),
            "cameras",
        ),
        (contact_manager is not None or bool(cfg.get("contacts")), "contacts"),
        (
            prop_manager is not None or bool(cfg.get("props")) or bool(cfg.get("objects")),
            "props/objects",
        ),
        (terrain is not None or cfg.get("terrain") is not None, "terrain"),
        (director_cfg is not None, "director"),
        (events_cfg is not None or cfg.get("randomization") is not None, "randomization"),
        (cfg.get("init_pose") is not None, "init_pose"),
        (recorder is not None and recorder.enabled, "recorder"),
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
    if tuple(observations.robot) != (profile.name,):
        raise NotImplementedError(
            "the mujoco NeutralEnv path requires observations.robot to name "
            f"exactly the declared articulation {profile.name!r}; got "
            f"{observations.robot!r}"
        )
    return cast(
        "RunEnv",
        build_neutral_env(
            scene=scene,
            articulations=spec.articulations,
            profiles=profiles,
            controls=controls,
            observations=observations,
            decimation=_config_int(env_cfg.get("decimation", 4)),
            sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
            num_envs=num_envs,
            pd_gains=_pd_gains_for_controls(controls, actuation_plans),
        ),
    )


def _announce_artifacts(path: str | Path | None) -> None:
    """Print the run-artifact destination (or the off switch)."""
    if path is None:
        print("[collect] run artifacts: off", flush=True)
    else:
        print(f"[collect] run artifacts: {path}", flush=True)


def _build_sampler_bundle(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    env: RunEnv,
    num_envs: int,
    device: str,
    policy_dt: float | None,
    adapter: Adapter | None = None,
) -> _EnvBundle:
    """Build the command sampler + language generator around a live env."""
    from unigym.commands import build_sampler
    from unigym.language import build_generator

    if adapter is None:
        adapter = cast("Adapter", getattr(env, "adapter", None))
    command_section = _config_dict(cfg.get("command"))
    if command_section is None:
        raise TypeError("run config 'command' section must be a mapping")
    sampler = (
        None
        if adapter is not None and bool(adapter.generates_command)
        else build_sampler(command_section, num_envs=num_envs, device=device)
    )
    command_dim = (
        sampler.dim
        if sampler is not None
        else (_adapter_self_command_dim(adapter) if adapter is not None else 0)
    )
    if policy_dt is None:
        adapter_name = (
            spec.adapter_name
            or (getattr(adapter, "_unigym_name", None) if adapter is not None else None)
            or (type(adapter).__name__ if adapter is not None else "manual")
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
        "env": env,
        "sampler": sampler,
        "command_dim": command_dim,
        "policy_dt": policy_dt,
        "language_gen": language_gen,
        "lang_interval": lang_interval,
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
    prop_manager: PropManager | None,
    terrain: object | None,
    camera_manager: CameraManager | None,
    contact_manager: ContactManager | None,
    effective_lighting: JsonValue,
    director_cfg: dict[str, JsonValue] | None,
    events_cfg: object | None,
    recorder: Recorder | None,
    out_dir: str,
    artifacts_dir: Path | None,
    policy_dt: float | None = None,
    controls: Sequence[ControlRuntime] | None = None,
    profiles: Mapping[str, RobotProfile] | None = None,
    robot_realizations: Mapping[str, object] | None = None,
    asset_plan: AssetResolver | None = None,
    actuation_plans: Mapping[str, tuple[ResolvedActuationGroup, ...]] | None = None,
    observations: ObservationConfig | None = None,
) -> _EnvBundle:
    """Step 3: env compile + sampler/language wiring."""
    from unigym.registration import RegistrationPhase, at_least_phase

    at_least_phase(RegistrationPhase.BACKEND_BUILD)
    if runtime.spec.name not in _ISAACLAB_FAMILY_BACKENDS:
        materialize_pack_actuators(spec.pack_runtime, runtime.spec.name)
    # the run output dir resolves BEFORE the backend build: the recorded
    # scene artifacts are written during env construction
    # and land under <run output dir>/scene/.  The daemon drops the run.json
    # ledger (as run.json.pending-<mypid>) into out_dir BEFORE the worker
    # starts, so "exists"/"non-empty" is no longer the collision signal --
    # a dir holding ONLY our pending ledger is OURS (the daemon created it
    # moments ago for this very run); any real data (shards/meta/summary/
    # videos or a previous run's ledger) rotates to the timestamped sibling.
    # The pid tag means a shared-name spawn can never clobber the previous
    # run's ledger.
    if runtime.spec.name == "mujoco":
        _reject_neutral_unsupported(
            cfg,
            spec=spec,
            prop_manager=prop_manager,
            terrain=terrain,
            camera_manager=camera_manager,
            contact_manager=contact_manager,
            director_cfg=director_cfg,
            events_cfg=events_cfg,
            recorder=recorder,
        )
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
        )
        _announce_artifacts(artifacts_dir)
        return _build_sampler_bundle(
            spec,
            cfg,
            env,
            num_envs,
            device,
            policy_dt,
            adapter,
        )
    env_kwargs_factory = runtime.bindings.env_kwargs
    if env_kwargs_factory is None:
        raise TypeError(f"backend {runtime.spec.name!r} declares no env_kwargs factory")
    env_kwargs_builder = env_kwargs_factory()
    extra_kwargs = env_kwargs_builder(
        env_cfg,
        artifacts_dir,
        None,
        spec,
        controls=controls,
        profiles=profiles,
        robot_realizations=robot_realizations,
        backend_options=spec.backend_options,
        actuation_plans=actuation_plans,
    )
    # The backend factory returns the structural EnvBackend contract; the run
    # layer stamps the RunEnv wiring face (groups/targets/snapshot) below.
    env: RunEnv = cast(
        "RunEnv",
        build_env_backend(
            runtime.spec.name,
            robot_profile=profile,
            adapter=adapter,
            terrain_cfg=terrain,
            num_envs=num_envs,
            env_spacing=_config_float(env_cfg.get("env_spacing", 4.0)),
            decimation=_config_int(env_cfg.get("decimation", 4)),
            sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
            events_cfg=events_cfg,
            recorder=recorder,
            prop_manager=prop_manager,
            lighting=effective_lighting,
            init_pose=cfg.get("init_pose"),
            camera_manager=camera_manager,
            contact_manager=contact_manager,
            director_cfg=director_cfg,
            observations=observations,
            device=device,
            asset_plan=asset_plan,
            # backend-specific params (yaml env.params).  The legacy
            # world_base channel is retired; the artifact dir is an explicit
            # mujoco kwarg (not an env.params key), run wiring not scene
            # configuration.
            **extra_kwargs,
        ),
    )
    _announce_artifacts(artifacts_dir)
    return _build_sampler_bundle(spec, cfg, env, num_envs, device, policy_dt, adapter)
