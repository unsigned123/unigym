"""Backend env compile and command/language sampler construction."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

from unigym._typing import JsonValue
from unigym.env.backends import build_env_backend
from unigym.env.backends.base import BackendContractError

from ._shared import (
    _ISAACLAB_FAMILY_BACKENDS,
    _config_dict,
    _config_float,
    _config_int,
)
from .robot import _effective_policy_dt

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from unigym.adapters.base import Adapter
    from unigym.assets.plan import AssetPlan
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
    from unigym.run.spec import RunSpec
    from unigym.runtime.controllers import ControlRuntime

    from ._shared import RunEnv


class _EnvBundle(TypedDict):
    env: RunEnv
    artifacts_dir: Path | None
    out_dir: str
    sampler: CommandSampler | None
    command_dim: int
    policy_dt: float
    language_gen: LanguageGenerator | None
    lang_interval: int


def _adapter_self_command_dim(adapter: Adapter) -> int:
    """The adapter's self-generated command width (0 when undeclared)."""
    value = getattr(adapter, "self_command_dim", 0)
    return int(value) if isinstance(value, (int, float, str)) else 0


def _announce_artifacts(path: str | Path | None) -> None:
    """Print the run-artifact destination (or the off switch)."""
    if path is None:
        print("[collect] run artifacts: off", flush=True)
    else:
        print(f"[collect] run artifacts: {path}", flush=True)


def _build_env_and_sampler(
    spec: RunSpec,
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
    policy_dt: float | None = None,
    controls: Sequence[ControlRuntime] | None = None,
    profiles: Mapping[str, RobotProfile] | None = None,
    robot_realizations: Mapping[str, object] | None = None,
    asset_plan: AssetPlan | None = None,
    actuation_plans: Mapping[str, tuple[ResolvedActuationGroup, ...]] | None = None,
    observations: ObservationConfig | None = None,
) -> _EnvBundle:
    """Step 3: env compile + sampler/language wiring."""
    from unigym.registration import RegistrationPhase, at_least_phase

    at_least_phase(RegistrationPhase.BACKEND_BUILD)
    if runtime.spec.name not in _ISAACLAB_FAMILY_BACKENDS:
        _materialize_pack_actuators(spec, runtime.spec.name)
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
    out_dir = spec.output.out_dir
    if out_dir is None:
        raise RuntimeError("run output directory is unresolved")
    artifacts_dir = (
        Path(spec.output.artifacts_dir) if spec.output.artifacts_dir is not None else None
    )
    env_kwargs_factory = runtime.bindings.env_kwargs
    if env_kwargs_factory is None:
        raise TypeError(f"backend {runtime.spec.name!r} declares no env_kwargs factory")
    env_kwargs_builder = env_kwargs_factory()
    extra_kwargs = env_kwargs_builder(
        env_cfg,
        artifacts_dir,
        spec.world_base,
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
            # backend-specific params (yaml env.params; mujoco: spawn_height /
            # spawn_xy / spawn_yaw / kp / kd backend defaults).  The run-level
            # world_base is
            # an explicit kwarg, never an env.params key.  isaaclab's
            # IsaaclabEnv does not accept this key -> isaaclab-only parity.
            # The artifact dir is an explicit mujoco kwarg (not an
            # env.params key): it is run wiring, never scene configuration.
            **extra_kwargs,
        ),
    )
    _announce_artifacts(artifacts_dir)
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
        policy_dt = _effective_policy_dt(spec, adapter)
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
        "artifacts_dir": artifacts_dir,
        "out_dir": out_dir,
        "sampler": sampler,
        "command_dim": command_dim,
        "policy_dt": policy_dt,
        "language_gen": language_gen,
        "lang_interval": lang_interval,
    }


def _materialize_pack_actuators(spec: RunSpec, backend: str) -> None:
    """Materialize the pack actuator implementations for *backend*.

    The registration gate enforces the backend's legal phase, so this helper
    is called at ASSEMBLE for IsaacLab and at BACKEND_BUILD for the MuJoCo
    family.
    """
    from unigym.packs.actuators import materialize_actuator_implementations

    materialize_actuator_implementations(spec.pack_runtime, backend)


def _assert_env_ownership(env: RunEnv) -> None:
    """Fail fast when a Run-built env lacks the ownership surface.

    ``assert_backend_contract`` stays minimal so offline fakes that only
    satisfy the collection contract remain valid; this check runs only at the
    ``Run`` build boundary after the run layer stamped the plan/action-group/
    declaration fields.
    """
    data_attrs = (
        "profile",
        "model_set",
        "action_groups",
        "control_plan",
        "camera_manager",
        "prop_manager",
        "contact_manager",
        "declared_cameras",
    )
    missing = [name for name in data_attrs if not hasattr(env, name)]
    # Property-backed faces are checked on the class so a lazy property
    # (``query``) is not executed at build time.
    missing += [name for name in ("model", "query") if not hasattr(type(env), name)]
    if missing:
        raise BackendContractError(
            f"backend env {type(env).__name__} does not implement the Run "
            f"ownership surface; missing: {missing}"
        )
