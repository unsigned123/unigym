"""The run build orchestrator: frozen spec -> live run, and the Run factory."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from unigym._typing import JsonValue
from unigym.actuators.config import reject_removed_actuator_sources
from unigym.actuators.ir import validate_drive_law_matrix
from unigym.assets.plan import build_asset_plan
from unigym.backends.compose import backend_runtime
from unigym.camera import CameraSet
from unigym.cameras.config import mount_body_cameras, parse_camera_config, policy_hz
from unigym.capabilities.selection import select_backend
from unigym.capabilities.specs import backend_spec
from unigym.contacts.config import parse_contact_config
from unigym.core.identity import build_run_identity, initializer_reset_seed
from unigym.director.config import parse_director_config
from unigym.env.backends.base import assert_run_env_ownership
from unigym.logger import DataCollectLogger
from unigym.packs.actuators import materialize_pack_actuators
from unigym.recorder.config import parse_recorder_config
from unigym.run._config import (
    _ISAACLAB_FAMILY_BACKENDS,
    _config_float,
    _config_int,
)
from unigym.run._spec.actuation import build_actuation_plans
from unigym.run._spec.robot import prepare_articulation_models
from unigym.runner.sinks.declarations import resolve_sink_plan
from unigym.runtime.action_plan import (
    build_adapter_groups,
    build_adapter_joint_targets,
    build_effective_action_groups,
)
from unigym.runtime.bridge_config import parse_bridge_config
from unigym.runtime.controllers import (
    articulation_facts,
    body_control_for,
    build_control_plan,
    build_control_runtimes,
    control_key,
)
from unigym.runtime.randomization import parse_events_config
from unigym.terminations.config import build_core_termination_group

from .bridge import _build_bridge_and_wiring
from .env import _build_env_and_sampler
from .output import _build_sinks
from .robot import build_robot_setup
from .sensing import _build_sensing

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.backends.compose import BackendRuntime
    from unigym.commands.base import CommandSampler
    from unigym.core.identity import RunIdentity
    from unigym.director.config import DirectorConfig
    from unigym.io.writer import ShardWriter
    from unigym.packs.loader import PackLoader
    from unigym.recorder import Recorder
    from unigym.recorder.config import RecorderConfig
    from unigym.run.spec import RunConfig
    from unigym.runner.base import Runner
    from unigym.runner.sinks.declarations import SinkChain
    from unigym.runner.sync_config import SyncConfig
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.bridge import Bridge
    from unigym.runtime.bridge_config import BridgeConfig
    from unigym.runtime.randomization import EventsConfig
    from unigym.terminations import TerminationGroup
    from unigym.values import ValueStore

    from ..api import Run
    from ._shared import RunEnv
    from .bridge import _WiringBundle
    from .env import _EnvBundle
    from .sensing import _SensingBundle


@dataclass(frozen=True)
class _LiveRun:
    """The live resources one build produces; ``Run`` adopts these fields.

    ``bridge`` is ``None`` for an external-only run: that runner owns no
    collect bridge, sink chain or output stack.
    """

    env: RunEnv
    runner: Runner
    bridge: Bridge | None
    artifacts_dir: Path | None
    out_dir: str | None
    identity: RunIdentity


class _RunMeta(TypedDict, total=False):
    framework: str
    created: str
    run_name: str
    config_file: str
    config: dict[str, JsonValue]
    seed: int
    num_envs: int
    steps: int
    policy_dt: float | None
    sim_dt: float
    schema_version: int
    articulations: dict[str, dict[str, JsonValue]]
    command_dim: int
    obs_collect_overridden: bool
    language_generator: str | None
    language_interval_steps: int
    terminations: JsonValue
    init_pose: JsonValue
    camera_enabled: bool
    director_enabled: bool
    contacts: dict[str, dict[str, JsonValue]]
    watch_file: str | None
    overrides: list[dict[str, JsonValue]]
    label: str
    adapter_params: dict[str, JsonValue]
    adapter_overrides: list[str]
    observations: dict[str, JsonValue] | None


DATA_SCHEMA_VERSION = 6
"""The run data schema version (v6: typed observation schema)."""


@dataclass(frozen=True)
class _BuildSections:
    """Every section parser's result, resolved before the first env allocation."""

    output_enabled: bool
    backend_label: str
    runtime: BackendRuntime
    loader: PackLoader | None
    bridge_config: BridgeConfig | None
    recorder_config: RecorderConfig
    director_config: DirectorConfig | None
    events_config: EventsConfig | None
    sink_plan: SinkChain


@dataclass(frozen=True)
class _PrimaryBuild:
    """The frozen spec, built env, and the construction outputs later stages bind to."""

    spec: RunConfig
    cfg: dict[str, JsonValue]
    env_cfg: dict[str, JsonValue]
    col_cfg: dict[str, JsonValue]
    runtime: BackendRuntime
    backend_label: str
    device: str
    num_envs: int
    total_steps: int
    seed: int
    out_dir: str
    artifacts_dir: Path | None
    env: RunEnv
    sampler: CommandSampler | None
    adapter: Adapter
    policy_dt: float
    sensing: _SensingBundle
    built: _EnvBundle
    effective_groups: tuple[OrderedActionGroup, ...]
    identity: RunIdentity
    adapter_groups: dict[str, tuple[tuple[str, str], ...]]
    adapter_joint_targets: dict[str, dict[tuple[str, str], str]]


@dataclass(frozen=True)
class _SyncStack:
    """The sync-only output stack assembled after the env exists."""

    term_group: TerminationGroup
    writer: ShardWriter
    logger: DataCollectLogger
    recorder: Recorder
    values: ValueStore
    wiring: _WiringBundle


def _parse_build_sections(
    spec: RunConfig,
    sync: SyncConfig,
    cfg: dict[str, JsonValue],
) -> _BuildSections:
    """Parse every section and resolve sink factories before backend and env allocation."""
    reject_removed_actuator_sources(cfg)
    loader = spec.pack_runtime
    # The runner kind is frozen in the spec.  Only a sync run owns the collect
    # output stack (sink/writer/logger/recorder/bridge); an external run leaves
    # every output to its caller.  ``parse_sync_config`` already rejected an
    # external run configured with output, so this is selection only.
    output_enabled = spec.runner_kind == "sync"
    # Parse the bridge request before any engine allocation.  An external run
    # owns no bridge, and parse_sync_config already rejected one that asked for
    # bridge faces, so it never reaches this parser.
    bridge_config = (
        parse_bridge_config(spec.bridges, config_path=spec.config_path)
        if output_enabled
        else None
    )
    recorder_config = parse_recorder_config(cfg.get("recorder"), config_path=spec.config_path)
    director_config = parse_director_config(
        cfg.get("director"), direct=spec.direct, config_path=spec.config_path
    )
    events_config = parse_events_config(cfg.get("randomization"), config_path=spec.config_path)
    # Normalize the sink selection and resolve every custom factory BEFORE any
    # engine allocation: a bad import path must fail here, never after a
    # half-built backend.  An external run owns an empty chain.
    sink_plan = resolve_sink_plan(
        sinks=sync.sinks,
        custom_sink=sync.custom_sink,
        runner_kind=spec.runner_kind,
        config_path=spec.config_path,
    )
    # Backend selection and pack materialization run only after every section
    # parser has accepted the config, so an invalid config fails before any
    # registration side effect.
    backend_label = spec.backend
    # Explicit selection is verified at the build boundary for the isaaclab
    # family: a missing stack / wrong major / missing newton extra raises
    # ``BackendSelectionError`` here instead of surfacing later as a
    # ``TypeError`` on ``env_kwargs is None``.  The returned canonical name is
    # re-resolved so downstream faces use the verified identity.
    spec_backend = backend_spec(backend_label)
    if spec_backend.name in _ISAACLAB_FAMILY_BACKENDS:
        canonical = select_backend(spec_backend.name)
        backend_label = canonical
        materialize_pack_actuators(spec.pack_runtime, canonical)
    runtime = backend_runtime(backend_label)
    return _BuildSections(
        output_enabled=output_enabled,
        backend_label=backend_label,
        runtime=runtime,
        loader=loader,
        bridge_config=bridge_config,
        recorder_config=recorder_config,
        director_config=director_config,
        events_config=events_config,
        sink_plan=sink_plan,
    )


def _scene_identity(env_cfg: dict[str, JsonValue]) -> str | None:
    """The declared scene-provider/preset identity, if any."""
    params = env_cfg.get("params")
    if not isinstance(params, dict):
        return None
    preset = params.get("scene_provider_preset")
    if isinstance(preset, str) and preset:
        return preset
    provider = params.get("scene_provider")
    return provider if isinstance(provider, str) and provider else None


def _build_identity(
    spec: RunConfig,
    *,
    env: RunEnv,
    env_cfg: dict[str, JsonValue],
    num_envs: int,
    seed: int,
    policy_dt: float,
) -> RunIdentity:
    """Compute the run's immutable identity facts once, from the built env."""
    schema = getattr(getattr(env, "obs", None), "schema", None)
    articulations = tuple(
        (str(name), str(runtime.profile.name if runtime.profile is not None else name))
        for name, runtime in (env.articulations or {}).items()
    )
    return build_run_identity(
        backend=str(spec.backend),
        device=str(env.device),
        num_envs=num_envs,
        seed=seed,
        policy_dt=policy_dt,
        sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
        reset_seed=initializer_reset_seed(env_cfg),
        world_id=_scene_identity(env_cfg),
        articulations=articulations,
        observation_schema_version=int(getattr(schema, "version", 1) or 1),
        model_revision=int(getattr(env, "model_revision", 0) or 0),
    )


def _build_primary(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    sections: _BuildSections,
    *,
    out_dir: str,
    artifacts_dir: Path | None,
) -> _PrimaryBuild:
    """Seed, select assets, build the env and stamp its ownership faces."""
    seed = spec.seed
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)

    runtime = sections.runtime
    device = spec.device
    env_value = cfg["env"]
    env_cfg: dict[str, JsonValue] = env_value if isinstance(env_value, dict) else {}
    col_value = cfg["collect"]
    col_cfg: dict[str, JsonValue] = col_value if isinstance(col_value, dict) else {}
    num_envs = spec.num_envs
    total_steps = spec.total_steps
    # reset policy (docs/contracts/runner_contract.md §5): no clock due exists;
    # reset_on_termination merges terminated rows.  runner.reset_mask_fn is
    # a reserved key (not deserialized here; inject via SyncRunner).
    env_spacing = _config_float(env_cfg.get("env_spacing", 4.0))
    config_dir = os.path.dirname(os.path.abspath(spec.config_path))

    env_params = env_cfg.get("params")
    scene_provider = isinstance(env_params, dict) and env_params.get("scene_provider") is not None
    asset_plan = build_asset_plan(sections.loader, scene_provider=scene_provider)
    prepared = prepare_articulation_models(
        spec.articulations,
        runtime.spec,
        asset_plan,
        spec.robot_profiles,
    )
    if prepared != spec.articulations:
        spec = replace(spec, articulations=prepared)

    robot = build_robot_setup(
        spec, cfg, runtime, device, num_envs, env_spacing, config_dir, asset_plan
    )
    profile = robot["profile"]
    profiles = robot["profiles"]
    robot_realizations = robot["robot_realizations"]
    adapter = robot["adapter"]
    prop_manager = robot["prop_manager"]
    policy_dt = robot["policy_dt"]
    # RunConfig.action_spec/policies are authoritative.  The actuation laws are
    # resolved first (they own the physical drive), then one ControlRuntime is
    # derived per action group from (group + policy binding + actuation law +
    # backend addresses).  The same resolved rows freeze into the plan.
    actuation_plans = build_actuation_plans(
        spec.articulations,
        profiles,
        spec.action_spec,
        runtime.spec.name,
    )
    control_runtimes = build_control_runtimes(
        spec.action_spec,
        spec.policies,
        spec.articulations,
        profiles,
        actuation_plans,
        default_control_dt=policy_dt,
    )
    for art_name, plan in actuation_plans.items():
        validate_drive_law_matrix(plan, [c for c in control_runtimes if c.articulation == art_name])
    control_plan = build_control_plan(control_runtimes)
    recorder_ref = sections.recorder_config.camera_ref if sections.recorder_config.enabled else None
    camera_config = parse_camera_config(
        mount_body_cameras(cfg.get("cameras"), profiles, robot["asset_formats"]),
        obs_cameras=spec.observations.camera,
        enable_cameras=spec.enable_cameras,
        recorder_ref=recorder_ref,
        policy_hz=policy_hz(policy_dt),
        config_path=spec.config_path,
    )
    contact_config = parse_contact_config(cfg.get("contacts"), config_path=spec.config_path)
    sensing = _build_sensing(
        spec,
        env_cfg,
        runtime,
        device,
        num_envs,
        camera_config,
        contact_config,
        sections.recorder_config,
        sections.director_config,
        sections.events_config,
        robot["articulation_body_sets"],
        robot["contact_assets"],
        prop_manager,
        spec.observations,
        with_recorder=sections.output_enabled,
    )
    built = _build_env_and_sampler(
        spec,
        cfg,
        env_cfg,
        runtime,
        device,
        num_envs,
        profile,
        adapter,
        prop_manager,
        robot["terrain"],
        sensing["camera_manager"],
        sensing["contact_manager"],
        sensing["effective_lighting"],
        sensing["director_cfg"],
        sensing["events_cfg"],
        sensing["recorder"],
        out_dir=out_dir,
        artifacts_dir=artifacts_dir,
        policy_dt=policy_dt,
        controls=control_runtimes,
        profiles=profiles,
        robot_realizations=robot_realizations,
        asset_plan=asset_plan,
        actuation_plans=actuation_plans,
        observations=spec.observations,
    )
    env = built["env"]
    adapter_groups = build_adapter_groups(spec.policies)
    adapter_joint_targets = build_adapter_joint_targets(
        spec.action_spec,
        spec.policies,
        adapter_name=spec.adapter_name,
        controls=env.controls,
    )
    if spec.adapter_name:
        adapter._unigym_name = spec.adapter_name
        # articulated-prop action groups are declared by ``objects:`` sugar and
        # materialized by the backend as prop control runtimes; the emitting
        # adapter owns them (the config's action_spec cannot name them).  This
        # policy-ownership table is introspection metadata, not routing input.
        prop_groups = tuple(
            control_key(control) for control in (env.controls or {}).values() if control.prop
        )
        if prop_groups:
            owned = tuple(adapter_groups.get(spec.adapter_name, ()))
            adapter_groups[spec.adapter_name] = owned + prop_groups
    # consumer-side action table (authored groups + backend-declared prop
    # groups); collect/watchers/trace project onto it.  Never backend input.
    effective_groups = build_effective_action_groups(spec.action_spec, env.controls)
    env.control_plan = control_plan
    env.action_groups = effective_groups
    env.declared_cameras = CameraSet(spec.cameras or [])
    # one-release compatibility alias: consumers move to ``env.action_groups``
    env.effective_action_groups = effective_groups
    assert_run_env_ownership(env)
    identity = _build_identity(
        spec,
        env=env,
        env_cfg=env_cfg,
        num_envs=num_envs,
        seed=seed,
        policy_dt=built["policy_dt"],
    )
    return _PrimaryBuild(
        spec=spec,
        cfg=cfg,
        env_cfg=env_cfg,
        col_cfg=col_cfg,
        runtime=runtime,
        backend_label=sections.backend_label,
        device=device,
        num_envs=num_envs,
        total_steps=total_steps,
        seed=seed,
        out_dir=out_dir,
        artifacts_dir=artifacts_dir,
        env=env,
        sampler=built["sampler"],
        adapter=adapter,
        policy_dt=built["policy_dt"],
        sensing=sensing,
        built=built,
        effective_groups=effective_groups,
        identity=identity,
        adapter_groups=adapter_groups,
        adapter_joint_targets=adapter_joint_targets,
    )


def _build_sync_stack(
    primary: _PrimaryBuild,
    sections: _BuildSections,
    sync: SyncConfig,
) -> _SyncStack:
    """Build the terminations/meta/writer/logger/values/sink/bridge stack."""
    spec = primary.spec
    cfg = primary.cfg
    env = primary.env
    env_cfg = primary.env_cfg
    col_cfg = primary.col_cfg
    out_dir = primary.out_dir
    recorder = primary.sensing["recorder"]
    assert recorder is not None  # a sync build always constructs the recorder

    term_group = build_core_termination_group(
        cfg.get("terminations"),
        mode=spec.termination_mode,
        config_path=spec.config_path,
    )
    print(f"[collect] terminations: {term_group.names} " f"(mode={term_group.mode})", flush=True)

    # label single-writer: the run process stamps its OWN
    # ledger with the display label (pid-aware, no-op without a ledger
    # -- CLI runs keep the label in meta.json only); failures are
    # swallowed by the mutation face (bookkeeping never kills a run).
    if spec.label:
        from unigym.daemon import runrec as _runrec

        _runrec.set_label(out_dir, os.getpid(), spec.label)
    from unigym.adapters.base import Adapter

    meta: _RunMeta = {
        "framework": "unigym",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": spec.run_name,
        "config_file": os.path.abspath(spec.config_path),
        "config": cfg,
        "seed": primary.seed,
        "num_envs": primary.num_envs,
        "steps": primary.total_steps,
        "policy_dt": primary.policy_dt,
        "sim_dt": _config_float(env_cfg.get("sim_dt", 0.005)),
        # v5 data schema: neutral per-articulation body/contact facts
        # (no body_parts, no foot_names, no foot-derived records).
        "schema_version": DATA_SCHEMA_VERSION,
        "articulations": {
            name: articulation_facts(art, control)
            for name, art in (env.articulations or {}).items()
            for control in [body_control_for(env, name)]
        },
        "command_dim": primary.built["command_dim"],
        "obs_collect_overridden": (
            type(primary.adapter).compute_obs_collect is not Adapter.compute_obs_collect
        ),
        "language_generator": (
            type(primary.built["language_gen"]).__name__
            if primary.built["language_gen"] is not None
            else None
        ),
        "language_interval_steps": primary.built["lang_interval"],
    }
    # contact force-fact provenance: static owner/frame/unit/bodies metadata
    # lives in meta, never in per-step records.
    contact_manager = primary.sensing["contact_manager"]
    if contact_manager is not None:
        meta["contacts"] = contact_manager.metadata()
    meta["terminations"] = cfg.get("terminations")
    meta["init_pose"] = cfg.get("init_pose")
    meta["camera_enabled"] = recorder.enabled
    # director: static startup face (live state lives in
    # director/status.json + commands.jsonl, contract §7)
    meta["director_enabled"] = bool(spec.direct)
    # watchers: the born-armed pack (reproducibility, §8.6)
    meta["watch_file"] = os.path.abspath(spec.watch) if spec.watch else None
    # effective diff (reproducibility; key ABSENT when no
    # --set so old runs' meta.json stays byte-identical)
    if spec.overrides:
        meta["overrides"] = list(spec.overrides)
    # display label (key ABSENT when no --label: old meta.json stays
    # byte-identical -- same convention as overrides/adapter_params)
    if spec.label:
        meta["label"] = spec.label
    # spawn adapter params bookkeeping (audit chain: which keys the
    # spawn overlay replaced/added and what the spawn carried; keys are
    # ABSENT when no --adapter-params was given)
    if spec.adapter_params:
        meta["adapter_params"] = spec.adapter_params
        meta["adapter_overrides"] = list(spec.adapter_overrides)
    # the run's observation schema snapshot (meta["observations"])
    registry: object = getattr(env, "obs", None)
    schema: object = getattr(registry, "schema", None)
    to_meta: object = getattr(schema, "to_meta", None)
    if isinstance(to_meta, Callable):
        meta["observations"] = to_meta()
    from unigym.io.writer import ShardWriter

    writer = ShardWriter(
        out_dir,
        shard_steps=_config_int(col_cfg.get("shard_steps", 1000)),
        meta=dict(meta),
    )
    logger = DataCollectLogger(
        cfg,
        out_dir,
        primary.num_envs,
        total_steps=primary.total_steps,
        policy_dt=primary.policy_dt,
        log_interval=_config_int(col_cfg.get("log_interval", 500)),
    )
    print(f"[collect] output dir: {out_dir}", flush=True)

    # The run's one value store exists BEFORE the sink build: a custom sink
    # receives its publisher as the write-only construction context, and the
    # store predates the bridge/wiring seam so it joins the rewind providers
    # exactly once.  Constructing it after either would leave a producer with
    # no transport.
    from unigym.values import ValueStore

    values = ValueStore(primary.num_envs, primary.device)
    sinks = _build_sinks(
        spec,
        cfg,
        env,
        primary.adapter,
        writer,
        logger,
        primary.built["language_gen"],
        primary.built["lang_interval"],
        recorder,
        primary.num_envs,
        primary.total_steps,
        primary.device,
        primary.policy_dt,
        out_dir,
        primary.seed,
        primary.built["command_dim"],
        primary.sensing["contact_manager"],
        sections.director_config,
        values.publisher("sink"),
        sections.sink_plan,
        action_groups=primary.effective_groups,
        run_identity=primary.identity,
    )
    assert sections.bridge_config is not None  # a sync build parsed it
    wiring = _build_bridge_and_wiring(
        spec,
        cfg,
        sections.bridge_config,
        primary.backend_label,
        env,
        primary.adapter,
        primary.sensing["camera_manager"],
        out_dir,
        sinks["metrics_source"],
        sinks["sink"],
        sinks["timeline"],
        sinks["director"],
        sinks["event_log"],
        sinks["watch_specs"],
        sinks["stop_when"],
        primary.num_envs,
        sync=sync,
        scene_ops_factory=primary.runtime.bindings.scene_ops,
    )
    return _SyncStack(
        term_group=term_group,
        writer=writer,
        logger=logger,
        recorder=recorder,
        values=values,
        wiring=wiring,
    )


def _build_runner(primary: _PrimaryBuild, stack: _SyncStack) -> Runner:
    """Bind the sampler and construct the one default SyncRunner."""
    spec = primary.spec
    env = primary.env
    sampler = primary.sampler
    # Command-sampler lifecycle: this is the one live-instance construction
    # seam, so bind the env and the run's value store here exactly once per
    # built run -- before the runner exists.  A run constructs exactly one
    # runner kind, so there is no later selection that could rebind.
    if sampler is not None:
        sampler.bind_env(env)
        sampler.bind_values(stack.values)
    # the store joins the checkpoint payload once (runner-owned provider);
    # its values persist until overwritten -- no automatic clear/reset.
    stack.wiring["rewind_providers"].append(stack.values)

    # The one default SyncRunner owns the policy output stack.  It receives
    # every constructed resource exactly once; the returned _LiveRun adopts
    # that same runner instead of storing a second copy.
    from unigym.runner.sync import SyncRunner, _adapter_joint_targets_for
    from unigym.runtime.rewind_providers import RunnerLifecycleProvider

    runner_cfg = spec.runner
    runner = SyncRunner.from_build(
        env,
        adapter=primary.adapter,
        sampler=sampler,
        termination=stack.term_group,
        total_steps=primary.total_steps,
        sink=stack.wiring["sink"],
        writer=stack.writer,
        logger=stack.logger,
        recorder=stack.recorder,
        replay=stack.wiring["replay"],
        values=stack.values,
        rewind_providers=stack.wiring["rewind_providers"],
        stop_when=stack.wiring["stop_when"],
        run_identity=primary.identity,
        adapter_groups=primary.adapter_groups,
        reset_on_termination=bool(spec.runner.get("reset_on_termination", False)),
        reset_mask_fn=runner_cfg.get("reset_mask_fn"),
        auto_reset=bool(runner_cfg.get("auto_reset", True)),
        adapter_joint_targets=_adapter_joint_targets_for(
            env,
            spec.adapter_name or getattr(primary.adapter, "_unigym_name", None),
            primary.adapter_joint_targets,
        ),
        control_dt=primary.policy_dt,
    )
    stack.wiring["rewind_providers"].append(RunnerLifecycleProvider(runner))
    return runner


def build_live(spec: RunConfig, sync: SyncConfig) -> _LiveRun:
    """Construct every live resource of one run from ``spec`` + ``sync``."""
    from unigym.registration import RegistrationPhase, at_least_phase, seal_runtime

    at_least_phase(RegistrationPhase.ASSEMBLE)
    from ..spec import require_runner_kind

    require_runner_kind(spec.runner_kind, spec.config_path)
    out_dir = sync.out_dir
    if out_dir is None:
        raise RuntimeError("run output directory is unresolved")
    artifacts_dir = Path(sync.artifacts_dir) if sync.artifacts_dir is not None else None
    sections = _parse_build_sections(spec, sync, spec.cfg)
    primary = _build_primary(
        spec,
        spec.cfg,
        sections,
        out_dir=out_dir,
        artifacts_dir=artifacts_dir,
    )

    if not sections.output_enabled:
        # External-only build: the caller owns the clock, command, termination
        # and every output.  No sink/writer/logger/recorder/values/replay/
        # bridge/rewind stack is allocated, and no collect output dir is
        # created; the env plus one standalone ExternalRunner is the whole run.
        from unigym.runner.external import ExternalRunner

        seal_runtime()
        return _LiveRun(
            env=primary.env,
            runner=ExternalRunner(primary.env),
            bridge=None,
            artifacts_dir=primary.artifacts_dir,
            out_dir=primary.out_dir,
            identity=primary.identity,
        )

    stack = _build_sync_stack(primary, sections, sync)
    seal_runtime()
    runner = _build_runner(primary, stack)
    return _LiveRun(
        env=primary.env,
        runner=runner,
        bridge=stack.wiring["bridge"],
        artifacts_dir=primary.artifacts_dir,
        out_dir=primary.out_dir,
        identity=primary.identity,
    )


def build_run(spec: RunConfig, sync: SyncConfig) -> Run:
    """Build one ``Run`` session around an already frozen *spec* + *sync*.

    This is the CLI/test entry point that skips config parsing and returns the
    public :class:`~unigym.run.api.Run` with live resources attached.
    """
    from ..api import Run

    return Run._from_spec(spec, sync).build()
