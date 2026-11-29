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
from unigym.contacts.config import parse_contact_config
from unigym.director.config import parse_director_config
from unigym.recorder.config import parse_recorder_config
from unigym.runtime.randomization import parse_events_config
from unigym.capabilities.selection import select_backend
from unigym.capabilities.specs import backend_spec
from unigym.env.backends.base import assert_run_env_ownership
from unigym.logger import DataCollectLogger
from unigym.packs.actuators import materialize_pack_actuators
from unigym.run._spec.actuation import build_actuation_plans
from unigym.run._spec.robot import prepare_articulation_models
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
from unigym.terminations import TerminationGroup, build_termination_group

from unigym.run._config import (
    _ISAACLAB_FAMILY_BACKENDS,
    _config_float,
    _config_int,
    _config_list,
)
from unigym.runner.sinks.declarations import CollectSinkSpec, SinkSpec

from .bridge import _build_bridge_and_wiring
from .env import _build_env_and_sampler
from .output import _build_sinks
from .robot import build_robot_setup
from .sensing import _build_sensing

if TYPE_CHECKING:
    from unigym.run.spec import RunSpec
    from unigym.runner.base import Runner
    from unigym.runner.sync_config import SyncConfig
    from unigym.runtime.bridge import Bridge

    from ..api import Run
    from unigym.runner.sinks.declarations import SinkFactory

    from ._shared import RunEnv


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


def _core_termination_group(spec: RunSpec, cfg: dict[str, JsonValue]) -> TerminationGroup:
    """Build the core termination group for the run's termination mode.

    ``core`` (the default) constructs the group from the config
    ``terminations:`` section.  ``external`` returns an empty group that never
    fires: the task layer owns termination, so core must not mask any row.
    """
    if spec.termination_mode == "external":
        return TerminationGroup()
    return build_termination_group(_config_list(cfg.get("terminations")))


def build_live(spec: RunSpec, sync: SyncConfig) -> _LiveRun:
    """Construct every live resource of one run from ``spec`` + ``sync``."""
    from unigym.registration import RegistrationPhase, at_least_phase, seal_runtime

    at_least_phase(RegistrationPhase.ASSEMBLE)
    from ..spec import require_runner_kind

    require_runner_kind(spec.runner_kind, spec.config_path)
    cfg = spec.cfg
    backend_label = spec.backend
    reject_removed_actuator_sources(cfg)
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
    # Normalize the one sink selection surface BEFORE any engine allocation:
    # an explicit ``sinks:`` list wins, a custom ``sink:`` shorthand is the sole
    # sink, and an absent selection keeps the historical single collect sink.
    selections: tuple[CollectSinkSpec | SinkSpec, ...]
    if not output_enabled:
        selections = ()
    elif sync.sinks is not None:
        selections = sync.sinks
    elif sync.custom_sink is not None:
        selections = (sync.custom_sink,)
    else:
        selections = (CollectSinkSpec(),)
    # Resolve configured sink factories before env construction: a bad import
    # path must fail here, never after a half-built backend.
    from unigym.runner.sinks.declarations import resolve_sink_factory

    selected_sink_factories: tuple[SinkFactory | None, ...] = tuple(
        (
            resolve_sink_factory(declaration, spec.config_path)
            if isinstance(declaration, SinkSpec)
            else None
        )
        for declaration in selections
    )
    seed = spec.seed
    import torch

    from unigym.values import ValueStore

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = spec.device
    env_value = cfg["env"]
    env_cfg: dict[str, JsonValue] = env_value if isinstance(env_value, dict) else {}
    col_value = cfg["collect"]
    col_cfg: dict[str, JsonValue] = col_value if isinstance(col_value, dict) else {}
    num_envs = _config_int(env_cfg["num_envs"])
    total_steps = _config_int(col_cfg["steps"])
    # reset policy (docs/contracts/runner_contract.md §5): no clock due exists;
    # reset_on_termination merges terminated rows.  runner.reset_mask_fn is
    # a reserved key (not deserialized here; inject via SyncRunner).
    reset_on_termination = bool(spec.runner.get("reset_on_termination", False))
    env_spacing = _config_float(env_cfg.get("env_spacing", 4.0))
    config_dir = os.path.dirname(os.path.abspath(spec.config_path))

    env_params = env_cfg.get("params")
    scene_provider = isinstance(env_params, dict) and env_params.get("scene_provider") is not None
    asset_plan = build_asset_plan(loader, scene_provider=scene_provider)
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
    # RunSpec.action_spec/policies are authoritative.  The actuation laws are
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
    recorder_ref = recorder_config.camera_ref if recorder_config.enabled else None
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
        recorder_config,
        director_config,
        events_config,
        robot["articulation_body_sets"],
        robot["contact_assets"],
        prop_manager,
        spec.observations,
        with_recorder=output_enabled,
    )
    out_dir = sync.output.out_dir
    if out_dir is None:
        raise RuntimeError("run output directory is unresolved")
    artifacts_dir = (
        Path(sync.output.artifacts_dir) if sync.output.artifacts_dir is not None else None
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
    env.adapter_groups = build_adapter_groups(spec.policies)
    env.adapter_joint_targets = build_adapter_joint_targets(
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
            owned = tuple(env.adapter_groups.get(spec.adapter_name, ()))
            env.adapter_groups[spec.adapter_name] = owned + prop_groups
    # consumer-side action table (authored groups + backend-declared prop
    # groups); collect/watchers/trace project onto it.  Never backend input.
    effective_groups = build_effective_action_groups(spec.action_spec, env.controls)
    env.control_plan = control_plan
    env.action_groups = effective_groups
    env.declared_cameras = CameraSet(spec.cameras or [])
    # one-release compatibility alias: consumers move to ``env.action_groups``
    env.effective_action_groups = effective_groups
    assert_run_env_ownership(env)
    sampler = built["sampler"]
    policy_dt = built["policy_dt"]

    if not output_enabled:
        # External-only build: the caller owns the clock, command, termination
        # and every output.  No sink/writer/logger/recorder/values/replay/
        # bridge/rewind stack is allocated, and no collect output dir is
        # created; the env plus one standalone ExternalRunner is the whole run.
        from unigym.runner.external import ExternalRunner

        seal_runtime()
        return _LiveRun(
            env=env,
            runner=ExternalRunner(env),
            bridge=None,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
        )

    recorder = sensing["recorder"]
    assert recorder is not None  # a sync build always constructs the recorder

    # unified termination checks (detection-only; a core termination or a
    # backend-owned due mask ends an episode).  In ``core`` mode the
    # ``terminations:`` section is the explicit source and no default fall
    # group is synthesised when it is omitted.  In ``termination_mode:
    # external`` the core group is empty and never fires: the RL task layer
    # owns terminated/truncated masks.
    term_group = _core_termination_group(spec, cfg)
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
        "seed": seed,
        "num_envs": num_envs,
        "steps": total_steps,
        "policy_dt": policy_dt,
        "sim_dt": _config_float(env_cfg.get("sim_dt", 0.005)),
        # v5 data schema: neutral per-articulation body/contact facts
        # (no body_parts, no foot_names, no foot-derived records).
        "schema_version": DATA_SCHEMA_VERSION,
        "articulations": {
            name: articulation_facts(art, control)
            for name, art in (env.articulations or {}).items()
            for control in [body_control_for(env, name)]
        },
        "command_dim": built["command_dim"],
        "obs_collect_overridden": (
            type(adapter).compute_obs_collect is not Adapter.compute_obs_collect
        ),
        "language_generator": (
            type(built["language_gen"]).__name__ if built["language_gen"] is not None else None
        ),
        "language_interval_steps": built["lang_interval"],
    }
    # contact force-fact provenance: static owner/frame/unit/bodies metadata
    # lives in meta, never in per-step records.
    contact_manager = sensing["contact_manager"]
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
        out_dir, shard_steps=_config_int(col_cfg.get("shard_steps", 1000)), meta=dict(meta)
    )
    logger = DataCollectLogger(
        cfg,
        out_dir,
        num_envs,
        total_steps=total_steps,
        policy_dt=policy_dt,
        log_interval=_config_int(col_cfg.get("log_interval", 500)),
    )
    print(f"[collect] output dir: {out_dir}", flush=True)

    # The run's one value store exists BEFORE the sink build: a custom sink
    # receives its publisher as the write-only construction context, and the
    # store predates the bridge/wiring seam so it joins the rewind providers
    # exactly once.  Constructing it after either would leave a producer with
    # no transport.
    values = ValueStore(num_envs, device)
    sinks = _build_sinks(
        spec,
        cfg,
        env,
        adapter,
        writer,
        logger,
        built["language_gen"],
        built["lang_interval"],
        recorder,
        num_envs,
        total_steps,
        device,
        policy_dt,
        out_dir,
        seed,
        built["command_dim"],
        sensing["contact_manager"],
        director_config,
        values.publisher("sink"),
        effective_groups,
        selections,
        selected_sink_factories,
    )
    assert bridge_config is not None  # a sync build parsed it at step 2
    wiring = _build_bridge_and_wiring(
        spec,
        cfg,
        bridge_config,
        backend_label,
        env,
        adapter,
        sensing["camera_manager"],
        out_dir,
        sinks["metrics_source"],
        sinks["sink"],
        sinks["timeline"],
        sinks["director"],
        sinks["event_log"],
        sinks["watch_specs"],
        sinks["stop_when"],
        num_envs,
        replay_spec=sync.replay,
        scene_ops_factory=runtime.bindings.scene_ops,
    )

    seal_runtime()
    # Command-sampler lifecycle: this is the one live-instance construction
    # seam, so bind the env and the run's value store here exactly once per
    # built run -- before the runner exists.  A run constructs exactly one
    # runner kind, so there is no later selection that could rebind.
    if sampler is not None:
        sampler.bind_env(env)
        sampler.bind_values(values)
    # the store joins the checkpoint payload once (runner-owned provider);
    # its values persist until overwritten -- no automatic clear/reset.
    wiring["rewind_providers"].append(values)

    # The one default SyncRunner owns the policy output stack.  It receives
    # every constructed resource exactly once; the returned _LiveRun adopts
    # that same runner instead of storing a second copy.
    from unigym.runner.sync import SyncRunner, _adapter_joint_targets_for
    from unigym.runtime.rewind_providers import RunnerLifecycleProvider

    runner_cfg = spec.runner
    runner = SyncRunner.from_build(
        cfg,
        runner_cfg,
        env,
        adapter=adapter,
        sampler=sampler,
        termination=term_group,
        sink=wiring["sink"],
        writer=writer,
        logger=logger,
        recorder=recorder,
        replay=wiring["replay"],
        values=values,
        rewind_providers=wiring["rewind_providers"],
        stop_when=wiring["stop_when"],
        artifacts_dir=artifacts_dir,
        out_dir=out_dir,
        reset_on_termination=reset_on_termination,
        reset_mask_fn=runner_cfg.get("reset_mask_fn"),
        auto_reset=bool(runner_cfg.get("auto_reset", True)),
        adapter_joint_targets=_adapter_joint_targets_for(
            env,
            spec.adapter_name or getattr(adapter, "_unigym_name", None),
        ),
        action_groups=effective_groups,
        control_dt=policy_dt,
    )
    wiring["rewind_providers"].append(RunnerLifecycleProvider(runner))
    return _LiveRun(
        env=env,
        runner=runner,
        bridge=wiring["bridge"],
        artifacts_dir=artifacts_dir,
        out_dir=out_dir,
    )


def build_run(spec: RunSpec, sync: SyncConfig) -> Run:
    """Build one ``Run`` session around an already frozen *spec* + *sync*.

    This is the CLI/test entry point that skips config parsing and returns the
    public :class:`~unigym.run.api.Run` with live resources attached.
    """
    from ..api import Run

    return Run._from_spec(spec, sync).build()
