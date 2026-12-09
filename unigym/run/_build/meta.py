"""The run build orchestrator: frozen spec -> live run, and the Run factory."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from unigym._typing import JsonValue
from unigym.actuators.config import reject_removed_actuator_sources
from unigym.actuators.ir import validate_drive_law_matrix
from unigym.assets.plan import build_asset_plan
from unigym.backends.compose import backend_runtime
from unigym.core.identity import build_run_identity, initializer_reset_seed
from unigym.logger import DataCollectLogger
from unigym.run._config import (
    _config_float,
    _config_int,
)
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
    build_control_plan,
    build_control_runtimes,
    control_key,
)
from unigym.terminations.config import build_core_termination_group

from .bridge import _build_bridge_and_wiring
from .backend_config import configure_component_backends
from .env import _build_component_env, _pd_gains_for_controls
from .output import build_collect_output
from .robot import build_robot_setup

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.backend_contract import Backend
    from unigym.backends.compose import BackendRuntime
    from unigym.commands.base import CommandSampler
    from unigym.components.observation import BackendObservationComponent
    from unigym.core.identity import RunIdentity
    from unigym.observation import ObservationConfig, ObservationSchema
    from unigym.io.writer import ShardWriter
    from unigym.language.base import LanguageGenerator
    from unigym.packs.loader import PackLoader
    from unigym.run.spec import RunConfig
    from unigym.runner.base import Runner
    from unigym.runner.sync_config import SyncConfig
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.bridge import Bridge
    from unigym.runtime.bridge_config import BridgeConfig
    from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime, ControlSet
    from unigym.terminations import TerminationGroup
    from unigym.values import ValueStore

    from ..api import Run
    from .bridge import _WiringBundle


@dataclass(frozen=True)
class _LiveRun:
    """The live resources one build produces; ``Run`` adopts these fields.

    ``bridge`` is ``None`` for an external-only run: that runner owns no
    collect bridge or output stack.
    """

    env: Backend
    runner: Runner
    bridge: Bridge | None
    out_dir: str | None
    identity: RunIdentity
    env_owned_by_runner: bool = False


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
    contacts: dict[str, dict[str, JsonValue]]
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
    backend: Backend
    articulations: Mapping[str, ArticulationRuntime]
    observation_config: ObservationConfig | None
    observation_schema: ObservationSchema | None
    sampler: CommandSampler | None
    adapter: Adapter
    policy_dt: float
    command_dim: int
    language_gen: LanguageGenerator | None
    lang_interval: int
    controls: tuple[ControlRuntime, ...]
    control_plan: ControlSet
    pd_gains: dict[tuple[str, str], tuple[float, float]]
    decimation: int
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
    values: ValueStore
    wiring: _WiringBundle


def _parse_build_sections(
    spec: RunConfig,
    sync: SyncConfig,
    cfg: dict[str, JsonValue],
) -> _BuildSections:
    """Parse every build section before backend and env allocation."""
    reject_removed_actuator_sources(cfg)
    loader = spec.pack_runtime
    # The runner kind is frozen in the spec.  Only a sync run owns the collect
    # output stack (writer/logger/recorder/bridge); an external run leaves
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
    # Backend selection and pack materialization run only after every section
    # parser has accepted the config, so an invalid config fails before any
    # registration side effect.
    backend_label = spec.backend
    runtime = backend_runtime(backend_label)
    return _BuildSections(
        output_enabled=output_enabled,
        backend_label=backend_label,
        runtime=runtime,
        loader=loader,
        bridge_config=bridge_config,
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
    articulations: Mapping[str, ArticulationRuntime],
    device: str,
    env_cfg: dict[str, JsonValue],
    num_envs: int,
    seed: int,
    policy_dt: float,
    schema: ObservationSchema,
    model_revision: int = 0,
) -> RunIdentity:
    """Compute the run's immutable identity facts once, from the built env."""
    identities = tuple(
        (str(name), str(runtime.profile.name if runtime.profile is not None else name))
        for name, runtime in articulations.items()
    )
    return build_run_identity(
        backend=str(spec.backend),
        device=str(device),
        num_envs=num_envs,
        seed=seed,
        policy_dt=policy_dt,
        sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
        reset_seed=initializer_reset_seed(env_cfg),
        world_id=_scene_identity(env_cfg),
        articulations=identities,
        observation_schema_version=int(getattr(schema, "version", 1) or 1),
        model_revision=int(model_revision),
    )


def _build_primary(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    sections: _BuildSections,
    *,
    out_dir: str,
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
    # reset_on_termination merges the condition component's terminated rows.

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
        spec, cfg, runtime, device, num_envs, asset_plan
    )
    profiles = robot["profiles"]
    adapter = robot["adapter"]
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
    effective_groups = build_effective_action_groups(spec.action_spec, control_runtimes)
    contact = configure_component_backends(
        selections=spec.components,
        num_envs=num_envs,
        device=torch.device(device),
        policy_dt=policy_dt,
        config_path=spec.config_path,
    )
    component_built = _build_component_env(
        spec,
        cfg,
        env_cfg,
        device=device,
        num_envs=num_envs,
        backend_name=runtime.spec.name,
        profiles=profiles,
        observations=spec.observations,
        controls=control_runtimes,
        adapter=adapter,
        policy_dt=policy_dt,
        action_groups=effective_groups,
        contact=contact,
    )
    backend = component_built["built"].backend
    articulations = component_built["built"].articulations
    observation_config = component_built["observations"]
    observation_schema = component_built["schema"]
    sampler = component_built["sampler"]
    command_dim = component_built["command_dim"]
    resolved_policy_dt = component_built["policy_dt"]
    language_gen = component_built["language_gen"]
    lang_interval = component_built["lang_interval"]
    adapter_groups = build_adapter_groups(spec.policies)
    adapter_joint_targets = build_adapter_joint_targets(
        spec.action_spec,
        spec.policies,
        adapter_name=spec.adapter_name,
        controls=control_runtimes,
    )
    if spec.adapter_name:
        adapter._unigym_name = spec.adapter_name
        # articulated-prop action groups are declared by ``objects:`` sugar and
        # materialized by the backend as prop control runtimes; the emitting
        # adapter owns them (the config's action_spec cannot name them).  This
        # policy-ownership table is introspection metadata, not routing input.
        prop_groups = tuple(
            control_key(control) for control in control_runtimes if control.prop
        )
        if prop_groups:
            owned = tuple(adapter_groups.get(spec.adapter_name, ()))
            adapter_groups[spec.adapter_name] = owned + prop_groups
    identity = _build_identity(
        spec,
        articulations=articulations,
        device=device,
        env_cfg=env_cfg,
        num_envs=num_envs,
        seed=seed,
        policy_dt=resolved_policy_dt,
        schema=observation_schema,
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
        backend=backend,
        articulations=articulations,
        observation_config=observation_config,
        observation_schema=observation_schema,
        sampler=sampler,
        adapter=adapter,
        policy_dt=resolved_policy_dt,
        command_dim=command_dim,
        language_gen=language_gen,
        lang_interval=lang_interval,
        controls=tuple(control_runtimes),
        control_plan=control_plan,
        pd_gains=_pd_gains_for_controls(control_runtimes, actuation_plans),
        decimation=_config_int(env_cfg.get("decimation", 4)),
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
    """Build the terminations/meta/writer/logger/values/bridge stack."""
    spec = primary.spec
    cfg = primary.cfg
    env_cfg = primary.env_cfg
    col_cfg = primary.col_cfg
    out_dir = primary.out_dir

    term_group = build_core_termination_group(
        cfg.get("terminations"),
        mode=spec.termination_mode,
        config_path=spec.config_path,
    )
    print(f"[collect] terminations: {term_group.names} " f"(mode={term_group.mode})", flush=True)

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
            for name, art in primary.articulations.items()
            for control in [
                next(
                    row
                    for row in primary.controls
                    if row.articulation == name and row.role == "body"
                )
            ]
        },
        "command_dim": primary.command_dim,
        "obs_collect_overridden": (
            type(primary.adapter).compute_obs_collect is not Adapter.compute_obs_collect
        ),
        "language_generator": (
            type(primary.language_gen).__name__
            if primary.language_gen is not None
            else None
        ),
        "language_interval_steps": primary.lang_interval,
    }
    meta["terminations"] = cfg.get("terminations")
    meta["init_pose"] = cfg.get("init_pose")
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
    schema = primary.observation_schema
    if schema is not None:
        meta["observations"] = schema.to_meta()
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

    # The run's one value store exists before any component or bridge is
    # built: producers publish into it from their first hook.
    from unigym.values import ValueStore

    values = ValueStore(primary.num_envs, primary.device)
    assert sections.bridge_config is not None  # a sync build parsed it
    wiring = _build_bridge_and_wiring(
        spec,
        cfg,
        sections.bridge_config,
        primary.backend_label,
        primary.backend,
        primary.adapter,
        out_dir,
        primary.num_envs,
        observation_keys=(
            () if primary.observation_schema is None
            else tuple(primary.observation_schema.record_keys())
        ),
        step_dt=primary.policy_dt,
    )
    return _SyncStack(
        term_group=term_group,
        writer=writer,
        logger=logger,
        values=values,
        wiring=wiring,
    )


def _observation_component(primary: _PrimaryBuild) -> BackendObservationComponent:
    """Build the one observation component shared by the runner paths."""
    from unigym.components.observation import BackendObservationComponent

    observations = primary.observation_config
    schema = primary.observation_schema
    if observations is None or schema is None:
        raise RuntimeError("the build produced no observation contract")
    return BackendObservationComponent(
        observations=observations,
        schema=schema,
        num_envs=primary.num_envs,
        device=primary.device,
    )


def _build_runner(primary: _PrimaryBuild, stack: _SyncStack) -> Runner:
    """Construct the one default component runner over the neutral backend."""
    from unigym.components.bridge import BridgeOutputComponent
    from unigym.runner.sync import ComponentRunner

    from .components import build_component_pipeline, build_external_components

    backend = primary.backend
    observation = _observation_component(primary)
    schema = primary.observation_schema
    if schema is None:  # pragma: no cover - _observation_component enforces it
        raise RuntimeError("the build produced no observation schema")
    facts = {
        name: articulation_facts(art, control)
        for name, art in primary.articulations.items()
        for control in [
            next(
                row
                for row in primary.controls
                if row.articulation == name and row.role == "body"
            )
        ]
    }
    collect = build_collect_output(
        writer=stack.writer,
        logger=stack.logger,
        adapter=primary.adapter,
        controls=primary.control_plan.controls,
        articulation_facts=facts,
        language_gen=primary.language_gen,
        lang_interval=primary.lang_interval,
        num_envs=primary.num_envs,
        total_steps=primary.total_steps,
        device=primary.device,
        policy_dt=primary.policy_dt,
        out_dir=primary.out_dir,
        seed=primary.seed,
        command_dim=primary.command_dim,
        action_groups=primary.effective_groups,
        record_values=tuple(schema.record_keys()),
    )
    bridge_output = BridgeOutputComponent(
        bridge=stack.wiring["bridge"],
        collect=collect,
        num_envs=primary.num_envs,
        device=primary.device,
    )
    sampler = primary.sampler
    if sampler is not None:
        sampler.bind_values(stack.values)
    import torch

    external_components = build_external_components(
        selections=primary.spec.components,
        num_envs=primary.num_envs,
        device=torch.device(primary.device),
        policy_dt=primary.policy_dt,
        values=stack.values,
        config_path=primary.spec.config_path,
        output_dir=primary.out_dir,
        run_dir=primary.out_dir,
    )
    pipeline = build_component_pipeline(
        backend=backend,
        articulations=primary.articulations,
        controls=primary.controls,
        action_groups=primary.effective_groups,
        observation_component=observation,
        adapter=primary.adapter,
        sampler=sampler,
        policy_dt=primary.policy_dt,
        decimation=primary.decimation,
        pd_gains=primary.pd_gains,
        outputs=(collect, bridge_output),
        term_group=stack.term_group,
        reset_on_termination=bool(primary.spec.runner.get("reset_on_termination", False)),
        external_components=external_components,
    )
    runner_cfg = primary.spec.runner
    return ComponentRunner(
        backend,
        pipeline.components,
        total_steps=primary.total_steps,
        decimation=primary.decimation,
        values=stack.values,
        auto_reset=bool(runner_cfg.get("auto_reset", True)),
        stop_when=stack.wiring["stop_when"],
        run_identity=primary.identity,
        output_dir=primary.out_dir,
        run_dir=primary.out_dir,
        terminate_observers=external_components,
    )


def _build_external_runner(primary: _PrimaryBuild) -> Runner:
    """Construct the caller-driven component runner with no output stack."""
    import torch

    from unigym.runner.external import ExternalRunner
    from unigym.values import ValueStore

    from .components import build_external_components, build_external_pipeline

    values = ValueStore(primary.num_envs, primary.device)
    external_components = build_external_components(
        selections=primary.spec.components,
        num_envs=primary.num_envs,
        device=torch.device(primary.device),
        policy_dt=primary.policy_dt,
        values=values,
        config_path=primary.spec.config_path,
        output_dir=None,
        run_dir=None,
    )
    pipeline, action = build_external_pipeline(
        articulations=primary.articulations,
        controls=primary.controls,
        action_groups=primary.effective_groups,
        observation_component=_observation_component(primary),
        decimation=primary.decimation,
        pd_gains=primary.pd_gains,
        external_components=external_components,
    )
    return ExternalRunner(
        primary.backend,
        pipeline,
        action_component=action,
        values=values,
        terminate_observers=external_components,
    )


def build_live(spec: RunConfig, sync: SyncConfig) -> _LiveRun:
    """Construct every live resource of one run from ``spec`` + ``sync``."""
    from unigym.registration import RegistrationPhase, at_least_phase, seal_runtime

    at_least_phase(RegistrationPhase.ASSEMBLE)
    from ..spec import require_runner_kind

    require_runner_kind(spec.runner_kind, spec.config_path)
    out_dir = sync.out_dir
    if out_dir is None:
        raise RuntimeError("run output directory is unresolved")
    sections = _parse_build_sections(spec, sync, spec.cfg)
    primary = _build_primary(
        spec,
        spec.cfg,
        sections,
        out_dir=out_dir,
    )
    try:
        if not sections.output_enabled:
            # External-only build: the caller owns the clock, command, termination
            # and every output.  No writer/logger/values/bridge stack is
            # allocated, and no collect output dir is created; the neutral backend
            # plus one caller-driven component runner is the whole run.
            seal_runtime()
            return _LiveRun(
                env=primary.backend,
                runner=_build_external_runner(primary),
                bridge=None,
                out_dir=primary.out_dir,
                identity=primary.identity,
                env_owned_by_runner=True,
            )

        stack = _build_sync_stack(primary, sections, sync)
        seal_runtime()
        runner = _build_runner(primary, stack)
        return _LiveRun(
            env=primary.backend,
            runner=runner,
            bridge=stack.wiring["bridge"],
            out_dir=primary.out_dir,
            identity=primary.identity,
            env_owned_by_runner=True,
        )
    except BaseException:
        # A failure after the backend exists but before a returned _LiveRun owns
        # it must not leak a live engine.  Runner/bridge ownership takes over
        # only once construction succeeds.
        primary.backend.close()
        raise


def build_run(spec: RunConfig, sync: SyncConfig) -> Run:
    """Build one ``Run`` session around an already frozen *spec* + *sync*.

    This is the CLI/test entry point that skips config parsing and returns the
    public :class:`~unigym.run.api.Run` with live resources attached.
    """
    from ..api import Run

    return Run._from_spec(spec, sync).build()
