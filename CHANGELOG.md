# Changelog

## v0.111.0 - Unreleased

Breaking: the N1 core executes one neutral MuJoCo path.

- `mujoco` is the only canonical backend. MuJoCo Warp and Isaac Lab backends,
  their CI lanes/jobs and their test directories were removed.
- `NeutralEnv` is the sole MuJoCo `EnvBackend`, composed over the neutral
  `unigym.backend_contract.Backend`. The old MuJoCo env and shared mjfamily
  paths are gone.
- The internal `unigym.backends.mujoco_next` package was promoted to
  `unigym.backends.mujoco`; its tests were renamed accordingly.
- Camera, contact-group, prop, director, rewind, model-IR, query, native
  handle, watchers, daemon, trace and simulation-facade surfaces were removed
  from the neutral path. Removed CLI commands fail fast with a teaching error
  instead of importing a deleted module.
- `EnvBackend` is trimmed to the neutral surface: one articulation in N1,
  explicit state writes, named-action stepping, typed observations and a
  tensor-only record. Unsupported features fail before engine construction.
- CI, `ci/compat.toml`, test selectors, marker tables and documentation now
  describe only the `d0`, `integration` and `mujoco` lanes.


Breaking: config blueprint vocabulary is unified as `XxxConfig`.

- Declaration blueprints are renamed to `XxxConfig`; the runtime product keeps
  its bare name. No compatibility aliases are provided.
- Resolved results lose the `Plan` vocabulary: `ControlSet` (still reachable as
  `env.control_plan`), `ScenePresetResolution` and `SinkChain`.
- `SyncOutputSpec` / `SyncReplaySpec` are folded into `SyncConfig` fields
  (`out_dir`, `artifacts_dir`, `output_root`, `replay_*`).
- The daemon request DTO `core.run_ops.RunSpec` becomes `RunStartConfig`, so
  the `RunSpec` name no longer collides with the run blueprint.

Migration:

| Old | New |
|---|---|
| `unigym.run.spec.RunSpec` | `unigym.run.spec.RunConfig` |
| `core.run_ops.RunSpec` | `core.run_ops.RunStartConfig` |
| `ArticulationSpec` / `JointSpec` | `ArticulationConfig` / `JointConfig` |
| `CameraSpec` / `ContactGroupSpec` | `CameraRigConfig` / `ContactGroupConfig` |
| `PropSpec` / `SiteSpec` | `PropConfig` / `SiteConfig` |
| `ProviderParamSpec` / `ContactSpec` | `ProviderParamConfig` / `ContactIntentConfig` |
| `ControlSpec` / `ControlGroupSpec` | `ControlConfig` / `ControlGroupConfig` |
| `OrderedActionSpec` | `OrderedActionConfig` |
| `SinkSpec` / `CollectSinkSpec` | `SinkConfig` / `CollectSinkConfig` |
| `WatchSpec` / `ProbeRequest` / `CollisionPairSpec` | `WatchConfig` / `ProbeConfig` / `CollisionPairConfig` |
| `AssetFieldSpec` | `AssetFieldConfig` |
| `AssetPlan` / `CameraFrameSpec` / `SpawnSpec` | `AssetResolver` / `CameraFrameContract` / `SpawnCommand` |
| `ResolvedControlPlan` / `ScenePlan` / `SinkPlan` | `ControlSet` / `ScenePresetResolution` / `SinkChain` |
| `SyncOutputSpec` / `SyncReplaySpec` | `SyncConfig` output and `replay_*` fields |

Breaking: run build responsibility and config ownership moved to domain owners.

- `RunConfig` no longer has `props`, `contacts`, `director` or `terminations`.
  Those sections stay in `spec.cfg` and are parsed by their owners.  The
  constructor keywords `props=` / `contacts=` / `director=` /
  `terminations=` are removed with the fields.
- The per-output `artifacts` declaration is removed.  `--no-artifacts` remains
  a CLI knob consumed by `collect_cli`'s artifact-dir resolution and is not
  duplicated on the output fields.
- `build_live` is now orchestration only: it parses/validates every section
  before env allocation, then calls owner parsers and owner factories in a
  fixed order.  Domain parsers receive explicit sections, never `RunConfig` or
  the whole run config.
- Section parsers/factories and their owners:
  - `runtime.bridge_config.parse_bridge_config` / `build_bridge`;
  - `cameras.config.parse_camera_config` / `mount_body_cameras`, and
    `cameras.build_camera_manager(CameraConfig, ...)`;
  - `contacts.config.parse_contact_config` / `fixture_prop_names`, and
    `contacts.build_contact_manager(ContactConfig | None, ...)`;
  - `recorder.config.parse_recorder_config`, and
    `recorder.build_recorder(RecorderConfig, ...)`;
  - `director.config.parse_director_config`, and
    `Director(config=DirectorConfig, ...)`;
  - `runtime.randomization.parse_events_config` / `build_events`;
  - `terminations.config.build_core_termination_group`;
  - `env.lighting.resolve_effective_lighting`;
  - `runner.sinks.declarations.resolve_sink_plan` / `SinkChain`,
    `runner.sinks.collect.build_collect_sink` and
    `runner.sinks.selection` stop/metric helpers;
  - `runner.replay.build_trace_replay`;
  - `core.identity.build_run_identity` / `world_id` /
    `initializer_reset_seed`;
  - `watchers.config.load_watch_specs`;
  - `assets.plan.build_asset_plan`;
  - `env.backends.base.assert_run_env_ownership`;
  - `packs.actuators.materialize_pack_actuators`;
  - `actuators.config.reject_removed_actuator_sources`.
- Programmatic authoring and the spec freeze moved out of the private build
  package: `unigym.run._build.assembly` -> `unigym.run._spec.assembly` and
  `unigym.run._build.spec_inputs` -> `unigym.run._spec.inputs`.  Pure config
  narrowing helpers live in `unigym.run._config`.  There is no re-export shim
  for the old paths.
- The private build package keeps only composition: `_shared.RunEnv`,
  `meta`, `env`, `robot`, `sensing`, `output` and `bridge`.

Migration:

| Old | New |
|---|---|
| `spec.props` / `spec.contacts` / `spec.director` / `spec.terminations` | `spec.cfg["props"]` / `["contacts"]` / `["director"]` / `["terminations"]` |
| `the per-output artifacts field` | no field; `--no-artifacts` is a CLI-only knob |
| `from unigym.run._build.assembly import ...` | `from unigym.run._spec.assembly import ...` |
| `from unigym.run._build.spec_inputs import ...` | `from unigym.run._spec.inputs import ...` |
| `from unigym.run._build._shared import _config_*` | `from unigym.run._config import _config_*` |
| `build_camera_manager(cameras, obs, ...)` | `parse_camera_config(...)` then `build_camera_manager(config, backend=..., ...)` |
| `build_contact_manager(cfg, ...)` | `parse_contact_config(...)` then `build_contact_manager(config, ...)` |
| `build_recorder(cfg, ...)` | `build_recorder(parse_recorder_config(...), ...)` |
| `Director(env, cfg=...)` | `Director(env, config=DirectorConfig(...), ...)` |

Breaking: sink, output and replay configuration are runner-owned.

- `RunConfig` no longer has `output`, `replay`, `sinks` or `custom_sink`.
  `Run.spec` is session/engine intent only.  After a build, read the resolved
  paths from `run.out_dir` / `run.artifacts_dir` (read-only) or
  `run.runner.out_dir` / `run.runner.artifacts_dir`.
- `Run` no longer has `sink=` / `sinks=` keywords.  The config keys `sink` /
  `sinks` remain the declaration surface and are reachable programmatically
  through `Run(..., sink={...})` / `Run(..., sinks=[...])` as ordinary
  top-level config overrides.  `Run.minimal`, `Run.from_config` and `load`
  have no sink keyword.
- `unigym.run` exports only `RunConfig` and `build_spec`; `unigym/run/sink.py`
  is removed.  Sink declarations moved to `unigym.runner.sinks`
  (`SinkConfig`, `CollectSinkConfig`, `SinkContext`, `SinkFactory`,
  `SinkDeclaration`, validation and factory resolution).  There is no
  compatibility shim for the old import paths.
- `OutputSpec` / `ReplaySpec` are gone.  Their replacements are the output
  fields and the `replay_*` fields on
  `unigym.runner.sync_config.SyncConfig`.  `parse_sync_config` is the single
  owner of the `sink:` / `sinks:` grammar, output paths and `--replay*`
  options.
- `build_live(spec, sync)` / `build_run(spec, sync)` require the parsed
  `SyncConfig`; there is no implicit default.  `Run` keeps the sync config
  only until a successful build and then drops it.
- An external run rejects `sink:` / `sinks:` / `replay:` with a teaching
  `ConfigError` (external owns no output stack or replay).  Output path knobs
  (`output_dir`, `no_artifacts`, `output_root`) stay accepted for env
  scene-artifact resolution.
- Inspect builds replace the runner output config with a temporary directory
  before any env is created.

Migration:

| Old | New |
|---|---|
| `from unigym.run import SinkConfig` | `from unigym.runner.sinks import SinkConfig` |
| `from unigym.run.sink import ...` | `from unigym.runner.sinks.declarations import ...` |
| `from unigym.run.spec import OutputSpec` | `SyncConfig` output fields (`out_dir` / `artifacts_dir` / `output_root`) |
| `from unigym.run.spec import ReplaySpec` | `SyncConfig` `replay_*` fields |
| `Run(sink=SinkConfig(...))` | `sink:` in config, or `Run(..., sink={"factory": "pkg.mod:make_sink"})` |
| `Run(sinks=[...])` | `sinks:` in config, or `Run(..., sinks=[{...}])` |
| `Run.from_config(path, sink=...)` | edit the config's `sink:` / `sinks:` section |
| `build_run(spec)` / `build_live(spec)` | `build_run(spec, sync)` / `build_live(spec, sync)` |
| `spec.output` / `spec.replay` / `spec.sinks` | `run.out_dir` / `run.runner.*` after build, or `SyncConfig` at the build boundary |

Breaking: state writes are env-owned.

- Removed `Run.set_root_state`, `Run.set_joint_state` and `Run.settle`.  Build
  the run first and call `run.env.set_root_state` /
  `run.env.set_joint_state` / `run.env.settle`.
- The three methods are now declared on `EnvBackend`.  `Trait.STATE_WRITE`
  remains the capability metadata, and `assert_backend_contract` still does
  not require the optional state-write face.

Breaking: native handles and model edits are env-owned.

- Removed `Run.native` and `Run.model_edit`.  Build the run first and call
  `run.env.native(backend)` / `run.env.model_edit()`.  The env validates its
  own backend name and closed state; the `Trait.NATIVE_HANDLE` /
  `Trait.MODEL_EDIT` metadata is unchanged.

Breaking: `Run.cfg` is removed.

- The normalized effective config is owned by the frozen spec: read
  `run.spec.cfg`.  There is no alias or deprecation window.  A `Run` freezes
  its construction inputs once and drops them after `run.spec`, so it no
  longer retains the raw config or the builder knobs.
- Programmatic authoring and the spec freeze live in `unigym.run._spec`
  (`assembly.py`, `inputs.py`) with shared config helpers in
  `unigym.run._config`; `run.api` keeps only the public factories and the live
  session.  The private build package's `build_live` / `build_run` exports are
  lazy (PEP 562), so importing `unigym.run.api` does not import a composition
  engine.

Breaking: the runner kind is required at `Run` construction.

- `Run(cfg, runner="sync" | "external", ...)`,
  `Run.from_config(path, runner=...)`, `Run.minimal(..., runner=...)` and
  `load(path, runner=...)` require the kind.  There is no default and no
  dynamic selection: the kind freezes into `RunConfig.runner_kind` and
  `build_live` constructs exactly that runner.
- Removed `Run.select_runner`, `Run.external`, `_runner_kind` switching and
  the "kind changed after stepping" error.  `run.runner` is now a property
  returning the active runner object.  For an action-driven `run()` loop,
  construct `ExternalRunner(env, action_fn=...)` directly; `run.step(actions)`
  remains the `Run`-level external path.
- `runner="external"` builds the env plus one standalone `ExternalRunner` only:
  no sink, `ShardWriter`, `DataCollectLogger`, `Recorder`, collect output dir,
  bridge or rewind stack.  A config that declares `sink:`/`sinks:`,
  `recorder.enabled`, a director or bridge wiring with `external` fails fast
  with a teaching `ConfigError`.
- `Run.step(actions=None, command=None)` requires `actions` for external runs
  and forwards `command`; sync runs reject `command`.  `Run.steps` stays
  sync-only.
- `SimulationBuilder` and `SimulationBuilder.from_config` construct the run
  with `runner="external"` and read its `run.runner` property.

Breaking: `ExternalRunner` is now a standalone env driver.

- `ExternalRunner(env, *, action_fn=None)` replaces
  `ExternalRunner.from_instance(instance)` and no longer subclasses
  `SyncRunner`.  It owns only the tick clock and the borrowed env: no
  adapter, sampler, termination, sink, writer, logger, recorder, values,
  replay or rewind stack.
- `step(actions, command=None)` forwards the command to
  `env.step(actions, cmd=command)`.  It never auto-resets and never evaluates
  termination (`StepResult.terminated` is always `None`); the caller owns the
  command, termination decisions and output.
- `tick(None)` raises a teaching error; `run(stop_when=...)` requires both an
  `action_fn` and an explicit `stop_when` and returns `{}`.
- `Run.step(actions=None, command=None)` requires actions for the external
  runner and forwards `command`; the sync runner rejects `command`.
  `Run.steps()` stays sync-only.

Breaking: the runner surface owns only execution resources.

- `SyncRunner` no longer accepts `cfg`, `artifacts_dir` or `out_dir`; the
  rollout length is the scalar `total_steps` argument and `Run` owns the
  resolved paths.
- The env is the single owner of `num_envs`, `controls` and `action_groups`.
  The runner reads them from the env and no longer caches `_num_envs`,
  `controls`, `action_groups` or `_action_spec`.
- `Run` owns the immutable `RunIdentity`.  The build computes it once, exposes
  it as `run.identity`, and passes the same object explicitly to `SyncRunner`
  and every `SinkContext`.  `run.env` is never stamped with `run_identity`.
- Adapter policy metadata (`adapter_groups`, the selected
  `adapter_joint_targets`) is passed to `SyncRunner` by the build; a built env
  no longer exposes `adapter_groups` or `adapter_joint_targets`.
- The semi-public `SyncRunner` constructor changed accordingly; use
  `SyncRunner.from_build` or `Run`, not the constructor.

Breaking: the Gymnasium runners and `unigym.make` are removed from core.

- Removed `unigym.runner.gym` (`GymEnvRunner`, `GymVectorRunner` and the
  `GymRunner` alias), `Run.gym()`, and `unigym.make`.  `unigym.runner` now owns
  exactly two kinds, `sync` and `external`; `make_runner` no longer takes an
  `instance` or gym-only `reward_fn`/`max_steps` options.
- `unigym.make` no longer exists: `import unigym; unigym.make` raises
  `AttributeError`.  The run constructors accept only `runner="sync"` or
  `runner="external"`; the removed gym kinds are rejected by that required
  kind.
- Migration: build a Gymnasium facade outside core (for example in the external
  `unigym-rl` package) on top of the public `Run`/`EnvBackend`/`NamedAction`
  contracts.  Core no longer imports or exposes Gymnasium vocabulary at the
  runner boundary.

## 0.110.0

Breaking release: the pack model v2 cutover removes the transitional pack
modules and names. There is no compatibility shim.

- Removed the `unigym.packs.catalog` and `unigym.packs.runtime` modules and the
  `PackCatalog`, `CatalogEntry`, `PackInfo`, `ResourceInfo`, `ActivationHandle`,
  `ProviderInfo`, `AssetContext`, `PackManifestV1`, `ProvidedItem` and
  `PackRuntime` names. Packs are `Pack` values, stored items are `PackItem`
  values, live providers are `ProviderRef` projections, and the searchable,
  resource-resolving, activating owner is `PackLoader`.
- `PackSet` now owns the duplicate pack-name and duplicate `(face, name)` rule
  that lived in the deleted catalog module. `PackSet` stays a pure index; the
  loader owns `from_pack_set`, resources and activation.
- Removed `Pack.provides`; read `Pack.items` or call `Pack.items_for(...)`.
  `PackItem.resource`/`.entrypoint`/`.id` remain read-only projections over the
  stored locator and name.
- `unigym.pack_api` and `unigym.packs` export none of the removed names.
- Added the packaged `unigym.examples.manual_driver` quickstart: run it with
  `python -m unigym.examples.manual_driver`; the tiny MJCF ships as package data.

## 0.109.0

Additive release: the run-scoped `ValueStore` gains a synchronous
value-change subscription face.  There is no other semantic change and no
benchmark or evaluation behavior is restored.

- Added the additive run-scoped `ValueStore.subscribe(callback, *, names=None)`
  surface: synchronous value-change callbacks after a successful publish or a
  value-removing clear, registration order, isolated copies and an idempotent
  unsubscribe.  A `CommandSampler` bound to the concrete store can react at the
  publication boundary with one-tick latency; polling `ValueView` reads remain
  two-tick.  `StepValues` and `ValuePublisher` stay non-subscribable; there is
  no event bus, asynchronous delivery or history.
- Subscription filters are exact declared names (`names=None` means every
  name): there is no wildcard/pattern grammar, no event history and no rewind
  notification.  A callback must not mutate the store; a re-entrant publish,
  clear or rewind from a callback is a contract error.
- `ValueStore.subscribe` is the only new public surface.  Subsystem schemas and
  the 0.108 benchmark-removal contract are unchanged.

## 0.108.0

Breaking release: core no longer ships a built-in benchmark or evaluation loop.
The external `unigym-bench` package is the replacement.

- Removed the `unigym.benchmarks` package, the `unigym.runner.evaluation`
  package (`EvaluationSession`, `EpisodeBuffer`, `EpisodeEvaluator`), the
  benchmark task providers and their catalog, the built-in benchmark reporter,
  and the `benchmarks` CLI.  There is no compatibility shim.
- Removed the run `mode` (`collect` / `benchmark` / `both`).  A run now always
  uses the explicit sink selection (`sinks:`, the one-custom-sink `sink:`
  shorthand, or the built-in `CollectSink` default) and the run never selects a
  benchmark or evaluation sink.
- Removed `episode_length_s` and the episode clock/horizon they fed: the env
  key, the `Run(...)` argument, the `EnvSpec` field, the duration range and the
  benchmark `timeout_s` / `timeout_steps` deadline.  Core derives no due mask of
  its own; an episode ends through a backend-owned due mask, a sink terminal or
  an explicit `runner.terminate(...)` boundary.
- Removed the top-level `benchmark:` config section and the core
  `benchmark_report.json` / `results.json` artifacts.  A custom sink owns its
  scoring and report files.
- `meta.json` and `summary.json` no longer emit `episode_length_s` or
  `episode_length_range`.  The data schema version is unchanged because the
  remaining fields keep their meaning; consumers that read the removed keys
  must stop doing so.

## 0.107.0

Breaking release: the run-scoped channel is now the managed value store.

- Removed the `unigym.signals` module and its `SignalBus`, `SignalView` and
  `SignalPublisher` API.  There is no compatibility shim.
- A run owns one `unigym.values.ValueStore`; `SinkContext.values` is a
  write-only `ValuePublisher`, `RunInstance.values` exposes the store, and
  `CommandSampler.bind_values` receives the live `ValueView`.
- Managed values transport per-env dense tensors or JSON-safe trees, with
  first-writer-wins ownership and isolated copies on read.  The store is the
  `"values"` rewind provider with the schema-2 `{schema, values, writers}`
  payload; the old flat signal-style payload is rejected.
- `bundle["step"]` carries the pre-`on_step` `EnvStepContext` value snapshot and
  `bundle["final_step"]` the post-`on_step` snapshot on due ticks; both are
  `None` at `on_step_end`, and a rewind never builds a final context.
- Explicitly selected observations are published under `obs/<key>` through the
  store; cameras and depth are never published.
- Replaced `docs/contracts/signal_bus_contract.md` with
  `docs/contracts/value_store_contract.md` and updated the runner, command
  sampler, evaluation, watchers and pack API contracts.
