# Changelog

## v0.111.0 - Unreleased

Breaking: the N1 core runs one component phase loop over one neutral backend.

This is a breaking `0.x` minor. Package metadata is `0.111.0`; the release tag and
this note use `v0.111.0` (see `AGENTS.md` §5.1).

- `mujoco` is the only canonical backend. MuJoCo Warp and Isaac Lab backends,
  their CI lanes/jobs and their test directories were removed.
- `unigym.runner.ComponentRunner` owns exactly one
  `unigym.backend_contract.Backend` directly. The backend owns the engine,
  typed reads/writes, `step`, `on_reset` and `close`. There is no `Env`,
  `EnvBackend`, `NeutralEnv`, step-adapter or `unigym.env` package.
- Components run in two tick phases (`before_step`, `after_step`) ordered by a
  signed `priority` (higher first; registration order breaks ties) and expose
  `on_tick`, `after_reset` and `on_close`. Optional `before_substep` and
  `before_reset` capabilities cover software PD and pre-reset state writes.
  `after_reset` replaces `on_reset`; `COMPONENT_API` is `2`, and v1 specs are
  rejected without an alias.
- Multiple components may declare `before_substep`; they run in the same
  ordered phase as `before_step` writers before every engine substep.
- Effective action-target writes go through the runner-bound
  `ctx.action_writer`: phase-guarded, traced in a bounded `ActionTrace`,
  last-write-wins by default, with an opt-in `strict_disjoint` policy.
  `AdapterComponent` (sync) and `CallerActionComponent` (external) keep the
  canonical `action/raw`, optional `action/command` and `action/group/...`
  publication but are no longer exclusive action owners; raw backend target
  writes are a contract violation.
- Authorized components request `terminal`, `reset` or `stop` through the
  typed, tick-scoped `ctx.control_requests` channel backed by reserved
  `runtime/control/<kind>/<component>` events.  The runner drains requests at
  documented safe points, emits `runtime/termination_due` / `runtime/reset_due`,
  and keeps the final reset/stop decision.  `DueRequest` and `StopRequest` are
  removed.
- Reset order is locked: due facts, reset policy, `before_reset` writers,
  runner-owned `backend.on_reset` exactly once, `after_reset` hooks, clear.
  `ResetComponent` is a baseline-first state writer and no longer calls
  `backend.on_reset`.
- `ActionOverride`/`on_tick_override` and the `ComponentRunner.tick(...)`
  override seam are removed.  `ExternalRunner` drives a build-owned
  `CallerActionComponent`; external component API v2 code may implement
  `before_substep`, `before_reset` and `after_reset`.
- The action-source wrapper layer is deleted. `ActionSource`, `CommandSource`,
  `ControlActionComponent`, `AdapterActionSource`, `CallerActionFeed` and
  `build_adapter_env` no longer exist. Sync runs build `AdapterComponent`;
  external runs build `CallerActionComponent`. Both share `ActionLowering`
  routing, publication and guarded `ctx.action_writer` writes. `ExternalRunner`
  now takes `action_component=` instead of `action_feed=`.
- External component hook access is locked at the build boundary.  Component
  API v2 code may implement `before_substep` (only on a `before_step`
  component), `before_reset` (state writes only) and a read-only
  `on_terminate(ctx, env_ids, reason)` notification; their authorization is the
  callable hook, with no new spec boolean.  `on_tick_override`, `due_requests`
  and component-level `stop_when` are rejected by name with
  `ComponentRegistrationError`.  `before_substep` on an `after_step` component
  is a construction error and a non-callable optional hook is rejected.
  Terminal/reset/stop remain typed `ctx.control_requests`.  The external
  `on_terminate` notification runs on the explicit `ComponentRunner.terminate`
  boundary after output finalization and before any reset; `reason` is a
  read-only env-to-`Termination` mapping, and the action writer and control
  request channel are unbound, so it cannot mutate control or replace output.
- `ComponentSpec` may declare one build-time `configure_backend(build)` callback.
  The core runs it once per selected component at `ASSEMBLE`, before the neutral
  backend is constructed, with a narrow `BackendConfigurator` face (identity,
  clock, frozen options, `request_contact_capture`).  Contact requests merge into
  one superset capture; the aggregate feeds `build_backend` and appears in the
  backend's `contact_*` capabilities.  Callbacks return `None`; an exception,
  non-`None` return, malformed request or aggregate failure is a `ConfigError`
  before any backend allocation.  A callback face is sealed after return, a
  factory-returned runtime attribute named `configure_backend` is rejected, and
  the build closes the backend if a later construction step fails.
- The runtime context is the closed
  `RunnerContext(backend, value_store, action_writer, control_requests, tick,
  env_ids, component_count, output_dir, run_dir, debug_stamps, action_trace)`.
  It carries no adapter, sink, env, term group, action plan, observation plan or
  free-form metadata mapping.  `output_dir`/`run_dir` are the documented direct
  file-write roots; there is no artifact API or sandbox.
- `ValueStore` is the only inter-component value/event channel. It publishes
  frozen `ValueEnvelope`/`ValueMetadata` records with `level`/`event` lifetime,
  first-writer-wins ownership and copy-on-read isolation. The envelope reads
  are `latest`, `snapshot_envelopes`, `events` and `subscribe_envelopes`; the
  transitional payload reads (`get`, `snapshot`/`StepValues`, `subscribe`)
  remain for not-yet-migrated consumers. There is no event bus.
- Built-in components: `AdapterComponent` and `CallerActionComponent` (`action`,
  `before_step`, 0), `SamplerCommandComponent` (`action:command`, `after_step`,
  1100),
  `BackendObservationComponent` (`observation`, `after_step`, 1000),
  `AdapterObservationComponent` (`action:observation`, `after_step`, 900),
  `ConditionComponent` (`condition`, `after_step`, 500),
  `CollectOutputComponent` (`output:collect`, `after_step`, 0),
  `BridgeOutputComponent` (`output:bridge`, `after_step`, -1000) and
  `ResetComponent` (`reset`, `before_step`, very high priority; writes the
  declared baseline state first).  The runner owns the sole
  `backend.on_reset` call.
- `condition` evaluates the configured `TerminationGroup` from the
  `runtime/record/*` envelopes and publishes `runtime/alive`,
  `runtime/term_metrics`, `runtime/reset_state` and `condition/<name>` events.
  When `reset_on_termination` is enabled it issues a typed terminal request; the
  runner merges requests and emits `runtime/termination_due` /
  `runtime/reset_due` and keeps the final reset decision.
- External packs can register in-process component factories through
  `ComponentSpec` (`providers` item `kind: component`, or
  `unigym.pack_api.register_component`).  Components declare a tick phase,
  signed priority, restricted `requires` dependencies and an optional
  `requires.unigym` range; run configs select registered names or a component
  profile.  External value writes are namespaced under
  `component/<name>/...`.  The runner keeps `backend.step`, reset decisions,
  canonical reset and close; close runs dependents before dependencies.  See
  `docs/contracts/external_components.md`.
- Observation types live in `unigym.observation`. `EnvView`/`EvalContext` (used
  by `condition`) and the standalone `EnvStepContext` remain the read-only
  evaluation boundary.
- The scene-artifact writer/digest surface and its `--no-artifacts` /
  `artifacts_dir` knobs were removed. N1 writes no `scene.json`,
  `resolution.json`, `payload_index.json`, `composed.xml` or `compile.json`
  artifacts.
- CI, `ci/compat.toml`, test selectors, marker tables and documentation now
  describe only the `d0`, `integration` and `mujoco` lanes.

### Removed API migration

| Removed / old | Replacement |
| --- | --- |
| `unigym.env` package, `NeutralEnv` | build a `Backend` plus components through `unigym.run._build`; `run.backend` (also `run.env`) exposes the backend |
| `EnvBackend` (`unigym.env.backends.base`) | `unigym.backend_contract.Backend` |
| `unigym.runner.sync.SyncRunner` | `unigym.runner.ComponentRunner` |
| `StepResult` (`obs`/`record`/`terminated`) | `ComponentStepResult(t, values, reset_env_ids, stopped)`; read `obs/*`, `action/*` and records from the value store |
| `unigym.sink`, `unigym.runner.sinks`, `Sink`, `CollectSink`, `FanOutSink`, `ResetAwareSink`, `StoppingSink`, `TerminalSink`, `SinkContext`, `SinkSpec`, `SinkConfig`, `SinkChain`, adapter `extra_sinks` | `CollectOutputComponent` / `FanOutOutputComponent` in `unigym.components.output`; output resources are build-owned and passed at construction |
| `sink:` / `sinks:` config keys, `Run(..., sink=...)`, `Run(..., sinks=...)` | deleted; core always builds the collect output component, and removed keys fail fast with `ConfigError` |
| `env.obs` registry / `step.obs` / `step.record` / `compute_obs(obs, env)` | `BackendObservationComponent` publishes `obs/<key>` and `runtime/record/<key>`; read them from the value store |
| `run.env.set_root_state` / `set_joint_state` / `settle` | `run.backend.write_root_state` / `write_articulation_joint_state` |
| `runner.sync_config` `sink:` grammar | `SyncConfig` keeps only output paths and `--replay*`; removed sink keys fail fast |
| `unigym.make`, `unigym.runner.gym`, `Run.gym()`, `SimulationBuilder` | removed; build a Gymnasium facade outside core on `Run`/`Backend`/`NamedAction` |
| `Run.select_runner`, `Run.external`, `Run.cfg` | `Run(..., runner="sync" \| "external")`, `run.runner`, `run.spec.cfg` |

Breaking: config blueprint vocabulary is unified as `XxxConfig`.

- Declaration blueprints are renamed to `XxxConfig`; the runtime product keeps
  its bare name. No compatibility aliases are provided.
- Resolved results lose the `Plan` vocabulary: `ControlSet` and
  `ScenePresetResolution`.
- `SyncOutputSpec` is folded into `SyncConfig` output fields (`out_dir`,
  `output_root`).
- The daemon request DTO `core.run_ops.RunSpec` becomes `RunStartConfig`, so
  the `RunSpec` name no longer collides with the run blueprint.

Migration:

| Old | New |
|---|---|
| `unigym.run.spec.RunSpec` | `unigym.run.spec.RunConfig` |
| `core.run_ops.RunSpec` | `core.run_ops.RunStartConfig` |
| `ArticulationSpec` / `JointSpec` | `ArticulationConfig` / `JointConfig` |
| `ProviderParamSpec` | `ProviderParamConfig` |
| `OrderedActionSpec` | `OrderedActionConfig` |
| `AssetPlan` / `SpawnSpec` | `AssetResolver` / `SpawnCommand` |
| `ResolvedControlPlan` / `ScenePlan` | `ControlSet` / `ScenePresetResolution` |
| `SyncOutputSpec` | `SyncConfig` output fields |

Breaking: the runner kind is required at `Run` construction.

- `Run(cfg, runner="sync" | "external", ...)`,
  `Run.from_config(path, runner=...)`, `Run.minimal(..., runner=...)` and
  `load(path, runner=...)` require the kind. There is no default and no
  dynamic selection: the kind freezes into `RunConfig.runner_kind` and
  `build_live` constructs exactly that runner.
- Removed `Run.select_runner`, `Run.external` and `_runner_kind` switching.
  `run.runner` is a property returning the active runner object.
- `runner="external"` builds the backend plus one standalone `ExternalRunner`
  only: no writer, logger, collect output dir, value-store output or bridge
  stack. Configuring those output faces or the removed `sink:`/`sinks:` keys
  with `external` fails fast with a teaching `ConfigError`.
- `Run.step(actions=None, command=None)` requires `actions` for external runs
  and forwards `command`; sync runs reject `command`. `Run.steps` stays
  sync-only.

Breaking: `ExternalRunner` is now a standalone backend driver.

- `ExternalRunner(backend, components, *, action_fn=None)` no longer subclasses
  the sync runner. It owns only the tick clock and the borrowed backend: no
  adapter, sampler, termination, writer, logger or values stack.
- It never auto-resets and never evaluates termination; the caller owns the
  command, termination decisions and output.
- `tick(None)` raises a teaching error; `run(stop_when=...)` requires both an
  `action_fn` and an explicit `stop_when`.

Breaking: state writes are backend-owned.

- Removed `Run.set_root_state`, `Run.set_joint_state` and `Run.settle`. Build
  the run and call `run.backend.write_root_state` /
  `run.backend.write_articulation_joint_state`.
- The write verbs are declared on `Backend`; their capability is served by the
  backend implementation.

Breaking: `Run.cfg` is removed.

- The normalized effective config is owned by the frozen spec: read
  `run.spec.cfg`. There is no alias or deprecation window.
- Programmatic authoring and the spec freeze live in `unigym.run._spec`
  (`assembly.py`, `inputs.py`) with shared config helpers in
  `unigym.run._config`; `run.api` keeps only the public factories and the live
  session. The private build package's `build_live` / `build_run` exports are
  lazy (PEP 562), so importing `unigym.run.api` does not import a composition
  engine.

Breaking: the Gymnasium runners and `unigym.make` are removed from core.

- Removed `unigym.runner.gym` (`GymEnvRunner`, `GymVectorRunner` and the
  `GymRunner` alias), `Run.gym()`, and `unigym.make`. `unigym.runner` owns
  exactly two kinds, `sync` and `external`; `make_runner` no longer takes an
  `instance` or gym-only `reward_fn`/`max_steps` options.
- `unigym.make` no longer exists: `import unigym; unigym.make` raises
  `AttributeError`. The run constructors accept only `runner="sync"` or
  `runner="external"`; the removed gym kinds are rejected by that required
  kind.
- Migration: build a Gymnasium facade outside core (for example in the external
  `unigym-rl` package) on top of the public `Run`/`Backend`/`NamedAction`
  contracts. Core no longer imports or exposes Gymnasium vocabulary at the
  runner boundary.

Breaking: the N1 neutral surface keeps only the MuJoCo backend path.

- The internal `unigym.backends.mujoco_next` package was promoted to
  `unigym.backends.mujoco`; its tests were renamed accordingly.
- Camera, contact-group, prop, director, model-IR, query, native handle,
  watchers, daemon, trace and simulation-facade runtime surfaces were removed
  from the neutral path. Removed CLI commands fail fast with a teaching error
  instead of importing a deleted module.
- Unsupported neutral features fail before engine construction; there is no
  compatibility shim and no silent fallback.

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
  name): there is no wildcard/pattern grammar, no event history and no
  notification.  A callback must not mutate the store; a re-entrant publish or
  clear from a callback is a contract error.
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
  `"values"` provider with the schema-2 `{schema, values, writers}` payload;
  the old flat signal-style payload is rejected.
- `bundle["step"]` carries the pre-`on_step` `EnvStepContext` value snapshot and
  `bundle["final_step"]` the post-`on_step` snapshot on due ticks; both are
  `None` at `on_step_end`.
- Explicitly selected observations are published under `obs/<key>` through the
  store; cameras and depth are never published.
- Replaced `docs/contracts/signal_bus_contract.md` with
  `docs/contracts/value_store_contract.md` and updated the runner, command
  sampler, evaluation, watchers and pack API contracts.
