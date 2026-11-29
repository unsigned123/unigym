# Changelog

## Unreleased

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
- Programmatic authoring and the spec freeze live in the private
  `unigym.run._build` package (`assembly.py`, `spec_inputs.py`); `run.api`
  keeps only the public factories and the live session.  The build package's
  `build_live` / `build_run` exports are lazy (PEP 562), so importing
  `unigym.run.api` does not import a composition engine.

Breaking: the runner kind is required at `Run` construction.

- `Run(cfg, runner="sync" | "external", ...)`,
  `Run.from_config(path, runner=...)`, `Run.minimal(..., runner=...)` and
  `load(path, runner=...)` require the kind.  There is no default and no
  dynamic selection: the kind freezes into `RunSpec.runner_kind` and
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
