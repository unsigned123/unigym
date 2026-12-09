# Runner contract (component phase loop)

## Runner kind is required at Run construction

`Run(cfg, runner="sync" | "external")`, `Run.from_config(path, runner=...)` and
`load(path, runner=...)` require the kind; there is no default and no dynamic
selection.  The kind freezes into `RunConfig.runner_kind` and `build_live`
constructs exactly that runner.  `run.runner` is a property returning the
active runner object, not a selector method.

- `sync` owns the collect output stack: the built-in
  `unigym.components.output.CollectOutputComponent`, the runtime bridge output
  component, `ShardWriter`, `DataCollectLogger`, `ValueStore` and bridge
  wiring are allocated at build time.
- `external` owns no output.  It constructs one standalone `ExternalRunner`
  over the neutral backend and a reset/action/observation component stack: no
  writer, logger, collect output dir or bridge stack.  The caller owns
  commands, termination, reset and output.
  Configuring bridge wiring (`--serve-state-dir`, `--run-log`, `--pause`) or
  replay with `runner="external"` fails fast with a teaching `ConfigError`
  instead of silently half-building.
- `Run.step(actions=None, command=None)`: for `external`, `actions` is
  required and `command` is published through the action owner's override
  hook; no auto reset or termination evaluation happens.  For `sync`,
  `command` is rejected and `actions=None` uses the adapter clock.
  `Run.steps` is sync-only.

## Removed sink surface

The legacy `unigym.sink` module, `unigym.runner.sinks` package, `Sink`,
`SinkContext`, `SinkSpec`, `SinkConfig`, `SinkChain`, `CollectSink`,
`FanOutSink`, adapter `extra_sinks` and every `sink:` / `sinks:` config
declaration are deleted.  There is no alias, shim or compatibility window.

A config that still declares `sink:` or `sinks:` fails at the construction
boundary with a `ConfigError` that names the removed key and states that core
always builds the built-in collect output component.  The same error fires for
programmatic `Run(..., sink=...)` / `Run(..., sinks=...)` overrides because
they enter as config data.

Core config selects no custom output implementation in this release.  The only
built-in outputs are the collect component and the bridge output component;
packs must not import the removed sink surface.

## Runner surface ownership

`ComponentRunner` is control flow plus the resources it executes with; it does
not own a run-config blob, output-path copies or duplicates of env facts.

- The backend owns the world facts `num_envs`, controls and action groups.
  The runner reads them from the backend when it needs them and never caches a
  second copy.
- `Run` owns the immutable `RunIdentity`.  The build computes it once and
  passes the same object explicitly to `ComponentRunner`; `run.env` never
  carries a `run_identity` attribute.
- Output resources stay build-owned and are passed to components at
  construction.  There is no `SyncOutput` aggregate and no sink chain.
- `stop_when` stays the assembled runner control-flow field.  The build wires
  the bridge shutdown predicate into it; the runner polls the resulting
  callable.  A component may additionally implement the `StopRequest`
  capability.
- `total_steps` is a scalar constructor input.  The runner accepts no `cfg` or
  `out_dir`; the `Run` build owns that path.
- `ComponentRunner.sink` does not exist.

The `ComponentRunner` constructor is an internal construction surface: callers
should use `Run` or the build entry points, not the constructor directly.

## One policy tick

`unigym.runner.ComponentRunner` is the phase-loop driver over the neutral
`unigym.backend_contract.Backend`.

```text
value_store.begin_tick(t)
before_step components (descending priority, registration tie order)
[before_substep -> backend.step(1)] * decimation
due facts -> temporary runner reset policy
emit runtime/reset_due (event, due env ids)
after_step components (descending priority, registration tie order)
merge component due requests -> re-emit runtime/reset_due when changed
[auto reset: before_reset -> backend.on_reset -> on_reset -> clear]
value_store.end_tick()
```

The reset order is locked: the runner finalizes the due set, runs optional
`before_reset` state writers, calls the canonical `backend.on_reset`, runs the
components' `on_reset` hooks, then clears runner-owned per-episode values.  A
component that needs derived state after its own pre-reset writes calls
`backend.on_reset(ctx.env_ids)` itself.  The sync build's reset writer restores
the declared spawn and q0 through the backend.

Every hook receives one `RunnerContext` whose closed field set is `backend`,
`value_store`, `tick`, `env_ids`, `component_count` and an optional debug
`ComponentTrace`.  `before_step`/`after_step` see all env ids; `on_reset` sees
the normalized due ids; `on_close` sees all env ids.  Components publish
results through the value store; hooks return `None`.  The runner owns
`backend.step`, `backend.on_reset` and `backend.close`; no component may call
them.  `ComponentRunner.close` is idempotent and always attempts the backend
close after component close hooks.

`ComponentStepResult` is values-centric: `t`, `values` (the tick's envelope
snapshot), `reset_env_ids` and `stopped`.  Observations, actions and records
are read from the value store.  There is no `obs`, `record` or `terminated`
field.

## Sync output components

The sync build mounts these components in descending priority order:

| Component | Phase | Priority | Responsibility |
| --- | --- | --- | --- |
| `action` | `before_step` | 0 | lower the policy/replay/override actions and publish `action/*` |
| `observation` | `after_step` | 1000 | read the backend and publish selected `obs/<key>` values |
| `action:command` | `after_step` | 1100 | publish the sampler/adapter command |
| `action:observation` | `after_step` | 900 | recompute adapter frames and publish `runtime/obs_collect` |
| `termination` | `after_step` | 500 | live termination evaluation and runtime facts |
| `output:collect` | `after_step` | 0 | assemble and append the record, finalize due episodes |
| `output:bridge` | `after_step` | -1000 | drive the runtime bridge after collect |

`unigym.components.output.CollectOutputComponent` is the only record writer.
It reads the named `obs/<key>` values, `action/*`, `runtime/obs_collect`,
`runtime/reset_state`, `runtime/alive`, `runtime/term_metrics` and the due
events, then appends one deterministic shard record and logs per-step metrics.
It finalizes an ending episode from `runtime/reset_due` and
`runtime/termination_due` before the runner resets the backend; the
record-before-reset invariant therefore holds.  Its `on_reset` clears only the
per-episode clock after the backend reset.

`unigym.components.bridge.BridgeOutputComponent` drives the build-owned
`unigym.runtime.bridge.Bridge` from the collect component's just-appended
record plus the termination metrics.  The bridge owns its SHM resources and is
closed exactly once through `on_run_end`; it publishes no physics.

Adapter policy code and the build own `output:` construction resources
(writer, logger, recorder, language generator, bridge).  Per-tick data reaches
outputs only through the value store.

## Runtime facts and due events

The transitional `termination` component is the temporary live-termination
owner until the Condition/Reset slice.  It:

- evaluates the configured `TerminationGroup` against the fresh observation
  registry once per tick;
- publishes `runtime/alive`, `runtime/term_metrics` and the default
  `runtime/reset_state` rows;
- publishes `runtime/termination_due` and returns the same ids through the
  `DueRequest` capability when `runner.reset_on_termination` is enabled.

The runner owns the backend due policy (`runner.reset_mask_fn`) and emits
`runtime/reset_due`.  The final reset set is the union of backend due, the
reset policy and component due requests.  `runtime/termination_due` is a
one-tick event consumed by output components in the same tick; it is not a
second runner control flow.

Episode-local bookkeeping is owned by the collect component:
`step_index`/`time_s`/`time_in_episode` advance once per policy tick and reset
to zero for reset envs (frame 0 is tick 1).  The global run tick is never used
as an episode-local timestamp.

## Value transport

`build_live` creates the run's one `ValueStore` before the components and
before the bridge wiring.  The built sync runner owns the store as
`run.runner.values`; `sampler.bind_values(values)` runs at the live-instance
construction seam, before the runner exists.  A `Run` constructs exactly one
runner kind, so nothing can rebind the store later.

Values are `(num_envs, ...)` tensors or JSON-safe trees, detached/deep-copied,
with first-writer-wins ownership.  The transport contract is
`value_store_contract.md`; the command-sampler lifecycle is documented in
`command_sampler_contract.md`.

Core-neutral rule: the runner and components never use Gymnasium
`terminated/truncated` vocabulary.  An upper task layer maps core outcomes
later.
