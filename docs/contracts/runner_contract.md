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
  required and is carried by the build-owned `CallerActionComponent`;
  `ExternalRunner.step` sets one caller tick, advances one component tick and
  clears it in a `finally`. No auto reset or termination evaluation happens.
  For `sync`, `command` and `actions` are both rejected: the sync runner lowers
  its adapter/sampler actions through `AdapterComponent`. `Run.steps` is
  sync-only.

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

- The backend owns `num_envs` and the articulation/prop descriptors. Controls
  and action groups are build-time runtime descriptors passed to components;
  the runner reads only backend `settings` for its env shape and never caches a
  second copy.
- `Run` owns the immutable `RunIdentity`.  The build computes it once and
  passes the same object explicitly to `ComponentRunner`; `run.env` never
  carries a `run_identity` attribute.
- Output resources stay build-owned and are passed to components at
  construction.  There is no `SyncOutput` aggregate and no sink chain.
- `stop_when` stays the assembled runner control-flow field.  The build wires
  the bridge shutdown predicate into it; the runner polls the resulting
  callable.  Component early stop is a typed `stop` control request, not a
  second predicate capability.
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
before_step components (dependency order, then priority/registration order)
[every before_substep component -> backend.step(1)] * decimation
drain control requests -> emit due facts
after_step components (dependency order, then priority/registration order)
  drain control requests after every component
freeze terminal/reset/stop selection
[auto reset: before_reset -> runner backend.on_reset -> after_reset -> clear]
value_store.end_tick()
```

Within a phase, a component's optional `requires` dependencies run before it,
regardless of priority; unrelated components keep the historical
`(-priority, registration_index)` order.  A `before_step` component may not
require an `after_step` component.  A missing dependency, duplicate, self edge
or cycle raises `ComponentDependencyError` at registry construction.
`ComponentRegistry.lifecycle()` is a stable total dependency order for reset;
`close_order()` closes dependents before dependencies and, with no dependency
edges, is exactly the historical close order.  External components use the same
ordering; they are built by `ComponentSpec` factories during `ASSEMBLE`.

The reset order is locked: the runner finalizes the due set, runs optional
`before_reset` state writers (`ResetComponent` writes the declared spawn/q0
baseline first), calls `backend.on_reset` exactly once, then runs every
component's `after_reset` hook and clears runner-owned per-episode values.  A
component never calls `backend.on_reset`; it reads derived state in
`after_reset`, which runs after the canonical reset.

Every hook receives one `RunnerContext` whose closed field set is `backend`,
`value_store`, `action_writer`, `control_requests`, `tick`, `env_ids`,
`component_count`, `output_dir`, `run_dir`, optional `debug_stamps` and optional
`action_trace`.  `before_step`/`after_step` see all env ids; reset hooks see the
normalized due ids; `on_close` sees all env ids.  Components publish results
through the value store; hooks return `None`.  The runner owns `backend.step`,
the reset/terminate decision, the sole `backend.on_reset` call and
`backend.close`.  `ComponentRunner.close` is idempotent, runs `on_close` in
`ComponentRegistry.close_order()` (dependents first) and always attempts the
backend close after component close hooks.

Effective action-target writes go through `ctx.action_writer`, not the raw
backend verbs.  The writer is bound to the current `before_step` `on_tick` or
`before_substep` hook, records an `ActionTrace` stamp, applies last-write-wins
by default and can enforce `strict_disjoint` cross-component target ownership.
Calling a backend target verb directly is a contract violation.

Authorized components request `terminal`, `reset` or `stop` through
`ctx.control_requests`.  Requests are tick-scoped reserved events under
`runtime/control/<kind>/<component>`; the runner drains them at the start of the
after-step phase and after every after-step component, merges them with base
due facts and emits `runtime/termination_due` / `runtime/reset_due`.  A
stop request completes the current tick (including its reset) and `run()`
breaks before the next tick.  Every after-step component that can request
`terminal`/`reset` must execute before the first output component
(`ComponentOrderError`).

For external components, the build is the authorization boundary: a callable
`before_substep` is legal only on a `before_step` component, a callable
`before_reset` is a state-only pre-reset writer, and a callable `on_terminate`
is a read-only explicit-terminate notification.  The removed `on_tick_override`,
`due_requests` and component-level `stop_when` hooks are rejected by name
before the runner starts.  Component early stop is a typed `stop` request;
caller stop stays on `ExternalRunner.run(stop_when=...)`.  See
`external_components.md` for the full hook matrix.

The explicit `ComponentRunner.terminate(env_ids, terminations, *, reset)`
boundary emits the due facts, finalizes every output `TerminateNotice`, then
notifies every registered external `TerminateObserver` with
`on_terminate(ctx, env_ids, reason)`, and only then resets the ids or marks
them closed.  The notification `reason` is a read-only mapping from each env id
to its `Termination`; the action writer and control-request channel are unbound,
so a notification cannot mutate control, request a reset/terminal/stop, reset
the backend or replace the output record.  Component terminal requests do not
call `on_terminate`; they finalize through the normal after-step output path.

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
| `condition` | `after_step` | 500 | live condition evaluation, condition events and runtime facts |
| `output:collect` | `after_step` | 0 | assemble and append the record, finalize due episodes |
| `output:bridge` | `after_step` | -1000 | drive the runtime bridge after collect |
| `reset` | `before_step` | very high | write the baseline spawn/q0 state first |

`unigym.components.output.CollectOutputComponent` is the only record writer.
It reads the named `obs/<key>` values, `action/*`, `runtime/obs_collect`,
`runtime/reset_state`, `runtime/alive`, `runtime/term_metrics` and the due
events, then appends one deterministic shard record and logs per-step metrics.
It finalizes an ending episode from `runtime/termination_due` (and any other
component due event published before it) in the same after-step tick, before
the runner resets the backend; the record-before-reset invariant therefore
holds.  The runner emits `runtime/reset_due` once the final selection is known
for post-tick consumers.  Its `after_reset` clears only the per-episode clock
after the backend reset.

`unigym.components.bridge.BridgeOutputComponent` drives the build-owned
`unigym.runtime.bridge.Bridge` from the collect component's just-appended
record plus the termination metrics.  The bridge owns its SHM resources and is
closed exactly once through `on_run_end`; it publishes no physics.

Adapter policy code and the build own `output:` construction resources
(writer, logger, recorder, language generator, bridge).  Per-tick data reaches
outputs only through the value store.

## Runtime facts and due events

The `condition` component is the live condition owner.  It:

- evaluates the configured `TerminationGroup` against the `runtime/record/*`
  envelopes published by the observation component once per tick;
- publishes `runtime/alive`, `runtime/term_metrics` and the default
  `runtime/reset_state` rows;
- emits one `condition/<name>` event per predicate that fired;
- requests `terminal` for the same ids through `ctx.control_requests` when
  `runner.reset_on_termination` is enabled.

The runner retains the reset decision and emits `runtime/termination_due` and
`runtime/reset_due` after draining requests at the documented safe points.  A
terminal request contributes terminal-only ids; a reset-only request contributes
reset ids; the final reset set is their union.  `runtime/termination_due` is a
one-tick event consumed by output components in the same tick; it is not a
second runner control flow.  `ResetComponent` writes the baseline state and the
runner owns the canonical backend reset; `runner.reset_mask_fn` was removed and
fails fast at config construction.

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
