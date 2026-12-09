# Runner contract (episode facts)

## Runner kind is required at Run construction

`Run(cfg, runner="sync" | "external")`, `Run.from_config(path, runner=...)` and
`load(path, runner=...)` require the kind; there is no default and no dynamic
selection.  The kind freezes into `RunConfig.runner_kind` and `build_live`
constructs exactly that runner.  `run.runner` is a property returning the
active runner object, not a selector method.

- `sync` owns the collect output stack: the sink chain, `ShardWriter`,
  `DataCollectLogger`, `ValueStore` and bridge wiring are allocated at build
  time.
- `external` owns no output.  It constructs one standalone `ExternalRunner`
  over the neutral backend and a reset/action/observation component stack:
  no sink, writer, logger, collect output dir or bridge stack.  The caller
  owns commands, termination, reset and output.
  Configuring `sink:`/`sinks:` or bridge wiring (`--serve-state-dir`,
  `--run-log`, `--pause`) with `runner="external"` fails fast with a teaching
  `ConfigError` instead of silently half-building.
- `Run.step(actions=None, command=None)`: for `external`, `actions` is
  required and `command` is published through the action owner's override
  hook; no auto reset or termination evaluation happens.  For `sync`,
  `command` is rejected and `actions=None` uses the adapter clock.
  `Run.steps` is sync-only.

## Runner surface ownership

`ComponentRunner` is control flow plus the resources it executes with; it does not
own a run-config blob, output-path copies or duplicates of env facts.

- The env owns the world facts `num_envs`, `controls` and `action_groups`.
  The runner reads them from the env when it needs them and never caches a
  second copy; there is no dynamic `getattr` fallback for them.
- Adapter policy metadata is runner-owned.  The build computes
  `adapter_groups` and the selected `adapter_joint_targets` partition and passes
  them to `ComponentRunner`; `env.adapter_groups` / `env.adapter_joint_targets` do
  not exist on a built run.
- `Run` owns the immutable `RunIdentity`.  The build computes it once and
  passes the same object explicitly to `ComponentRunner` and to every
  `SinkContext`; `run.env` never carries a `run_identity` attribute.  The
  bundle's `run_identity` and a custom sink's `ctx.run_identity` are that
  object.
- Output resources stay separate fields: `writer` is the NPZ dataset writer.
  There is no `SyncOutput` aggregate; the sink finalizes the writer.
- `stop_when` stays the assembled runner control-flow field.  Sink predicates
  combine at build, the bridge predicate is added by the wiring, and the runner
  polls the resulting callable.
- `total_steps` is a scalar constructor input.  The runner accepts no `cfg` or
  `out_dir`; the `Run` build owns that path.

The semi-public `ComponentRunner` constructor changed accordingly.  It is an
internal construction surface: callers should use `ComponentRunner.from_build` or
`Run`, not the constructor directly.

The `ComponentRunner` callback stream is the single source of episode facts.  The
`bundle` handed to sinks carries:

```text
t             policy tick counter
record        per-env backend record (canonical keys + contact facts)
terminated    (N,) bool, live term-group mask (never sink terminals)
alive         (N,) bool, not terminated and finite policy observation
term_metrics  per-group/total termination firing fractions
reset_state   {env_id: reset validity/reason state}
              (the due ids are ComponentStepResult.reset_env_ids, not a bundle key)
terminations  {env_id: EpisodeTermination}   # term group
              plus the sink drain merged on this tick (see below)
step_index    (N,) int64 episode-local tick per env; each env advances once per
              policy tick and a reset env returns to 0 (frame 0 is tick 1)
time_s        (N,) float32 episode-local time (step_index * policy_dt), or None
              when no policy period is known
run_identity  the Run-owned RunIdentity (every run)
reset_facts   {env_id: {reset_index, reset_sample, reset_valid, reset_reason}}
              present on on_episode_end for the ending episode
episode_results {env_id: (EpisodeResultView, ...)}
              present on on_episode_end when a sink published results for the
              episode; per-env, declaration order, read-only
view          the tick's one read-only boundary EnvView; valid at on_step /
              on_episode_end, None at on_step_end
step          EnvStepContext for this tick: the borrowed view plus the
              pre-on_step value snapshot; valid at on_step / on_episode_end,
              None at on_step_end
final_step    EnvStepContext for a due episode-end tick: same view plus the
              post-on_step value snapshot (sink publications included); built
              only on a due tick, None at on_step_end
```

Core composes no built-in scoring sink, so a run carries no
`episode_results` unless a custom sink writes them; a sink terminal request
ends envs but is not an `EpisodeResultView` (see
`command_sampler_contract.md`).

The bundle carries no live env.  Internal runtime hooks that need the engine
receive it at construction: `Bridge`/`MetricsWriter` receive the step-clock
capability at construction.
Termination and a sink receive the read-only `unigym.evaluation` context; a
sink reads `bundle["view"]` rather than walking a live backend.  The built-in `CollectSink` keeps no live env: it is
constructed with a read-only build-time facts snapshot.

## Boundary view lifetime

Each tick builds exactly one vector-scoped `unigym.evaluation.EnvView` from the
post-step record and observation snapshot, before the termination check.  The
runner owns that view and uses it for both termination and the sink callbacks:

- `bundle["view"]` is the same object at `on_step` and `on_episode_end`, and
  both callbacks may read it;
- `bundle["view"] is None` at `on_step_end`: the runner closes the view before
  the reset chain starts and before `on_step_end` runs;
- `on_step_end` still carries the current pre-reset `bundle["record"]` and
  `bundle["obs"]` facts; only the view is invalidated;
- a sink must not close the view or retain it past its callback.

The runner closes the view on every path: normal tick, termination-check
exception, sink exception, `on_episode_end` exception, reset-mask exception and
reset-chain failure.  A termination-check exception closes the view and invokes
no sink callback.

## Step value contexts

Each tick builds an `unigym.evaluation.EnvStepContext` (`bundle["step"]`) from
the runner-owned boundary view and an immutable `StepValues` snapshot of the
run's `ValueStore` taken **before** `sink.on_step`.  On a due episode-end tick,
after `on_step` returns (and after any sink publications) and before
`on_episode_end`, the runner builds a second context as `bundle["final_step"]`
with a fresh post-`on_step` snapshot.  The timing is fixed:

- `step.values` is the pre-`on_step` snapshot; sink publications during
  `on_step` are deliberately absent from it;
- `final_step.values` is the post-`on_step` snapshot and includes sink
  publications;
- `final_step` exists only on a due tick (`reset_env_ids` non-empty); a
  non-due tick has no `final_step` key;
- the runner closes the boundary view, then sets `bundle["view"]`,
  `bundle["step"]` and (when present) `bundle["final_step"]` to `None` before
  the reset chain and `on_step_end`.

## Sink protocol

The public contract is `unigym.sink.Sink`.  It is re-exported as `unigym.Sink`
and `unigym.runner.Sink`.  It has exactly four required callbacks, driven only
by `ComponentRunner`:

- `on_step(t, bundle)` — pre-reset data side.
- `on_episode_end(env_ids, bundle)` — episode-end data side, before the reset
  chain.
- `on_step_end(t, bundle)` — post-reset metrics side.
- `on_run_end() -> dict` — flush the run and return the sink summary.

A sink may additionally implement an optional capability protocol:

- `unigym.sink.StoppingSink` — `stop_when() -> bool` declares a sink-owned
  early stop decision.  `ComponentRunner.run` polls it at the top of every step;
  stopping the run remains the runner's job.
- `unigym.sink.TerminalSink` — `drain_terminations() -> Mapping[int,
  Termination]` declares one-shot per-env terminal facts.  A terminal sink is
  still a four-callback `Sink`; the drain is an optional capability, not a
  fifth required callback.  `Termination` is
  `unigym.core.episode_termination.Termination`.

These protocols describe optional capabilities only; publishing them adds no
new runner control flow.  `FanOutSink` composes sinks in construction order,
forwards every callback to each child and structurally satisfies `Sink`.  It
always exposes `drain_terminations` and merges the children that declare the
capability: a child that returns `None` or a non-mapping is a `TypeError`, and
the same env id returned by two children is a `ValueError` naming both
sources.  `on_run_end` keys summaries by sink class name; two children of the
same class collide and fail instead of silently overwriting.

After a successful `on_step`, the runner calls `drain_terminations()` exactly
once when the sink declares it.  The drain is a one-shot per-env episode-end
request; when `on_step` raises the runner never drains, never calls
`on_episode_end` and never resets.  The returned
`Mapping[int, Termination]` is validated before any runner state changes:

- keys are integer env ids in `[0, num_envs)`; `bool` keys are rejected;
- values are `unigym.core.episode_termination.Termination`, not an
  `EpisodeTermination` or a mapping;
- `source` is `TerminationSource.CUSTOM` and `code` starts with `custom.`;
- a missing `step_index` is stamped with the episode-local step (frame 0 is
  tick 1), never the global run tick; a provided value must equal it;
- a missing `time_s` is stamped with the tick's float32
  `episode_step * policy_dt` (the same value as `bundle["time_s"]`) when the
  period is known; a provided value must agree with that canonical value within
  float32 tolerance.

A malformed return (not a `Mapping`, a bad id, a non-`Termination`, a
non-custom source/code or a mismatched stamp) fails with a teaching error
before the bundle or due mask is mutated.

Lifecycle:

1. `on_step(t, bundle)` — pre-reset data side.  `bundle["step_index"]` and
   `bundle["time_s"]` are per-env EPISODE-LOCAL arrays: each env's own tick
   after this step (`1` on its first post-reset step), not the global run tick
   `t+1`.  They equal `t+1` only for an env that has never reset; with per-env
   resets, envs in one bundle can carry different episode-local ticks.
2. `drain_terminations()` — only after `on_step` returns.  The validated sink
   facts merge into `bundle["terminations"]` with
   `EpisodeTermination.from_terminations`, so core facts are preserved and the
   core outcome precedence still chooses the primary.  The sink env ids union
   into the due mask before reset-policy evaluation.  When `auto_reset` is
   false and the drain is non-empty, the tick raises a teaching `RuntimeError`
   before any due mutation: a sink terminal end requires the reset chain.
3. `on_episode_end(due, bundle)` — BEFORE `env.reset_envs`.  `due` is
   `unique(backend due ∪ sink terminal ids ∪ reset policy)`;
   `reset_facts` describe the episode's START (captured at its reset, tick 0);
   the termination facts are the final tick's.
4. `sampler.on_episode_end(due, bundle.get("episode_results") or {})` — AFTER
   the sinks (they publish the views) and BEFORE `sampler.reset`.  Runs even
   when `auto_reset` is false.
5. reset chain (`env.reset_envs` / `adapter.on_reset` / `sampler.reset`).
6. The runner captures the NEXT episode's pre-policy-step sample from
   `env.obs.snapshot()` and the backend's `ResetOutcome`.

`ComponentStepResult.reset_env_ids` is the final due set (backend due ∪ sink
terminals ∪ reset policy).  The result is values-centric: there is no
`terminated` field.  A legacy output component observes the term-group mask
through its internal bundle, but the public runner result exposes only `t`,
`values`, `reset_env_ids` and `stopped`.

## Custom sinks

A run declares one custom sink with the top-level config section:

```yaml
sink:
  factory: acme_pack.sinks:make_acme_sink
  options:
    target_episodes: 10
```

The factory is a `module:callable` string; the same key is reachable
programmatically through `Run(..., sink={...})` **as config data**, not as a
named `sink=` parameter.  The runner-owned parser
(`unigym.runner.sync_config.parse_sync_config`) validates it before env
construction, and the factory is called exactly once as
`factory(ctx: SinkContext) -> Sink`.  `SinkContext` is imported from
`unigym.runner.sinks` and carries construction
metadata: `spec`, `out_dir`, `num_envs`, `policy_dt`, `seed`, `action_groups`,
`run_identity`, `options` and the run's write-only `values` face.
`run_identity` is the same immutable object `Run.identity` returns; the build
passes it in instead of stamping the env.  It deliberately contains no live
env, writer, logger or bridge; a sink
receives runner-owned resources through the callback bundle, never at
construction.  `values` is a `unigym.values.ValuePublisher` (never the read
view); `None` means the build provided no publisher, so a sink that needs closed
loop must fail fast rather than fall back.  A factory result missing a required
callback or declaring a non-callable optional callback (`stop_when`,
`drain_terminations`) fails with a teaching `TypeError` before the run starts.

### Sink value publication and closed-loop latency

A custom sink stores `ctx.values` and publishes level values from `on_step`:

```python
def on_step(self, t: int, bundle) -> None:
    self.values.publish("acme/probe", value)  # (num_envs, ...) tensor or JSON
```

Transport rules are exactly `value_store_contract.md` (non-empty name, dense
tensor with leading dimension `num_envs` or JSON-safe tree, store device,
detached/deep-copied, first-writer-wins ownership).  Names are namespaced by the
producer; there is no registry and the last publish by the same owner wins.

The runner order is fixed and unchanged:

```text
env.step(t) -> sampler.update(t) -> sink.on_step(t)
```

Therefore the **polling path** has **two policy-tick latency**:

1. a sink publishes in `on_step(t)`, after that tick's physics and observation
   snapshot;
2. the `CommandSampler.update` for tick `t+1` is the next read, because it runs
   after `env.step(t+1)`;
3. the command returned by `update(t+1)` is written to `obs.command` at `t+1`
   and is first used by `env.step(t+2)`.

This is the existing sampler placement, not a sink-seam bug.  Deterministic
direct-read tests must assert this two-tick latency, not an aspirational
one-tick loop.

The **subscription path** is separate and adds no runner phase.  A sampler that
subscribed to the concrete `ValueStore` at `bind_values` may mutate its live
command buffer in place from the callback fired by a publish in `on_step(t)`;
the runner already holds that tensor as tick `t`'s command, so `env.step(t+1)`
acts on the new value: one policy-tick latency from publication to action.
This depends on the alias: the callback must update the same buffer the runner
holds (the tensor `update(t)` returned, normally `self.cmd`), and `update` must
return that owned buffer.  Reassigning a new tensor in the callback, or
returning a detached copy from `update`, does not propagate to the runner; the
change then waits for the next `update` return (the polling path).

Sink selection is explicit and mode-free:

- an explicit `sinks:` list is the ordered composition: each entry is the
  built-in `kind: collect` sink or a custom `factory:` sink (the same key is
  reachable programmatically through `Run(..., sinks=[...])` as config data);
- an absent selection keeps the historical default: one built-in
  `CollectSink`;
- the one-custom-sink `sink:` shorthand selects that custom sink as the sole
  sink.

The declaration types (`SinkConfig`, `CollectSinkConfig`, `SinkContext`,
`SinkFactory`, `SinkDeclaration`) live in `unigym.runner.sinks`; the build
consumes them as `SyncConfig` and never stores them on `RunConfig`.

A custom sink therefore never silently gains or loses a `CollectSink`; declare
both entries in `sinks:` when both are wanted.  Adapter `extra_sinks` stay
prepended and the bridge tail remains appended.  `Bridge`, `MetricsWriter` and
adapter `extra_sinks` are internal privileged runtime hooks, not part of the
public Sink surface or custom-Sink examples.

The removed `mode:` and top-level `benchmark:` config keys fail with teaching
`ConfigError`s: there is no compatibility alias and no built-in
benchmark/evaluation sink is selected by core.  Core owns no episode clock:
`EnvStep.reset_env_ids` is a backend-owned due channel (empty when no backend
due exists), and a custom sink that needs a time or step budget ends episodes
through its terminal requests.

`CollectSink` is built from a read-only facts snapshot (the resolved control
rows plus `{articulation: facts}`) and stores no live env.  During `on_step` it
derives policy controls from `bundle["view"]` and caches the resolved rows and
body-control facts from the first view that carries controls.  `on_step_end`
uses those cached/build rows (the view is already `None`), and `on_run_end`
writes the cached/build `{articulation: facts}` summary.  Multiple body
controls of one articulation keep the historical last-write-wins row.  A
zero-tick run has no view, so it still writes the build-time summary.

`stop_when` is optional and read-only.  `FanOutSink.stop_when` ORs its
children.  `build_live` combines every selected sink's predicate (the
built-in `CollectSink` contributes none), so a selected custom sink owns the
early-stop decision.  The CLI passes `run.runner.stop_when` to `runner.run`; a
sink never stops a run itself.

Termination evaluation is a live post-step/pre-reset boundary:

```text
env.step -> observation snapshot -> one vector EnvView (runner-owned)
         -> TerminationGroup.check_detail(ctx) once
         -> terminated / alive / term_metrics / terminations
         -> sink.on_step (same view in bundle["view"])
         -> due / reset mask -> sink.on_episode_end (same view)
         -> view.close(); bundle["view"] = None
         -> reset chain -> sink.on_step_end (view is None)
```

The bundle carries no `term_state` entry: `terminations` and `term_metrics`
are derived from the same one detail pass, and that same boundary view is the
one the sink observes during `on_step`/`on_episode_end`.  Termination is
live-only and never reads the env-level joint-limit compatibility views; joint
limits are owned by `ArticulationRuntime.joint_pos_limits` in record/policy
joint order.

`build_live` creates the run's one `ValueStore` **before** `_build_sinks`
and before `_build_bridge_and_wiring`.  `_build_sinks` hands
`values.publisher("sink")` to `SinkContext.values`, and the built sync runner
owns the store as `run.runner.values`; `sampler.bind_values(values)` runs at
the live-instance construction seam, before the runner exists.  `ComponentRunner` never binds, and a `Run` constructs
exactly one runner kind, so nothing can rebind the store later.  A custom sink
must not expose the store as a provider.  The
command-sampler lifecycle is documented in `command_sampler_contract.md`; the
transport is documented in `value_store_contract.md`.

Core-neutral rule: the runner and core sinks never use Gymnasium
`terminated/truncated` vocabulary.  An upper task layer maps core outcomes
later.

## Component phase loop (default sync build)

`unigym.runner.ComponentRunner` is the phase-loop driver over the neutral
`unigym.backend_contract.Backend`.  A `runner="sync"` build composes the
neutral backend, the built-in action/observation components and one output
component; a `runner="external"` build composes the same backend with the
action, observation and reset components but no output stack.  `Run.env` and
`Run.backend` both expose that backend.  The legacy `EnvBackend`, `NeutralEnv`
and old `ComponentRunner` are deleted.

One policy tick is:

```text
value_store.begin_tick(t)
before_step components (descending priority, registration tie order)
[before_substep -> backend.step(1)] * decimation
due facts -> temporary runner reset policy
emit runtime/reset_due (event, due env ids)
after_step components (descending priority, registration tie order)
[auto reset: before_reset -> backend.on_reset -> on_reset -> clear]
value_store.end_tick()
```

The reset order is locked: the runner finalizes the due set, runs optional
`before_reset` state writers, calls the canonical `backend.on_reset`, runs the
components' `on_reset` hooks, then clears runner-owned per-episode values.  A
component that needs derived state after its own pre-reset writes calls
`backend.on_reset(ctx.env_ids)` itself.  The sync build's reset writer restores
the declared spawn and q0 through the backend, preserving the world_base-removed
N1 reset semantics.

Every hook receives one `RunnerContext` whose closed field set is `backend`,
`value_store`, `tick`, `env_ids`, `component_count` and an optional debug
`ComponentTrace`.  `before_step`/`after_step` see all env ids; `on_reset` sees
the normalized due ids; `on_close` sees all env ids.  Components publish
results through the value store; hooks return `None`.  The runner owns
`backend.step`, `backend.on_reset` and `backend.close`; no component may call
them.  `ComponentRunner.close` is idempotent and always attempts the backend
close after component close hooks.
