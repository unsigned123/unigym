# Evaluation context contract

Status: `unigym.evaluation` defines the read-only, boundary-scoped context that
live termination components and evaluation consumers use. Termination is
live-only: there
is no recorded/offline state path.

The context is a facade over the env `record` and observation faces at one
engine-thread boundary. It is not a new backend lifecycle, not an observation
channel and not a replay format.

## 1. Types

```text
EnvView                     read-only view of one live env boundary
EvalContext(env, t=None)    frozen, ephemeral context; no duplicated data fields
EvalViewError               base failure
EvalViewStaleError          access after close
EvalQueryUnavailableError   runtime query removed at this boundary
```

`EnvView` is a concrete owner class with private slots, not a bare protocol, so
the wrong shape cannot be substituted. It exposes `num_envs`, `env_id`,
`scope_size`, `device`, `has_query`, `query`, `record()`, `obs()`,
`articulation(name)`, `articulation_names`, `articulation_facts(name,
control=None)`, `joint_pos_limits(name)`, `controls`, `with_record(record)`,
`for_env(env_id)` and `close()`. It exposes no `env`, `native`, `step`, `reset`,
`forward`, write, scratch, mutable `ControlRuntime` / `ArticulationRuntime`
object or backend address/command/strategy field.

`EvalContext` carries only `env` and an optional `t`. The record, observation
snapshot and episode payload are reached through `ctx.env` and the existing
scoring argument; they are not duplicated on the context.

### 1.1 Step boundary context (`EnvStepContext`)

```text
EnvStepContext(view, values, t, step_index, time_s, cmd, reset_state)
```

`EnvStepContext` is core's read-only step boundary data object, not a second
`EvalContext`. It owns no events, terminals or pack vocabulary.

- `view` is the runner-owned `EnvView`, borrowed by the context. Constructing
  the context never closes it; its owner closes it after the callback.
- `values` is an immutable `unigym.values.StepValues` snapshot, never the live
  `ValueStore`. Retaining the context never aliases mutable store state, and
  every read returns an isolated copy.
- `step_index`, `time_s`, `cmd` and `reset_state` are validated per-env boundary
  facts; `reset_state` is a read-only JSON mapping.
- The old runner step bundle is gone.  Runtime components receive the closed
  `unigym.components.base.RunnerContext`; `EnvStepContext` remains a standalone
  evaluation boundary object for external evaluation consumers and is not
  carried by the component runner.  The built-in condition component builds its
  `EnvView` from the value store's `runtime/record/*` envelopes.
- The context publishes nothing: it has no value publisher and no recording
  value transport.

## 2. Lifetime

- The owner creates exactly one view/context per callback boundary and closes
  it in `finally` after the callback.
- `close()` is idempotent.
- `close()` never closes the environment.
- Every accessor after `close()` raises `EvalViewStaleError`. A callback that
  retains the context and reads it on a later episode fails instead of silently
  scoring the next state.
- Derived views (`with_record`, `for_env`) are children of the view they came
  from. A child's `close()` is independent and idempotent; closing the parent
  invalidates every descendant through the parent chain, and `_ensure_open`
  follows that chain. Closing a child never closes its parent.

## 3. Scope

- `env_id is None`: vector scope. `record()`/`obs()` return every env's rows.
- `env_id is int`: per-env scope. `record()`/`obs()` return only that env's
  rows with a leading axis of one; `scope_size == 1`.
- `articulation(name)` parses `articulation/<name>/<leaf>` from the scoped
  record and returns a read-only mapping. A missing articulation fails fast
  with the available names.
- `joint_pos_limits(name)` reads the articulation runtime fact
  (`ArticulationRuntime.joint_pos_limits`), scoped like `record()`. A declared
  articulation with no limits returns `None`; an undeclared articulation fails
  fast. Limits are `(lower, upper)`, each `(scope_size, len(joint_names))`, in
  the record/body-control policy joint order: the same order as the live
  `articulation/<name>/joint_pos` leaf. This is not asset `joint_names` order
  when a body control reorders the joints.

### 3.1 Control and articulation facts

`EnvView` accepts runtime control rows at construction and projects them to
frozen `ResolvedControl` values.

- `controls: Mapping[ControlKey, ResolvedControl]` is a read-only mapping keyed
  by `(articulation, control name)`. Every constructor mapping key must equal
  `(control.articulation, control.name)`; a mismatch fails with
  `EvalViewError`. Only neutral plan fields (`name`, `articulation`, `adapter`,
  `joint_set`, `source`, `joint_names`, `drive`, `target`, `q0`, `role`) are
  exposed; mutable runtime controls and their backend addresses, command and
  strategy are never exposed.
- `articulation_names` is the sorted tuple of declared articulation names.
- `articulation_facts(name, control=None)` returns the existing
  `runtime.controllers.articulation_facts` vocabulary (joint names, asset joint
  names, action group, base body, foot bodies, body sets, contacts) as a
  read-only top-level mapping. `control=None` requires exactly one body-role
  control for that articulation; zero or multiple raises `EvalViewError`. An
  explicit `control` name selects that `(articulation, control)` row and fails
  fast when it is undeclared.
- `joint_pos_limits(name)` remains the joint-limit authority and reads the
  private articulation runtime fact.

### 3.2 Derived views

- `with_record(record)` returns a child that preserves the parent's scope,
  observation snapshot and articulation/control facts and substitutes only the
  record. It is scope-preserving: a per-env parent yields a per-env child.
- `for_env(env_id)` returns a per-env child of a vector view. It raises
  `EvalViewError` on an already per-env view or an env id outside
  `[0, num_envs)`.
- Derived views share observation references and the underlying record values
  and the articulation/control facts; they copy no arrays and open no new data.
  `with_record` substitutes the record mapping itself.

## 4. No mutation

The user surface has no `step`, `reset`, state write, `forward`, scratch world,
native handle or raw backend object.

## 5. Query availability

The N1 neutral surface has no runtime query.

- `EnvView.has_query` is always `False`.
- `EnvView.query` always raises `EvalQueryUnavailableError` naming the backend
  and telling the caller to use `record()`/`obs()`.
- There is no silent record-only fallback and no contradictory capability flag.

## 6. Errors

- `EvalViewError`: invalid construction, out-of-scope request, unknown
  articulation.
- `EvalViewStaleError(EvalViewError)`: any access after close.
- `EvalQueryUnavailableError(EvalViewError, NotImplementedError)`: no runtime
  query at this boundary.

Errors identify the field/name and the expected/actual values. No error is
converted into an empty result or a default.

## 7. Borrowed values and copies

- `record()` values are borrowed from the boundary snapshot. They are valid
  only for the callback and must not be retained. Values with a leading axis
  equal to `num_envs` are sliced for a per-env view; other values (body-name
  tuples, bookkeeping) are returned unchanged. The mapping itself is
  read-only.
- `obs()` returns a same-schema `ObsSnapshot.select(env_ids)`. Values keep
  their per-env leading axis. The values are still borrowed.

## 8. Boundaries (consumer plan)

The termination boundary is:

- termination: vector view, after the runner's engine step and the observation
  snapshot, before reset; pre-reset state. `Termination.check(ctx)` returns a
  bool
  `(num_envs,)` mask on the context device; `TerminationGroup` evaluates each
  term once and validates every mask. The termination component closes its
  per-tick view at reset/close; no sink bundle is involved.
  `build_terminations` inspects each instantiated term and rejects any `check`
  that is not exactly `check(self, ctx)`, so a legacy `check(self, state)` term
  fails at build.

Evaluation order is contract for the consumers that adopt it, not a convention
to reorder for convenience.

## 9. Shared condition predicates

`unigym.conditions` is the canonical predicate layer for genuinely duplicated
state conditions:

```text
Condition.evaluate(ctx: EvalContext) -> (ctx.env.scope_size,) bool
```

- `unigym.conditions` (the package import) is torch-free: it exports only the
  structural `Condition` protocol and `ConditionError` from
  `unigym.conditions.base`. Concrete modules
  (`unigym.conditions.height`, `.tilt`, `.joint_limit`) may import torch.
- Domain packages (`unigym.terminations`) must import concrete conditions
  locally at use time, never at their package import time.
- A condition is live, read-only, effect-free and stateless. It accepts only an
  `EvalContext`; it never receives a raw env, backend handle or mutable state,
  and it never produces a termination fact or report field.
- `HeightCondition` reads an articulation `base_pos_w` leaf or an explicit
  record key.
- `TiltCondition` reads projected `gravity_b` or a quaternion (`base_quat_w`
  style) source; gravity thresholds are radians and quaternion thresholds are
  degrees.
- `JointLimitCondition` reads policy-order `joint_pos` plus the articulation's
  soft limits.

## 10. Non-goals

- No deterministic replay or offline re-scoring guarantee.
- No removal of step-boundary facts or recorded history.
- No writable/scratch/native evaluation surface.
- No cross-env read from a per-env view.
- No recorded/offline termination state or reconstruction from stored episode
  data.

## 11. Removed episode filters

The episode filter subsystem is removed in this release. There is no offline
filter chain, no generic recorded-termination filter and no compatibility shim;
a run config that declares an episode-filter section is rejected fail-fast at
spec construction with a migration hint.
