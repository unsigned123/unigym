# Command sampler contract

- Status: active
- Owner module: `unigym/commands/`

A `CommandSampler` owns the per-env command vector published as
`action/command`; the observation component surfaces it to the adapter as its
`command` slot, which is the only control channel visible to the adapter.  The
sampler may also own higher-level lifecycle state (multi-stage commands,
episode-to-episode feedback) itself.  Core does not define a `phase`,
`TaskSignal` or task-event concept.

## Surface

```python
class CommandSampler(ABC):
    def reset(self, env_ids=None) -> torch.Tensor: ...
    def update(self, step_dt: float, cmd: torch.Tensor) -> torch.Tensor: ...
    def bind_values(self, values: ValueView) -> None: ...
    def on_episode_end(self, env_ids, results) -> None: ...
```

`self.cmd` is part of the sampler state.

## Lifecycle

- `bind_values(values)` is called exactly once at the live-instance build
  seam, before any runner exists.  The argument is the run's
  live read-only `ValueView` (`docs/contracts/value_store_contract.md`).  The
  default is a no-op; a sampler that consumes values stores the view and
  interprets names and dtypes itself.  Core never maps a value to a command.
  It is never serialized or replayed on restore.
- `on_episode_end(env_ids, results)` is called at every due episode boundary,
  after the output components finalize the ending episode and before
  `sampler.reset`, so prior-episode results can choose the next episode's
  command.  It also runs when `auto_reset` is false; only the reset chain is
  skipped.
- `results` is a read-only `Mapping[int, tuple[EpisodeResultView, ...]]`: one
  tuple per due env in declaration order.  Core's built-in collect component
  publishes no episode results, so the core build passes `{}`.
- Both hooks default to no-ops; built-in samplers keep their behavior.
- A raising `on_episode_end` is run-critical and propagates.

## Episode results

Core itself publishes no episode results: the built-in collect output does not
score an episode, so the runner-provided mapping is `{}`.  Episode endings are
due facts, not `EpisodeResultView` values.  A pack that needs pre-reset feedback
must carry it in its own state; core adds no scoring sink or episode-result
channel.

## Authoring

```yaml
command:
  name: fixed          # built-in registry
  dim: 4
  values: [0, 0, 0, 0]
```

```yaml
command:
  module: "my_pkg.commands:make_sampler"   # external factory
  dim: 4
  params:
    seats: 6
```

- exactly one of `name` or `module` is required;
- a `module` section accepts only `module` / `dim` / optional `params`, with
  `dim` a positive int and `params` a mapping;
- the reference is `pkg.mod:factory` and resolves in the run process;
- the factory signature is
  `make_sampler(*, dim, device, num_envs, **params) -> CommandSampler`;
- a target that is not callable, or a return value that is not a
  `CommandSampler`, fails at build with a teaching error.

## Values

A sampler may read the run's managed values through the bound live `ValueView`
(`values.get(name)` / `values.snapshot()`).  Core owns transport only: names,
dtypes, shapes and meaning belong to the user.  There is no automatic
value-to-command mapping.

Selected observation values are ordinary managed values published by the build
under `obs/<key>` (owner `"observation"`); a sampler reads them through the same
view.  The selected keys come from `observations.values`; cameras and depth are
never published.

## Value timing

Per tick the component order is: `before_step` action (writes control targets)
-> engine substeps -> `after_step` `action:command` (runs `sampler.update`)
-> `action:observation`/`observation` -> `condition` -> output components.

A producer that publishes after tick `t`'s physics and observation snapshot is
first seen by the sampler's polling read in `update(t+1)`.  The command returned
by that update is published as `action/command` for tick `t+1` and is first
written to the backend by the `before_step` action of `t+2`: the polling
in-episode closed loop has two policy-tick latency from the observed view to
the acting command.  This is the fixed sampler placement; a publisher cannot
shorten the polling path from its callback.

A sampler may instead subscribe through the concrete `ValueStore` at
`bind_values` (the `ValueView` parameter does not expose `subscribe`).  A
callback runs synchronously inside the publisher's hook and may mutate the
sampler's live command buffer **in place**.  `action/command` publishes an
isolated copy when it runs, so a mutation made after that publish is first
carried by the next tick's `update`; a mutation from a publisher ordered before
`action:command` in the same tick is carried by the current tick's publish.
This works only when the callback updates the same buffer the runner currently
holds — the tensor returned by the current tick's `update` (normally
`self.cmd`).  Reassigning a fresh tensor in the callback does not propagate to
the runner, and neither does an `update` that returns a detached copy instead of
the owned buffer.  Pin that alias in tests.

Episode feedback the sampler relies on must be folded into its own state in
`on_episode_end`; core does not publish a separate episode-result channel.
