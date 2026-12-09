# Observations

The run config declares every observation source explicitly:

```yaml
observations:
  robot: [go2]
  values: [articulation/go2/joint_pos]
  command: true
  prev_action: true
```

Rules:

- `robot` is required and every name must be a declared articulation.
- `values` selects canonical, small state observation keys from the run's
  `ValueStore`. Camera, depth and contact/detail keys are not selectable.
- `command` / `prev_action` are run-global slots (default `false`).
- `contact`, `object`, `camera` and `site` sources are not served by the N1
  neutral MuJoCo path. A config that declares one fails fast when the
  observation component is built; there is no silent drop and no runtime
  fallback.

## Component ownership

`unigym.components.observation.BackendObservationComponent` (exported as
`ObservationComponent`) is the runtime observation owner. It runs in the
`after_step` phase with `priority = 1000`, so observations are published before
the condition and output components read them, and it reads only through
`unigym.backend_contract.Backend`.

The component refreshes one typed `ObservationRegistry` from the backend each
tick and publishes it to the value store:

- selected `observations.values` keys under `obs/<key>` with owner
  `"observation"`; a selected key with no current value is cleared;
- the canonical record columns under `runtime/record/<key>`, which the
  condition component evaluates against `runtime/record/*`.

`command` reads `action/command` and `prev_action` reads `action/raw`, both
owned by the action components. A missing value means this tick has no
command/action slot, not a stale one. Command and prev-action slots are not
written into the artifact record.

`unigym.observation` owns the public types (`ObservationConfig`,
`ObservationSchema`, `ObservationRegistry`, `ObsSnapshot`). There is no
`env.obs` registry, no `step.obs`/`step.record` adapter object and no
`compute_obs(obs, env)` adapter contract.

## Record and evaluation consumers

The collect output component reads the selected `obs/<key>` values when it
appends a record. The condition component builds its read-only
`EnvView`/`EvalContext` from the `runtime/record/*` envelopes, so termination
evaluation has no direct reference to the observation component.
`meta["observations"]` carries the schema snapshot.

`ObsSnapshot` remains the immutable per-tick view used by the evaluation
registry; it is not a public runner result. `ComponentStepResult.values` is the
tick's `ValueStore` envelope snapshot.
