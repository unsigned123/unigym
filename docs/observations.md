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
  neutral MuJoCo path. A config that declares one fails fast at the run
  boundary; there is no silent drop and no runtime fallback.

The environment owns one typed registry (`env.obs`). Adapters read views:

```python
env.obs.robot("go2").joint_pos
env.obs.command.value
env.obs.prev_action.value
```

Each tick produces an immutable `ObsSnapshot` (`step.obs`) and a record mapping
(`step.record`). `ObsSnapshot.record()` emits the canonical artifact keys
(`articulation/...`); command/prev_action and bookkeeping never enter that
artifact record. `meta["observations"]` carries the schema snapshot.

There is no adapter request list, catalog, or raw cache: adapters implement
`compute_obs(obs: ObsSnapshot, env)` and read typed views directly.
