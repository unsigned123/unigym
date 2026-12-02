# Documentation

N1 status: the supported runtime is the MuJoCo `NeutralEnv` path only.
Documents that describe MuJoCo Warp, Isaac Lab, cameras, contact groups,
props, director, rewind, model IR, query or native handles are historical and
do not describe the current runtime.

The full documentation is being rewritten.
English and Chinese versions will live under `docs/en/` and `docs/zh/`.
See the root README for install and usage.

Process documents:

- [Engineering workflow](development.md) - workflow gates, roles, review and
  reporting.
- [Testing policy](testing.md) - test layers, markers, operations and red-test
  protocol.
- [Scene asset contract](contracts/scene_asset_contract.md) - file-backed
  `AssetInstance` fields, backend matrix, resolution, digest and refusals.
- [Model-edit contract](contracts/model_edit_contract.md) - global
  `env.model_edit()` body/geom transaction, field matrix and backend limits.
- [Evaluation context contract](contracts/evaluation_contract.md) - the
  read-only, boundary-scoped `EvalContext`/`EnvView`, scoped `EvalQuery`, and
  the live termination/watcher boundaries.
- [Runner contract](contracts/runner_contract.md) - the sink callback bundle
  (timeline/reset/termination facts), sink selection, custom sinks and rewind
  participation.
- [Command sampler contract](contracts/command_sampler_contract.md) - sampler
  lifecycle hooks, custom factory authoring and rewind participation.
- [Value store contract](contracts/value_store_contract.md) - the run-scoped
  `ValueStore`, `ValueView`/`ValuePublisher`/`StepValues` boundary, tensor and
  JSON transport, writer ownership, checkpoint payload and observation
  publication.
- [Backend contract (v1)](contracts/backend_contract.md) - the neutral,
  engine-free `unigym.backend_contract` package: explicit typed read/write
  methods, capability bools, dtype/frame/order/stale/reset rules and the
  old-`EnvBackend` compatibility note.
- [Report templates](templates/) - design brief, completion, review and blocked
  reports.

Usage documents:

- [Observations](observations.md) - config-declared typed observation registry,
  snapshots, records and artifact keys.
- [Actions](actions.md) - joint-addressed runtime values, authoring templates,
  per-joint routing/coverage and policy ownership rules.
- [World and `World.flat()`](world.md) - World/EnvSpec ownership, flat-ground
  resolution per backend, `<option>` inheritance and residual limits.
- [State-write contract](state_write_contract.md) - optional world-frame,
  wxyz, name-addressed root/joint writes and settle ordering.
- [NativeHandle escape hatch](native_handle.md) - external-pack-only,
  unstable `env.native` identity handles; core must not use it.
- [Simulation facade](sim_facade.md) - experimental `unigym.sim` usage, scope,
  error taxonomy and residual limits.
