# Documentation

N1 status: the supported runtime is the MuJoCo `Backend` component pipeline only.
The retired model-edit, runtime-query, native-handle, contact-manager and
watcher contracts were removed with their runtime surfaces; stale documents
for those features are deleted rather than kept as misleading history.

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
- [Evaluation context contract](contracts/evaluation_contract.md) - the
  read-only, boundary-scoped `EvalContext`/`EnvView` and the live termination
  boundaries; there is no runtime query.
- [Runner contract](contracts/runner_contract.md) - the component phase loop,
  runner kinds, built-in output components and removed sink surface.
- [External component contract](contracts/external_components.md) - pack
  `ComponentSpec` registration, dependency ordering, config selection and the
  namespaced component value scope.
- [Command sampler contract](contracts/command_sampler_contract.md) - sampler
  lifecycle hooks and custom factory authoring.
- [Value store contract](contracts/value_store_contract.md) - the run-scoped
  `ValueStore`, `ValueView`/`ValuePublisher`/`StepValues` boundary, tensor and
  JSON transport, writer ownership and observation publication.
- [Backend contract (v1)](contracts/backend_contract.md) - the neutral,
  engine-free `unigym.backend_contract` package: explicit typed read/write
  methods, capability bools, dtype/frame/order/stale/reset rules and the
  component runner and built-in components above it.
- [Report templates](templates/) - design brief, completion, review and blocked
  reports.

Usage documents:

- [Observations](observations.md) - the N1 config-declared observation sources
  (robot, selected values, command/prev_action), snapshots and artifact keys.
- [Actions](actions.md) - joint-addressed runtime values, authoring templates,
  per-joint routing/coverage and policy ownership rules.
- [World and `World.flat()`](world.md) - World/RunConfig ownership, the inline
  flat-ground declaration and the removed `world_base` surface.
- [State-write contract](state_write_contract.md) - world-frame, wxyz,
  name-addressed root/joint writes and lifecycle ordering on `Backend`.
