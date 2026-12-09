# Registration phases and the actuator law/implementation split

## Why phases

Pack registration used to be a set of independent process-global registries
with only local duplicate checks.  Nothing prevented a pack from mutating an
adapter, robot or actuator table after a run had already been built, which
made provenance, rollback and reproducibility dependent on call order.

The registration phase contract makes the lifecycle explicit:

```text
MANIFEST -> ACTIVATE -> SPEC -> ASSEMBLE -> BACKEND_BUILD -> RUNTIME
```

Each face declares the window in which registration is legal
(`docs/contracts/registration_phase_contract.md`).  The gate is monotonic and
`RUNTIME` is sticky: a live run seals the process against further registry
mutation.

## Where phases are entered

- `Run._build_spec` enters `MANIFEST`, then activates the pack runtime
  (manifest providers register under `ACTIVATE`).
- `build_spec` advances to at least `SPEC`.
- `build_live` advances to `ASSEMBLE`.
- `_build_env_and_sampler` advances to `BACKEND_BUILD`.
- `build_live` calls `seal_runtime()` immediately before returning the live
  env/runner/bridge resources.
- `PackLoader.activate` advances to at least `ACTIVATE` around the
  entrypoint and manifest provider registration.  An explicitly injected
  runtime is activated when the config needs a pack.

## Actuator split

The actuator surface is split into two registries:

1. **Law descriptor** (`unigym.actuator_law`): pure stdlib data, available by
   `SPEC`.  It declares config keys, gain keys, required gains, parts support,
   the neutral drives it serves, backend capabilities, the compiled plant a
   backend must expose, backend-owned limits, command support and whether a
   backend implementation is required.  An `ActuationGroup` carries a frozen
   `params` mapping whose keys are validated against the descriptor's
   `config_keys`; `gains`/`parts` remain the shorthand authoring faces and the
   merged payload reaches every factory through
   `ActuatorBuildContext.params`.
2. **Implementation** (`unigym.actuators.implementations`): a late-bound
   factory keyed by `(law, backend)`.  The MuJoCo factory returns an
   `ActuatorBase` and is materialized at `BACKEND_BUILD`.

The five built-in laws keep their concrete MuJoCo classes in
`ACTUATOR_REGISTRY` (the compatibility table) and register core descriptors in
`unigym.actuators.descriptors`.  The neutral IR derives its law/gain/parts
validation, drive matrix and `BACKEND_LAW_CAPABILITIES` compatibility view from
the descriptors; the hardcoded law/plant tables are retired.

## Pack manifest

The `unigym.pack/1` schema is unchanged.  Three additive provider kinds are
accepted on the `providers` face:

```yaml
providers:
  - id: acme.compliant_pd
    kind: actuator_law
    resource: actuators/compliant_pd.law.yaml

  - id: acme.compliant_pd.mujoco
    kind: actuator_implementation
    entrypoint: acme_actuators:make_mujoco
    params:
      law: acme.compliant_pd
      backend: mujoco
      kind: mujoco_ctrl

  - id: acme.reward_shaper
    kind: component
    entrypoint: acme_pack:reward_shaper_spec
```

Rules:

- `actuator_law` is resource- or entrypoint-backed, never `params`; the
  descriptor name must equal the item id; entrypoints require `trust: code`.
- `actuator_implementation` is entrypoint-only, with flat `law`/`backend`
  (and optional `kind`) params.
- The implementation's law must be owned by the same pack.
- The backend must be canonical and the pair is unique at materialization.
- Implementation modules are not imported during `ACTIVATE` or `SPEC`.
- `component` is entrypoint-only and must resolve to a `ComponentSpec` value;
  the spec name equals the item id and a pack declaring one must use `api: 1`.
  Component options are selected by the run config/profile, never the manifest.

## Provenance and rollback

Pack activation snapshots and restores every registry it can mutate: adapters,
robots, scene providers, content fillers, prop templates, terminations,
actuator laws, initializers, component specs and component profiles.  Values,
profiles and origins are restored together through `RegistrySnapshot`.

## Non-goals

- no `unigym.pack/2` schema bump;
- no pack dependency graph or topological ordering;
- no runtime actuator or component hot-swap; component factories stay in-process
  with no dynamic unload or isolation;
- no executor registry behaviour beyond its declared window;
- no changes to the existing actuator formulas.
