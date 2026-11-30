# Backend contract (v1)

Status: frozen at `unigym.backend_contract.CONTRACT_API_VERSION = 1`.

The neutral backend contract makes a backend a pure steppable physics engine.
It is engine-free: importing `unigym.backend_contract` loads neither a simulator
nor torch. It is the target that MuJoCo, MuJoCo Warp and Isaac Lab backends
implement in later phases; the older `unigym.env.backends` contract stays live
until the runner is cut over.

Design record:
`unigym-plan/plans/drafts/backend-contract-design-brief.md` (B1:
`backend-contract-step1-plan.md`).

## Verb and property set

`Backend` is the only object with engine access. Its abstract surface is
exactly:

- properties: `capabilities`, `settings`, `scene`, `articulations`, `props`;
- verbs: `read`, `write`, `step`, `on_reset`, `close`;
- concrete context manager: `__enter__`, `__exit__` (calls `close`).

There is intentionally no `reset_envs`/`reset_all`, `record`, `obs`, `query`,
`step_dt`, `num_envs`, `device`, `perm_il2pol`, `to_policy_order`,
`set_root_state`/`set_joint_state`, `settle`, `snapshot`/`restore`, `native` or
`model_edit` on the ABC.

`BackendScene`, `BackendArticulation` and `BackendProp` are pure descriptors:
they expose names, ownership, `q0`/limits and declared-order translations, but
never read/write/step physics and hold no engine handle.

## Capability bools

`BackendCapabilities` is a frozen dataclass with exactly nine exact `bool`
fields, all defaulting to `False`:

| Bool | Meaning |
| --- | --- |
| `multi_env` | native `N > 1` independent rows |
| `state_write` | `JointStateWrite` / `RootStateWrite` accepted |
| `camera_read` | `ReadKind.CAMERA_FRAME` accepted |
| `contact_read` | `ReadKind.CONTACT_MANIFOLD` accepted |
| `jacobian_read` | `ReadKind.JACOBIAN` accepted |
| `geometry_read` | `ReadKind.GEOMETRY` accepted |
| `props` | non-empty prop descriptors and prop reads/writes |
| `model_edit` | `ModelParameterWrite` accepted |
| `native_handle` | a native escape hatch exists |

A non-bool value raises `BackendInvariantError` naming the field and type.
`props=False` requires the `props` mapping to be empty. There is no Trait,
TraitRule, TraitScope, BackendSpec, QueryCapabilities, `full()` or string
dispatch.

## Read kinds and required keys

- `JOINT_STATE`: `position` `(N,J)`, `velocity` `(N,J)`.
- `ROOT_STATE`: `position` `(N,3)`, `quaternion_wxyz` `(N,4)`,
  `linear_velocity` `(N,3)`, `angular_velocity` `(N,3)`.
- `BODY_POSE`, `SITE_POSE`: `position` `(N,3)`, `quaternion_wxyz` `(N,4)`.
- `COM_STATE`: `position` `(N,3)`, `linear_velocity` `(N,3)`.
- `CAMERA_FRAME` (capability-gated, provisional): `rgb` `(N,H,W,3)` `uint8`,
  optional `depth` `(N,H,W)` `float64`.
- `CONTACT_MANIFOLD` (capability-gated, provisional): `position`, `normal`,
  `force`, each `(K,3)`.
- `JACOBIAN` (capability-gated, provisional): `jacobian` `(N,6,J)`.
- `GEOMETRY` (capability-gated, provisional): `distance` `(N,)` or `aabb`
  `(N,6)`.

`validate_read_result` is the pure checker: it enforces required keys, dtype,
shape, env-row order, finiteness and C-contiguity. `ReadResult.values` and
`ReadResult.meta` are frozen mappings.

## Write kinds

One request per call. `validate_write_request` normalizes ids, checks
shape/dtype/contiguity/finiteness and name tuples, and returns the
`WriteReceipt`.

- `JointStateWrite`: `env_ids`, `articulation`, explicit duplicate-free
  `joint_names`, `position` `(N,J)`, optional `velocity` `(N,J)`.
- `RootStateWrite`: `env_ids`, `name`, `position` `(N,3)`,
  `quaternion_wxyz` `(N,4)` (non-zero; normalized by the backend),
  `linear_velocity` `(N,3)`, `angular_velocity` `(N,3)`.
- `ActuatorTargetWrite`: `env_ids`, `articulation`, explicit duplicate-free
  `actuator_names`, `target` `(N,A)`. Always required; no capability gate.
- `ModelParameterWrite` (provisional): `name`, `fields`.

State and model writes report `requires_on_reset=True`; actuator target writes
report `False`.

## dtype / device / frame / order / stale / reset rules

- Dtype: neutral arrays are `numpy.float64` (`rgb` is `uint8`, indices
  `int64`). CPU-only; no tensor or device object crosses the contract.
- Layout: C-contiguous.
- Frame: world frame, z-up, right-handed, SI; poses and velocities are world;
  contact normals point A to B; jacobians are world-frame. Quaternions are
  `wxyz`.
- Order: joints/actuators use the declared `joint_names`/`actuator_names`
  order; request `fields` fixes columns. There is no policy order in the
  contract.
- Env order: `env_ids=None` means ascending `arange(num_envs)`. Explicit ids
  keep their order and duplicates; they must be one-dimensional integer ids in
  `[0, num_envs)`.
- Stale rule: after `write`, raw joint/root values read back immediately, but
  derived state (COM, FK body poses, contacts, jacobians, geometry, camera
  poses) is stale until `on_reset` for the written ids. After `step`, all reads
  are post-step.
- Reset split: the runner chooses which envs reset and writes the neutral
  disposition; `on_reset` only clears engine transients and recomputes derived
  state for the selected envs. It never advances the engine or sets `qpos`.
  `close` is idempotent; every verb after it raises `BackendClosedError`.

## Errors

`BackendContractError` is the base (a `UniGymError`). `CapabilityNotSupported`
is also a `NotImplementedError`. `InvalidBackendRequest` is also a
`ValueError`. `UnknownEntityError` lists available names. `BackendClosedError`
names the backend. `BackendInvariantError` covers capability/settings/result/
re-entrancy invariant violations.

## Compatibility and migration

- B1 is additive: `unigym/backend_contract/` is a new subpackage; no existing
  public name changed and no runtime behaviour changed.
- `unigym.env.backends.base.EnvBackend` / `BackendCapabilities` and the
  query/camera/prop capability machinery stay untouched until the runner
  cutover. New code imports from `unigym.backend_contract`; the contract never
  imports the old package.
- The backend no longer performs episode resets, observation refresh or
  policy-order mapping. That becomes runner-owned at cutover; this contract is
  not a drop-in replacement for `EnvBackend` until then.
- The import gate is a `pyproject.toml` forbidden contract for `unigym.*`
  layers plus a subprocess meta test that also forbids the external engine
  roots (`torch`, `mujoco`, `mujoco_warp`, `warp`, `isaaclab`, `omni`), because
  import-linter 2.15 needs `include_external_packages` for external forbidden
  modules and this repository does not enable it globally.
