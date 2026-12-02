# Backend contract (v1)

Status: frozen at `unigym.backend_contract.CONTRACT_API_VERSION = 1`.

The neutral backend contract makes a backend a pure steppable physics engine.
It is engine-free: importing `unigym.backend_contract` loads neither a simulator
nor torch. It is the target that MuJoCo, MuJoCo Warp and Isaac Lab backends
implement in later phases; the older `unigym.env.backends` contract stays live
until the runner is cut over.

Design record:
`unigym-plan/plans/drafts/backend-contract-design-brief.md` (B1:
`backend-contract-step1-plan.md`). The original draft's generic
`ReadRequest`/`WriteRequest` union was superseded during B1 review by the
explicit typed methods below; this page is normative for the frozen v1 surface.

## Verb and property set

`Backend` is the only object with engine access. Its surface is exactly:

- properties: `capabilities`, `settings`, `scene`, `articulations`, `props`;
- lifecycle verbs: `step`, `on_reset`, `close`;
- reads: `read_articulation_joint_state`, `read_prop_joint_state`,
  `read_root_state`, `read_body_pose`,
  `read_site_pose`, `read_com_state`, `read_contact_body`,
  `read_contact_points`, `read_camera_frame`,
  `read_jacobian`, `read_geometry_aabb`,
  `read_geometry_distance`;
- writes: `write_articulation_joint_state`, `write_prop_joint_state`,
  `write_root_state`,
  `write_native_joint_position_target`, `write_native_joint_velocity_target`,
  `write_native_joint_torque_target`, `write_soft_joint_torque`,
  `write_model_parameter`;
- concrete context manager: `__enter__`, `__exit__` (calls `close`).

Read/write methods are concrete on the ABC and raise `NotImplementedError` by
default; they are never silent no-ops. A backend implements the quantities it
supports. There is intentionally no generic `read`/`write`, `ReadRequest`,
`ReadResult`, `WriteRequest`, `WriteReceipt`, `ReadKind` or `WriteKind` dispatch,
and no `reset_envs`/`reset_all`, `record`, `obs`, `query`, `step_dt`,
`num_envs`, `device`, `perm_il2pol`, `to_policy_order`,
`set_root_state`/`set_joint_state`, `settle`, `snapshot`/`restore`, `native` or
`model_edit` escape hatch.

`BackendScene`, `BackendArticulation` and `BackendProp` are pure descriptors:
they expose names, ownership, `default_joint_positions`/limits and
declared-order translations, but never read/write/step physics and hold no
engine handle. The scene descriptor has no `num_envs` or `timestep`; the
runtime env count and physics step are backend-owned and appear in
`BackendSettings`. The neutral articulation has no actuator surface; native
actuator identity is backend-local and keyed by joint and target kind.

## Capability bools

`BackendCapabilities` is a frozen dataclass with exact `bool` fields, all
defaulting to `False`:

| Bool | Meaning |
| --- | --- |
| `multi_env` | native `N > 1` independent rows |
| `state_write` | articulation/prop joint state and root state writes accepted |
| `native_position_control` | a native joint-position target path exists |
| `native_velocity_control` | a native joint-velocity target path exists |
| `native_torque_control` | a native joint-torque target path exists |
| `soft_torque_control` | `write_soft_joint_torque` is accepted |
| `camera_read` | `read_camera_frame` accepted; at least one declared renderable camera exists |
| `camera_rgb` | a declared camera serves the `rgb` stream |
| `camera_depth` | at least one declared camera serves the `depth` stream |
| `contact_body_read` | L0 `read_contact_body` accepted; the record is `contact_contract.ContactBodyInfo` |
| `contact_read` | L1 core contact point read accepted; the canonical raw record is `contact_contract.ContactPointInfo` |
| `contact_detail_read` | L1 optional detail fields accepted |
| `contact_moment_read` | L0 net moment accepted; always `False` in C2 (no pivot/frame semantics) |
| `contact_constraint_read` | L2a constraint rows/Jacobian accepted |
| `contact_wrench_read` | L2b per-contact/joint wrench accepted |
| `jacobian_read` | `read_jacobian` accepted |
| `geometry_read` | `read_geometry_aabb` / `read_geometry_distance` accepted |
| `props` | non-empty prop descriptors and prop reads/writes |
| `model_edit` | `write_model_parameter` accepted |
| `native_handle` | a future native escape hatch exists |

A non-bool value raises `BackendInvariantError` naming the field and type.
`props=False` requires the `props` mapping to be empty. There is no Trait,
TraitRule, TraitScope, BackendSpec, QueryCapabilities, `full()` or string
dispatch. Optional operations are gated on the bool and otherwise raise
`CapabilityNotSupported`. For native control, the four control bools describe
whether a path exists at all; a backend's per-articulation actuator map is
authoritative for which individual joints and target kinds are available, and
a request for an absent joint/kind raises `InvalidBackendRequest`.

## Read methods

Reads return direct neutral data. Fixed-shape reads return tuples of arrays;
camera frames return the small frozen `CameraFrame` record. Raw contact point
records live in `unigym.contact_contract` as `ContactPointInfo`, the single
canonical raw type. No read returns a generic validated wrapper.

- `read_articulation_joint_state(env_ids, articulation, joint_names=None)` ->
  an articulation's `(position, velocity)`, each `(N,J)` `float64`. It resolves
  only through the articulation owner. `joint_names=None` uses the declared
  order; explicit names fix the columns in request order.
- `read_prop_joint_state(env_ids, prop, joint_names=None)` ->
  a prop's scalar-joint `(position, velocity)`, each `(N,J)` `float64`. It
  resolves only through the prop owner. A rigid prop has no scalar joints and
  returns empty `(N,0)` arrays for `joint_names=None`; an explicit name raises
  `UnknownEntityError`.
- `read_root_state(env_ids, name)` ->
  `(position, quaternion_wxyz, linear_velocity, angular_velocity)`, with shapes
  `(N,3)`, `(N,4)`, `(N,3)`, `(N,3)`.
- `read_body_pose(env_ids, name, body)` ->
  `(position, quaternion_wxyz)`, each for one body.
- `read_site_pose(env_ids, name, site)` ->
  `(position, quaternion_wxyz)`, each for one site.
- `read_com_state(env_ids, name)` ->
  `(position, linear_velocity)`, each `(N,3)`. The position is the mass centre
  of the entity's whole body subtree; the velocity is its world linear
  velocity.
- `read_contact_body(env_ids)` -> `ContactBodyInfo`, the L0 per-body net
  contact snapshot; gated by `contact_body_read`.  `force[i, b]` is the net
  world-frame force on body `b` in newtons, including every contact touching
  that body (the other side receives the negation).  Columns are scene bodies
  excluding the MuJoCo world body; static fixtures are scene bodies and are
  included.  An explicit `"world"` L0 request is an `UnknownEntityError`.
  `net_moment` is always `None` in C2 and `contact_moment_read` is `False`.
- `read_contact_points(env_ids)` -> `ContactPointInfo`, the L1 raw point
  snapshot; gated by `contact_read`.  `body_a`/`body_b` are the two contact
  bodies (L1 may label the world body).  `position` is the world contact point,
  `normal_a_to_b` points from A to B, `force_on_b` is the world force on
  `body_b`, and `impulse_on_b = force_on_b * physics_dt`.  `impulse_on_b` is a
  derived one-substep impulse, not an independent solver buffer.
  `physics_dt` is the compiled one-substep period.  `separation` is signed
  (negative is penetration); `friction` is the world tangential force on
  `body_b`; `collider_a`/`collider_b` are compiled geom names or `None` for an
  unnamed geom.  The optional fields are `None` unless `contact_detail_read` is
  true.  `snapshot_id` is the cumulative backend `mj_step` count at capture and
  does not advance on `on_reset`; `truncated` is true when `max_points` capped
  at least one env block, so a truncated read is a sample, not exhaustive.
  `efc_address` is not exposed in C2.
- The build-time `BackendContactConfig` body filter uses exact scene-body names
  in request order.  `body_match="any"` (the default) keeps an L1 point when
  either side is selected; `"both"` keeps it only when both sides are selected
  and requires `point_info=True` plus a non-empty filter.  L0 always aggregates
  any side and is unaffected by `body_match`.
- `read_camera_frame(env_ids, camera)` -> `CameraFrame(rgb=(N,H,W,3) uint8,
  depth=(N,H,W) float64 | None)`; gated by `camera_read`. `camera` is a
  declared renderable camera: asset-internal cameras stay scene inventory but
  are not auto-enabled. RGB is mandatory; a depth-only declaration is rejected
  at build time because `CameraFrame.rgb` is required. Depth is optional metric
  z-depth (`Renderer` optical-axis depth), returned as `float64`; values greater
  than the declared `far_clip` are masked to `inf`. Frames are env-major and
  follow the requested `env_ids` order, with an empty selection returning zero
  rows without creating a renderer. The renderer reads from a private
  `MjData` copy refreshed by `mj_copyData` + `mj_forward`, so a camera read
  never forwards or solves the live env data and cannot perturb physics.
- `read_jacobian(env_ids, articulation, name)` -> `(N,6,J)` `float64`; gated by
  `jacobian_read`. `name` is one body of that articulation. The target is the
  body frame origin in the world frame (not the body COM), rows `0:3` are
  translational and rows `3:6` rotational, and the `J = len(joint_names)`
  columns are the declared joints in declared order. Base/free-root DOFs are
  excluded, so `J @ qdot` is the declared-joint contribution only, not the
  full body twist of a free-root articulation.
- `read_geometry_aabb(env_ids, name)` -> world AABB `(N,6)`
  (`xmin,ymin,zmin,xmax,ymax,zmax`, metres); gated by `geometry_read`. `name`
  is one named geom, including a static world geom; it is not an entity name.
- `read_geometry_distance(env_ids, name, other)` -> minimum surface distance
  `(N,)` metres, `0` for touch or overlap; gated by `geometry_read`. `name` and
  `other` are two distinct named geoms; the value is symmetric in pair order.

`name` in `read_root_state`/`read_com_state` is an articulation or prop name;
`read_body_pose`/`read_site_pose` accept that owner plus one body/site name.
Camera result shapes are provisional in v1.  Contact records follow
`unigym.contact_contract.CONTRACT_API_VERSION = 2`; note that C2 is a breaking
contact-contract change (`normal` -> `normal_a_to_b`, `force` -> `force_on_b`,
`moment` -> `net_moment`, `snapshot_step` -> `snapshot_id`) with no aliases.

## Write methods

Writes return `None`. There is one method per neutral quantity; no heterogeneous
batch and no receipt object.

- `write_articulation_joint_state(env_ids, articulation, joint_names,
  position, velocity=None)`: absolute articulation joint position `(N,J)` and
  optional velocity `(N,J)` in the explicit joint-name order.
- `write_prop_joint_state(env_ids, prop, joint_names, position, velocity=None)`:
  absolute prop scalar-joint position `(N,J)` and optional velocity `(N,J)`. An
  empty selection raises `InvalidBackendRequest`; a rigid prop has no writable
  scalar joints.
- `write_root_state(env_ids, name, position, quaternion_wxyz,
  linear_velocity, angular_velocity)`: world-frame root pose/velocity;
  quaternions are `wxyz`, non-zero, and normalized by the backend.
- `write_native_joint_position_target(env_ids, articulation, joint_names,
  target)`: `(N,J)` joint-position targets written through the engine's native
  position actuators; gated by `native_position_control`.
- `write_native_joint_velocity_target(env_ids, articulation, joint_names,
  target)`: `(N,J)` joint-velocity targets through native velocity actuators;
  gated by `native_velocity_control`.
- `write_native_joint_torque_target(env_ids, articulation, joint_names,
  target)`: `(N,J)` joint-torque targets through native torque actuators;
  gated by `native_torque_control`.
- `write_soft_joint_torque(env_ids, articulation, joint_names, torque)`:
  `(N,J)` joint-space torques applied by the backend's software control path
  (MuJoCo `qfrc_applied`); gated by `soft_torque_control`.
- `write_model_parameter(name, fields)` (provisional): model parameters; gated
  by `model_edit`.

`write_articulation_joint_state`, `write_prop_joint_state` and
`write_root_state` require `state_write`. State/model
writes require a follow-up `on_reset` before derived reads are fresh. Native
control and soft torque writes persist until rewritten or `on_reset` clears
them, and do not by themselves require a follow-up `on_reset`. Native writes
fail fast when the backend or the addressed joint has no matching target kind.
Implementations validate arguments at method entry with the contract validation
helpers and raise `InvalidBackendRequest` or `BackendInvariantError` before
touching the engine.

## dtype / device / frame / order / stale / reset rules

- Dtype: neutral arrays are `numpy.float64` (`rgb` is `uint8`, indices
  `int64`). CPU-only; no tensor or device object crosses the contract.
- Layout: C-contiguous.
- Frame: world frame, z-up, right-handed, SI; poses and velocities are world;
  contact normals point A to B; jacobians are world-frame. Quaternions are
  `wxyz`.
- Order: joint writes use the explicit request names mapped into the declared
  `joint_names` order. Articulation methods resolve only articulation owners;
  prop methods resolve only prop owners. The wrong owner kind raises
  `UnknownEntityError` with the expected kind and available names; there is no
  fallback between them. Native control paths are backend-local and resolved by
  joint name and target kind. There is no policy order in the contract.
- Env order: `env_ids=None` means ascending `arange(num_envs)`. Explicit ids
  keep their order and must be duplicate-free; they must be one-dimensional
  integer ids in `[0, num_envs)`. A duplicate selection is rejected so a write
  can address each env at most once. A backend with `multi_env=False` accepts
  only `None` or `[0]` and cannot report `num_envs > 1`, so an empty selection
  is rejected there; when `multi_env=True`, an empty selection is an explicit
  no-op for every verb.
- Stale rule: after a state write, raw joint/root values read back immediately,
  but derived state (COM, FK body poses, contacts, jacobians, geometry, camera
  poses) is stale until `on_reset` for the written ids. After `step`, all reads
  are post-step.
- Contact snapshots follow the same rule: a normal `step` captures every env
  once at the end of the step; a partial `on_reset` refreshes only the selected
  envs after `mj_forward`; a state write invalidates only the written envs.  A
  read of a stale or never-captured env raises `BackendInvariantError` naming
  the env; a mixed selection fails as a whole rather than dropping rows.
  `snapshot_id` does not advance on `on_reset`, so two snapshots on either side
  of a reset can share it (C2 limitation).
- Reset split: the runner chooses which envs reset and writes the neutral
  disposition; `on_reset` only clears engine transients and recomputes derived
  state for the selected envs. Unselected envs keep their transients; an empty
  selection is a no-op when `multi_env=True` and is rejected when
  `multi_env=False`. It never advances the engine or sets `qpos`. `close` is
  idempotent; every lifecycle/read/write verb after it raises
  `BackendClosedError`.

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


## Camera rendering (B2c-4 slice 2)

The MuJoCo backend builds declared world cameras on the model world body and
declared articulation/prop cameras on their owner's compiled mount body. A
camera declares its intrinsics once; the compiled descriptor owns the camera id
and mount facts. Rendering is synchronous and lazy: the backend creates and
caches one `mujoco.Renderer` per camera/intrinsics/streams key on first read and
closes every cached renderer before clearing its `MjData` tuple.

Production deployments use `MUJOCO_GL=egl`. The backend does not mutate process
environment variables; set `MUJOCO_GL=egl` in the deployment environment before
importing `mujoco`. A renderer creation failure is a teaching
`BackendInvariantError` naming the backend, camera, original exception and the
EGL hint; it never returns a synthetic frame.
