# State-write contract

Status: implementation contract for the batched state-write face of the neutral
`unigym.backend_contract.Backend`.

The state-write face is **world-frame**, **wxyz**, **normalized by core**, and
**name-addressed**. It writes simulator state directly; it is not an action
path and it does not advance policy time.

## 0. Surface

```python
run.backend.write_root_state(
    env_ids, name, position, quaternion_wxyz, linear_velocity, angular_velocity
) -> None
run.backend.write_articulation_joint_state(
    env_ids, articulation, joint_names, position, velocity=None
) -> None
```

The backend owns these write verbs; components and callers hold no second
state-write facade. `backend.capabilities.state_write` is `True`; a backend
whose capabilities say otherwise is rejected at the call boundary.

`env_ids` is a sequence or tensor of environment ids. `None` means every env.
The input order is preserved (a repeated id is a repeated write). Ids outside
`[0, num_envs)` fail fast.

## 1. Frame contract

- All input tensors are **world frame**.
- Quaternions are **`(w, x, y, z)`**; core normalizes them before dispatch.
  A zero-norm (`<= 1e-12`) quaternion is a teaching error.
- `linear_velocity` is the world linear velocity at the root link/body origin,
  not at the center of mass.
- `angular_velocity` is the world angular velocity.
- Inputs are `(K, 3)` / `(K, 4)` floating arrays on the backend device, where
  `K = len(env_ids)`. Non-finite values and wrong shapes/dtypes/devices fail
  fast.

## 2. `write_root_state`

- `name` addresses either a declared articulation with a free root or a free
  rigid prop.
- A fixed/welded articulation root is an honest error; use
  `write_articulation_joint_state` for its joints.
- Static or unbound props have no writable root and are an honest error.
- MuJoCo writes `qpos[root:root+3] = position`,
  `qpos[root+3:root+7] = quaternion_wxyz`, `qvel[dof:dof+3] = linear_velocity`,
  and `qvel[dof+3:dof+6] = R.T @ angular_velocity`.
- The call never steps the engine implicitly.

## 3. `write_articulation_joint_state`

- `articulation` is a declared articulation name.
- `joint_names` is an explicit, duplicate-free sequence; it fixes the
  `position`/`velocity` columns. Resolution is **by joint name**, never by
  simulator order.
- `position` is `(K, J)` absolute joint coordinate (rad; metres for slides).
- `velocity` is `(K, J)` or `None`; `None` leaves velocity unchanged.
- Unknown names are an honest error. Free/ball joints are rejected explicitly;
  only 1-DOF joints are accepted.
- The call never steps the engine implicitly.

## 4. Derived state

`Backend.on_reset(env_ids)` recomputes derived state for the selected rows.
The runner calls it exactly once after every `before_reset` state writer and
before every `after_reset` hook.  The built-in `ResetComponent` only writes the
declared spawn/joint baseline; no component calls `on_reset`.  A component that
needs derived state reads it in `after_reset`, which runs after the canonical
reset.

State writes do not change the policy tick or action targets.

## 5. Lifecycle

A later backend reset overwrites written state with the declared spawn pose,
joint defaults and zero velocities. State writes are therefore episode state,
not persistent configuration.
