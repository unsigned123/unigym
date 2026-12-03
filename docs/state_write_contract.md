# State-write contract

Status: implementation contract for the batched state-write face of the N1
`NeutralEnv` MuJoCo path.

The state-write face is **world-frame**, **wxyz**, **normalized by core**, and
**name-addressed**. It writes simulator state directly; it is not an action
path and it does not advance policy time.

## 0. Surface

```python
run.env.set_root_state(
    env_ids=None, *, name, pos_w, quat_wxyz, lin_vel_w, ang_vel_w
) -> torch.Tensor
run.env.set_joint_state(
    env_ids=None, *, articulation, joint_names, position, velocity=None
) -> torch.Tensor
run.env.settle(env_ids=None) -> torch.Tensor
```

The three methods are on `NeutralEnv`; the backend beneath it declares the raw
write verbs on `unigym.backend_contract.Backend`. `env.capabilities.state_write`
is `True`; a backend whose capabilities say otherwise is rejected at
construction.

`env_ids` is a sequence or tensor of environment ids. `None` means every env.
The input order is preserved (a repeated id is a repeated write). Every
method returns the normalized `int64` id tensor. Ids outside
`[0, num_envs)` fail fast.

## 1. Frame contract

- All input tensors are **world frame**.
- Quaternions are **`(w, x, y, z)`**; core normalizes them before dispatch.
  A zero-norm (`<= 1e-12`) quaternion is a teaching error.
- `lin_vel_w` is the world linear velocity at the root link/body origin, not
  at the center of mass.
- `ang_vel_w` is the world angular velocity.
- Inputs are `(K, 3)` / `(K, 4)` floating tensors on the env device, where
  `K = len(env_ids)`. Non-finite values and wrong shapes/dtypes/devices fail
  fast.

## 2. `set_root_state`

- `name` addresses either a declared articulation with a free root or a free
  rigid prop.
- A fixed/welded articulation root is an honest error; use
  `set_joint_state` for its joints.
- Static or unbound props have no writable root and are an honest error.
- MuJoCo writes `qpos[root:root+3] = pos_w`,
  `qpos[root+3:root+7] = quat_wxyz`, `qvel[dof:dof+3] = lin_vel_w`, and
  `qvel[dof+3:dof+6] = R.T @ ang_vel_w`.
- The call never settles implicitly.

## 3. `set_joint_state`

- `articulation` is a declared articulation name.
- `joint_names` is an explicit, duplicate-free sequence; it fixes the
  `position`/`velocity` columns. Resolution is **by joint name**, never by
  simulator order.
- `position` is `(K, J)` absolute joint coordinate (rad; metres for slides).
- `velocity` is `(K, J)` or `None`; `None` leaves velocity unchanged.
- Unknown names are an honest error. Free/ball joints are rejected explicitly;
  only 1-DOF joints are accepted.
- The call never settles implicitly.

## 4. `settle`

`settle` recomputes derived state after writes through the backend reset hook
and refreshes the observation cache. It must be called before reading
observations that depend on the written pose.

1. MuJoCo: `mj_forward` for each touched `MjData`.
2. Refresh the typed observation registry (`env.obs`).

`settle` does not change the `time_in_episode` counter, episode id, or action
targets. Without a settle, the raw engine state is written but derived
quantities and cached observations may be stale.

## 5. Lifecycle

A later `reset_envs` / `reset_all` overwrites written state with the declared
spawn pose, joint defaults and zero velocities. State writes are therefore
episode state, not persistent configuration.
