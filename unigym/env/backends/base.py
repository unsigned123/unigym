"""EnvBackend contract: the neutral surface consumed by the runner and sinks.

This module is **torch-only** and engine-free so the protocol, structural
validator and state-write helpers are unit-testable offline.  A backend is the
per-step environment behind the rollout loop; upper layers talk to it exactly
through this surface, never through a concrete engine class.

The required surface is the N1 neutral one: typed observations, named-action
stepping, one-articulation controls, state writes and lifecycle/reset methods.
Engine-specific reads, managers, queries, cameras, contacts, props, rewind and
model edit are deliberately absent; requesting one of those features fails at
the composition boundary before engine state exists.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

from ...backend_contract.capabilities import BackendCapabilities as NeutralBackendCapabilities
from ...core import quat
from ..obs import ObservationConfig, ObservationRegistry, ObsSnapshot
from ...runtime.actions import NamedAction

if TYPE_CHECKING:
    from ...runtime.actions import OrderedActionGroup
    from ...runtime.controllers import (
        ArticulationRuntime,
        ControlRuntime,
        ControlSet,
    )


# --------------------------------------------------------------------------- #
# per-step product
# --------------------------------------------------------------------------- #
Record = Mapping[str, torch.Tensor]
"""Canonical record values are tensors; no non-tensor payload is admitted."""


@dataclass(frozen=True)
class EnvStep:
    """One backend step's typed observation/record product."""

    t: int
    obs: ObsSnapshot
    record: Record
    reset_env_ids: torch.Tensor
    should_reset: bool


# --------------------------------------------------------------------------- #
# the protocol
# --------------------------------------------------------------------------- #
@runtime_checkable
class EnvBackend(Protocol):
    """Structural interface every collection backend must satisfy.

    See the module docstring for the full semantic contract; the Protocol
    only fixes names/signatures (structural typing, no inheritance).
    """

    # attributes (populated by the backend implementation)
    num_envs: int
    device: str
    obs: ObservationRegistry
    controls: dict[tuple[str, str], ControlRuntime]
    articulations: dict[str, ArticulationRuntime]
    perm_il2pol: torch.Tensor
    perm_pol2il: torch.Tensor
    policy_joint_pos_limits: tuple[torch.Tensor, torch.Tensor] | None
    capabilities: NeutralBackendCapabilities
    observations: ObservationConfig
    action_groups: tuple[OrderedActionGroup, ...]
    control_plan: ControlSet | None

    def set_root_state(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
        *,
        name: str,
        pos_w: torch.Tensor,
        quat_wxyz: torch.Tensor,
        lin_vel_w: torch.Tensor,
        ang_vel_w: torch.Tensor,
    ) -> torch.Tensor: ...

    def set_joint_state(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
        *,
        articulation: str,
        joint_names: Sequence[str],
        position: torch.Tensor,
        velocity: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def settle(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
    ) -> torch.Tensor: ...

    def step(
        self,
        actions: Sequence[NamedAction],
        raw_action: torch.Tensor | None = None,
        cmd: torch.Tensor | None = None,
    ) -> EnvStep: ...

    def record(self) -> Record: ...

    def reset_envs(self, env_ids: torch.Tensor) -> torch.Tensor: ...

    def reset_all(self) -> torch.Tensor: ...

    def to_policy_order(self, x_il: torch.Tensor) -> torch.Tensor: ...

    def to_il_order(self, x_pol: torch.Tensor) -> torch.Tensor: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------- #
# state-write helpers (world frame, wxyz, name-addressed)
# --------------------------------------------------------------------------- #
# The three methods (set_root_state / set_joint_state / settle) are ordinary
# backend methods gated by BackendCapabilities.state_write;
# see docs/state_write_contract.md.
def _ids_tolist(ids: torch.Tensor) -> list[int]:
    """The normalized env ids as Python ints (error-message rendering only)."""
    return [int(value) for value in ids]


def normalize_state_env_ids(
    env_ids: Sequence[int] | torch.Tensor | None,
    num_envs: int,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Normalize a state-write env selection to a 1-D int64 tensor.

    ``None`` selects every env.  Input order is preserved (a repeated id is a
    repeated write, matching ``reset_envs``); ids outside ``[0, num_envs)``
    fail fast.  Floating/bool id tensors are a teaching error, not coerced.
    """
    if env_ids is None:
        return torch.arange(num_envs, dtype=torch.int64, device=device)
    if isinstance(env_ids, (str, bytes)):
        raise TypeError(
            f"env_ids must be a sequence of ints or a tensor, got " f"{type(env_ids).__name__}"
        )
    ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.as_tensor(list(env_ids))
    if ids.ndim != 1:
        raise ValueError(f"env_ids must be 1-D, got shape {tuple(ids.shape)}")
    if ids.dtype != torch.int64:
        if ids.is_floating_point() or ids.dtype == torch.bool:
            raise TypeError(f"env_ids must carry integer ids, got dtype {ids.dtype}")
        ids = ids.to(torch.int64)
    ids = ids.to(device=device)
    if ids.numel():
        low, high = int(ids.min()), int(ids.max())
        if low < 0 or high >= num_envs:
            raise ValueError(f"env_ids {_ids_tolist(ids)} are outside [0, num_envs={num_envs})")
    return ids


def validate_state_tensor(
    value: torch.Tensor,
    *,
    field: str,
    rows: int,
    cols: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Validate one ``(rows, cols)`` state-write tensor (shape/type/device/finite)."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{field} must be a torch.Tensor, got {type(value).__name__}")
    if tuple(value.shape) != (rows, cols):
        raise ValueError(f"{field} shape {tuple(value.shape)} != required ({rows}, {cols})")
    if not value.is_floating_point():
        raise TypeError(f"{field} must be a floating tensor, got dtype {value.dtype}")
    expected = str(torch.device(device))
    if str(value.device) != expected:
        raise ValueError(f"{field} is on device {value.device}, expected {expected}")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{field} contains non-finite values")
    return value


def _require_state_tensor(value: object, *, field: str) -> torch.Tensor:
    """Narrow a dual-dtype math result to a tensor (runtime-checked)."""
    if not isinstance(value, torch.Tensor):  # pragma: no cover - core invariant
        raise TypeError(f"{field} did not produce a torch.Tensor")
    return value


def normalize_state_quat(
    quat_wxyz: torch.Tensor,
    *,
    rows: int,
    device: str | torch.device,
    field: str = "quat_wxyz",
) -> torch.Tensor:
    """Validate + normalize a ``(rows, 4)`` wxyz quaternion (core-owned math)."""
    value = validate_state_tensor(quat_wxyz, field=field, rows=rows, cols=4, device=device)
    norms = value.square().sum(dim=-1).sqrt()
    if bool((norms <= 1e-12).any()):
        raise ValueError(f"{field} contains a zero-norm quaternion")
    return _require_state_tensor(quat.normalize(value), field=field)


class BackendContractError(AssertionError):
    """Raised when a backend violates the structural EnvBackend contract."""


# --------------------------------------------------------------------------- #
# structural validator (pure torch, offline-runnable)
# --------------------------------------------------------------------------- #
def _validate_control_runtimes(env: EnvBackend) -> list[ControlRuntime]:
    """Validate ``env.controls`` / ``env.articulations``; return body controls."""
    controls = env.controls
    articulations = env.articulations
    if not isinstance(controls, dict) or not controls:
        raise BackendContractError(
            "controls must be a non-empty {(articulation, name): ControlRuntime} mapping"
        )
    if not isinstance(articulations, dict) or not articulations:
        raise BackendContractError(
            "articulations must be a non-empty {name: ArticulationRuntime} " "mapping"
        )
    for key, rt in controls.items():
        for member in (
            "name",
            "adapter",
            "articulation",
            "joint_names",
            "q0",
            "drive",
            "target",
        ):
            if not hasattr(rt, member):
                raise BackendContractError(
                    f"control {key!r} lacks the ControlRuntime member " f"{member!r}"
                )
        expected = (str(rt.articulation), str(rt.name))
        if key != expected:
            raise BackendContractError(
                f"controls key {key!r} != runtime identity {expected!r}; the "
                f"authoritative key is (articulation, name), never a bare name"
            )
        if not getattr(rt, "prop", False) and rt.articulation not in articulations:
            raise BackendContractError(
                f"control {key!r} names unknown articulation " f"{rt.articulation!r}"
            )
        q0 = rt.q0
        if (
            not isinstance(q0, torch.Tensor)
            or q0.dtype != torch.float32
            or tuple(q0.shape) != (len(rt.joint_names),)
        ):
            raise BackendContractError(
                f"control {key!r} q0 must be a float32 tensor of shape " f"({len(rt.joint_names)},)"
            )
    bodies = [c for c in controls.values() if c.role == "body"]
    if not bodies:
        raise BackendContractError("controls declares no explicit body group (role == 'body')")
    return bodies


def _validate_flat_permutations(
    env: EnvBackend,
    p12: torch.Tensor,
    p21: torch.Tensor,
    il: list[str],
    j: int,
    n: int,
) -> None:
    """The single-policy flat permutation/round-trip face."""
    if tuple(p12.shape) != (j,):
        raise BackendContractError(f"perm_il2pol must have shape ({j},)")
    if not torch.equal(p21, torch.argsort(p12)):
        raise BackendContractError("perm_pol2il must be the inverse of perm_il2pol")
    if int(p12.min()) < 0 or int(p12.max()) >= len(il):
        raise BackendContractError("perm_il2pol out of range for the asset joint names")
    x = torch.zeros(n, len(il), device=env.device)
    if tuple(env.to_policy_order(x).shape) != (n, j):
        raise BackendContractError("to_policy_order must map (N, len(il)) -> (N, J)")
    if tuple(env.to_il_order(torch.zeros(n, j, device=env.device)).shape) != (n, j):
        raise BackendContractError("to_il_order must map (N, J) -> (N, J)")


def assert_backend_contract(
    env: EnvBackend,
    exercise_step: bool = False,
) -> None:
    """Structurally validate *env* against the EnvBackend contract.

    Pure-torch and offline-runnable.  With ``exercise_step=True`` the
    validator additionally calls ``env.step`` once with zero targets and
    validates the returned observation snapshot/record against the schema —
    safe for in-process fakes, never call it on a live simulation backend.
    """
    # 1) member presence (explicit: a None/placeholder attribute must fail)
    methods = ("step", "reset_envs", "reset_all", "close", "to_policy_order", "to_il_order")
    attrs = (
        "num_envs",
        "device",
        "obs",
        "controls",
        "articulations",
        "perm_il2pol",
        "perm_pol2il",
        "policy_joint_pos_limits",
    )
    missing = [m for m in methods if not callable(getattr(env, m, None))]
    missing += [a for a in attrs if not hasattr(env, a)]
    if missing:
        raise BackendContractError(
            f"backend {type(env).__name__} does not satisfy the EnvBackend "
            f"protocol; missing/invalid members: {missing}"
        )

    n = env.num_envs
    if not isinstance(n, int) or n <= 0:
        raise BackendContractError(f"num_envs must be a positive int, got {n!r}")
    try:
        probe = torch.zeros(1, device=env.device)
    except Exception as e:  # pragma: no cover; wide on purpose: any device
        # failure is a contract violation -> typed raise below
        raise BackendContractError(f"invalid device {env.device!r}: {e}") from e
    del probe

    # 2) the per-control / per-articulation runtimes
    body_controls = _validate_control_runtimes(env)
    runtime = body_controls[0]
    pol = list(runtime.joint_names)
    art = env.articulations[runtime.articulation]
    il = list(art.joint_names)
    j = len(pol)
    p12, p21 = env.perm_il2pol, env.perm_pol2il
    for name, t in (("perm_il2pol", p12), ("perm_pol2il", p21)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.int64 or t.ndim != 1:
            raise BackendContractError(f"{name} must be an int64 1-D tensor")
    if len(body_controls) == 1 and len(env.articulations) == 1:
        _validate_flat_permutations(env, p12, p21, il, j, n)

    # 3) limits / managers
    lim = env.policy_joint_pos_limits
    if lim is not None:
        if (
            not isinstance(lim, tuple)
            or len(lim) != 2
            or any(not isinstance(t, torch.Tensor) or tuple(t.shape) != (n, j) for t in lim)
        ):
            raise BackendContractError("policy_joint_pos_limits must be None or ((N, J), (N, J))")
    schema = getattr(env.obs, "schema", None)
    if schema is None:
        raise BackendContractError("obs registry must expose an ObservationSchema")

    # 4) optional live exercise (fakes / offline tests only)
    if exercise_step:
        actions = tuple(
            NamedAction.zeros(
                n,
                rt.articulation,
                list(rt.joint_names),
                rt.target,
                device=env.device,
            )
            for rt in body_controls
        )
        step = env.step(actions)
        if not isinstance(step.obs, ObsSnapshot):
            raise BackendContractError("step().obs must be an ObsSnapshot")
        for key, value in step.obs.values.items():
            if not isinstance(value, torch.Tensor):
                raise BackendContractError(f"obs[{key!r}] must be a torch tensor")
            if value.shape[0] != n:
                raise BackendContractError(
                    f"obs[{key!r}].shape[0] {value.shape[0]} != num_envs {n}"
                )
            if str(value.device) != str(torch.device(env.device)):
                raise BackendContractError(f"obs[{key!r}] on {value.device}, expected {env.device}")
        record = env.record()
        for key in env.obs.schema.record_keys():
            if key not in record:
                raise BackendContractError(f"record missing schema key {key!r}")
        for key in ("time_in_episode", "episode_id"):
            if key not in record:
                raise BackendContractError(f"record missing bookkeeping key {key!r}")


def assert_run_env_ownership(env: EnvBackend) -> None:
    """Fail fast when a Run-built env lacks the ownership surface.

    ``assert_backend_contract`` stays minimal so offline fakes that only
    satisfy the collection contract remain valid; this check runs only at the
    ``Run`` build boundary after the run layer stamped the plan/action-group/
    declaration fields.
    """
    data_attrs = (
        "action_groups",
        "control_plan",
    )
    missing = [name for name in data_attrs if not hasattr(env, name)]
    if missing:
        raise BackendContractError(
            f"backend env {type(env).__name__} does not implement the Run "
            f"ownership surface; missing: {missing}"
        )
