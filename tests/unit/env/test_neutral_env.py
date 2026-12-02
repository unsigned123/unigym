"""NeutralEnv construction, validation, state writes and lifecycle."""

from __future__ import annotations

import math

import pytest
import torch

from tests._support.fakes.backend_contract import (
    JOINT_NAMES,
    FakeSceneBackend,
    make_backend,
)
from unigym.backend_contract import BackendCapabilities
from unigym.env.neutral import NeutralEnv
from unigym.env.obs import ObservationConfig
from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime

ARTICULATION = "arm"


def _articulation(root: str = "free") -> ArticulationRuntime:
    return ArticulationRuntime(
        name=ARTICULATION,
        root=root,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        spawn={"pos": [1.0, 2.0, 3.0], "yaw": 0.5},
    )


def _control(
    *,
    drive: str = "position_pd",
    target: str = "position",
    role: str = "body",
    name: str = "body",
) -> ControlRuntime:
    return ControlRuntime(
        name=name,
        adapter="manual",
        articulation=ARTICULATION,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive=drive,
        target=target,
        required=True,
        role=role,
    )


def _pd_gains() -> dict[tuple[str, str], tuple[float, float]]:
    return {(ARTICULATION, joint): (20.0, 0.5) for joint in JOINT_NAMES}


def _build(
    *,
    num_envs: int = 1,
    capabilities: BackendCapabilities | None = None,
    articulations: dict[str, ArticulationRuntime] | None = None,
    controls: list[ControlRuntime] | None = None,
    observations: ObservationConfig | None = None,
    pd_gains: dict[tuple[str, str], tuple[float, float]] | None = None,
    decimation: int = 2,
) -> tuple[NeutralEnv, FakeSceneBackend]:
    backend = make_backend(num_envs=num_envs, capabilities=capabilities)
    env = NeutralEnv(
        backend,
        articulations=articulations or {ARTICULATION: _articulation()},
        controls=controls or [_control()],
        observations=observations or ObservationConfig(robot=(ARTICULATION,)),
        decimation=decimation,
        pd_gains=_pd_gains() if pd_gains is None else pd_gains,
    )
    return env, backend


def test_neutral_env_builds_the_declared_single_articulation_contract() -> None:
    """Construction publishes the full contract fields for one articulation."""
    env, backend = _build(num_envs=2)
    try:
        assert env.num_envs == 2
        assert env.device == "cpu"
        assert set(env.articulations) == {ARTICULATION}
        assert set(env.controls) == {(ARTICULATION, "body")}
        assert env.perm_il2pol.tolist() == [0, 1]
        assert env.perm_pol2il.tolist() == [0, 1]
        assert env.step_dt == pytest.approx(2 * backend.settings.physics_dt)
        limits = env.policy_joint_pos_limits
        assert limits is not None
        assert tuple(limits[0].shape) == (2, 2)
        assert limits[0].dtype == torch.float32
    finally:
        env.close()


def test_neutral_env_serves_only_the_supported_capabilities() -> None:
    """Served capabilities describe exactly what N1 implements."""
    env, _ = _build()
    try:
        caps = env.capabilities
        assert caps.multi_env is True
        assert caps.state_write is True
        assert caps.soft_torque_control is True
        assert caps.native_position_control is False
        assert caps.native_torque_control is False
        assert caps.camera_read is False
        assert caps.contact_read is False
        assert caps.props is False
        assert caps.model_edit is False
        assert caps.native_handle is False
    finally:
        env.close()


def test_neutral_env_initial_reset_uses_spawn_and_q0() -> None:
    """Construction resets once so state is the declared spawn, not qpos0."""
    env, backend = _build()
    try:
        position, quaternion, linear, angular = backend.read_root_state(None, ARTICULATION)
        assert position.tolist() == [[1.0, 2.0, 3.0]]
        assert quaternion[0, 0] == pytest.approx(math.cos(0.25))
        assert quaternion[0, 3] == pytest.approx(math.sin(0.25))
        assert linear.tolist() == [[0.0, 0.0, 0.0]]
        assert angular.tolist() == [[0.0, 0.0, 0.0]]
        assert env.record()["episode_id"].tolist() == [1]
        assert env.record()["time_in_episode"].tolist() == [0.0]
    finally:
        env.close()


def test_neutral_env_set_root_state_writes_selected_rows() -> None:
    """set_root_state validates and forwards a world-frame root write."""
    env, backend = _build(num_envs=2)
    try:
        linear = torch.zeros(1, 3)
        angular = torch.zeros(1, 3)
        ids = env.set_root_state(
            [1],
            name=ARTICULATION,
            pos_w=torch.tensor([[4.0, 5.0, 6.0]]),
            quat_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            lin_vel_w=linear,
            ang_vel_w=angular,
        )
        assert ids.tolist() == [1]
        position, quaternion, _, _ = backend.read_root_state([1], ARTICULATION)
        assert position.tolist() == [[4.0, 5.0, 6.0]]
        assert quaternion.tolist() == [[1.0, 0.0, 0.0, 0.0]]
        untouched, _, _, _ = backend.read_root_state([0], ARTICULATION)
        assert untouched.tolist() == [[1.0, 2.0, 3.0]]
    finally:
        env.close()


def test_neutral_env_set_joint_state_writes_selected_rows() -> None:
    """set_joint_state validates and forwards an absolute joint write."""
    env, backend = _build(num_envs=2)
    try:
        ids = env.set_joint_state(
            [1],
            articulation=ARTICULATION,
            joint_names=JOINT_NAMES,
            position=torch.tensor([[0.5, -0.25]]),
        )
        assert ids.tolist() == [1]
        position, velocity = backend.read_articulation_joint_state([1], ARTICULATION)
        assert position.tolist() == [[0.5, -0.25]]
        assert velocity.tolist() == [[0.0, 0.0]]
    finally:
        env.close()


def test_neutral_env_settle_clears_stale_derived_state() -> None:
    """settle forwards through the backend on_reset primitive."""
    env, backend = _build()
    try:
        env.set_joint_state(
            None,
            articulation=ARTICULATION,
            joint_names=JOINT_NAMES,
            position=torch.zeros(1, 2),
        )
        assert backend.has_stale_state(None) is True
        ids = env.settle(None)
        assert ids.tolist() == [0]
        assert backend.has_stale_state(None) is False
    finally:
        env.close()


def test_neutral_env_close_is_idempotent_and_blocks_verbs() -> None:
    """Closing twice is safe; later lifecycle verbs fail as closed."""
    env, _ = _build()
    env.close()
    env.close()
    with pytest.raises(RuntimeError, match="NeutralEnv is closed"):
        env.settle(None)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"decimation": True}, TypeError),
        ({"decimation": 0}, ValueError),
        (
            {"observations": ObservationConfig(robot=(ARTICULATION,), contact=("feet",))},
            NotImplementedError,
        ),
        ({"observations": ObservationConfig(robot=("other",))}, NotImplementedError),
        ({"controls": [_control(drive="velocity", target="velocity")]}, NotImplementedError),
        ({"pd_gains": {}}, ValueError),
    ],
)
def test_neutral_env_rejects_unsupported_construction(kwargs, error) -> None:
    """Unsupported requests fail fast at construction with a typed error."""
    with pytest.raises(error):
        _build(**kwargs)


def test_neutral_env_rejects_multiple_articulations() -> None:
    """N1 rejects multi-articulation scenes explicitly."""
    second = ArticulationRuntime(name="other", root="free", joint_names=JOINT_NAMES, q0=(0.0, 0.0))
    with pytest.raises(NotImplementedError, match="exactly one articulation"):
        _build(articulations={ARTICULATION: _articulation(), "other": second})


def test_neutral_env_requires_state_write_capability() -> None:
    """Reset and state writes are mandatory, so a backend without them fails."""
    with pytest.raises(NotImplementedError, match="state_write"):
        _build(capabilities=BackendCapabilities(multi_env=True, soft_torque_control=True))


def test_neutral_env_rejects_non_cpu_device() -> None:
    """The neutral backend contract is CPU numpy."""
    backend = make_backend()
    with pytest.raises(NotImplementedError, match="CPU"):
        NeutralEnv(
            backend,
            articulations={ARTICULATION: _articulation()},
            controls=[_control()],
            observations=ObservationConfig(robot=(ARTICULATION,)),
            decimation=1,
            pd_gains=_pd_gains(),
            device="cuda",
        )


def test_neutral_env_omits_applied_torque_from_the_schema() -> None:
    """The neutral schema never publishes a fabricated applied torque."""
    env, _ = _build()
    try:
        assert f"articulation/{ARTICULATION}/applied_torque" not in env.obs.schema
    finally:
        env.close()
