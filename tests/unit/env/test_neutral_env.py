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
from unigym.backend_contract import BackendCapabilities, InvalidBackendRequest
from unigym.env.neutral import NeutralEnv
from unigym.env.obs import ObservationConfig, ObsConfigError
from unigym.runtime.actions import NamedAction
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


def _action(
    values: list[list[float]],
    joint_names: tuple[str, ...] = JOINT_NAMES,
    kind: str = "position",
) -> NamedAction:
    return NamedAction(
        ARTICULATION,
        torch.tensor(values, dtype=torch.float32),
        joint_names,
        kind,
    )


def test_neutral_env_step_routes_joints_by_name_not_entry_order() -> None:
    """A permuted entry order still scatters each column to its own joint."""
    straight, backend_a = _build(decimation=2)
    reversed_env, backend_b = _build(decimation=2)
    try:
        straight.step((_action([[0.1, 0.2]]),))
        reversed_env.step((_action([[0.2, 0.1]], ("elbow", "shoulder")),))
        q_a, _ = backend_a.read_articulation_joint_state(None, ARTICULATION)
        q_b, _ = backend_b.read_articulation_joint_state(None, ARTICULATION)
        assert q_a.tolist() == q_b.tolist()
        assert q_a[0, 0] > 0.0
        assert q_a[0, 1] > 0.0
    finally:
        straight.close()
        reversed_env.close()


def test_neutral_env_position_pd_recomputes_every_substep() -> None:
    """Software PD advances one engine substep per decimation step."""
    env, backend = _build(decimation=3)
    try:
        step = env.step((_action([[1.0, 1.0]]),))
        assert backend.step_count == 3
        position, _ = backend.read_articulation_joint_state(None, ARTICULATION)
        assert bool((position > 0.0).all())
        assert step.should_reset is False
        assert step.reset_env_ids.numel() == 0
    finally:
        env.close()


def test_neutral_env_native_position_target_advances_one_decimation_call() -> None:
    """A native position drive lowers to one target write plus one step batch."""
    caps = BackendCapabilities(
        multi_env=True,
        state_write=True,
        native_position_control=True,
        soft_torque_control=True,
    )
    env, backend = _build(
        controls=[_control(drive="position_servo")],
        capabilities=caps,
        decimation=4,
    )
    try:
        env.step((_action([[0.5, -0.5]]),))
        assert backend.step_count == 4
        assert env.capabilities.native_position_control is True
        assert env.capabilities.soft_torque_control is False
    finally:
        env.close()


def test_neutral_env_native_torque_target_integrates_each_substep() -> None:
    """A native torque drive writes a torque target and steps the batch."""
    caps = BackendCapabilities(
        multi_env=True,
        state_write=True,
        native_torque_control=True,
        soft_torque_control=True,
    )
    env, backend = _build(
        controls=[_control(drive="torque", target="torque")],
        capabilities=caps,
        decimation=2,
    )
    try:
        env.step(
            (
                _action(
                    [[2.0, -2.0]],
                    kind="torque",
                ),
            )
        )
        assert backend.step_count == 2
        position, _ = backend.read_articulation_joint_state(None, ARTICULATION)
        assert bool((position != 0.0).all())
    finally:
        env.close()


def test_neutral_env_step_advances_time_and_tick_once_per_policy_tick() -> None:
    """time_in_episode advances by step_dt once, not once per substep."""
    env, _ = _build(decimation=3)
    try:
        first = env.step((_action([[0.0, 0.0]]),))
        second = env.step((_action([[0.0, 0.0]]),))
        assert first.t == 0
        assert second.t == 1
        assert first.record["time_in_episode"].tolist() == pytest.approx([env.step_dt])
        assert second.record["time_in_episode"].tolist() == pytest.approx([2 * env.step_dt])
    finally:
        env.close()


def test_neutral_env_step_is_not_reentrant() -> None:
    """A control call that re-enters step fails instead of corrupting state."""
    holder: list[NeutralEnv] = []

    def reenter() -> None:
        holder[0].step((_action([[0.0, 0.0]]),))

    backend = make_backend(step_hook=reenter)
    env = NeutralEnv(
        backend,
        articulations={ARTICULATION: _articulation()},
        controls=[_control()],
        observations=ObservationConfig(robot=(ARTICULATION,)),
        decimation=2,
        pd_gains=_pd_gains(),
    )
    holder.append(env)
    try:
        with pytest.raises(RuntimeError, match="re-entrant"):
            env.step((_action([[0.0, 0.0]]),))
    finally:
        env.close()


@pytest.mark.parametrize(
    ("action", "error"),
    [
        (_action([[0.1]], ("shoulder",)), ValueError),
        (_action([[0.1, 0.2]], ("shoulder", "wrist")), ValueError),
        (
            NamedAction(
                ARTICULATION,
                torch.zeros(1, 2),
                JOINT_NAMES,
                "torque",
            ),
            ValueError,
        ),
    ],
)
def test_neutral_env_step_rejects_invalid_actions(action, error) -> None:
    """Routing rejects missing, unknown and kind-mismatched action columns."""
    env, _ = _build()
    try:
        with pytest.raises(error):
            env.step((action,))
    finally:
        env.close()


def test_neutral_env_publishes_joint_and_base_leaves() -> None:
    """Observation leaves project the backend joint/root reads as float32."""
    env, _ = _build()
    try:
        env.set_joint_state(
            None,
            articulation=ARTICULATION,
            joint_names=JOINT_NAMES,
            position=torch.tensor([[0.5, -0.25]]),
        )
        env.set_root_state(
            None,
            name=ARTICULATION,
            pos_w=torch.tensor([[4.0, 5.0, 6.0]]),
            quat_wxyz=torch.tensor([[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]]),
            lin_vel_w=torch.tensor([[1.0, 0.0, 0.0]]),
            ang_vel_w=torch.tensor([[0.0, 0.0, 2.0]]),
        )
        env.settle(None)

        robot = env.obs.robot(ARTICULATION)
        torch.testing.assert_close(robot.joint_pos, torch.tensor([[0.5, -0.25]]))
        torch.testing.assert_close(robot.joint_pos_rel, torch.tensor([[0.5, -0.25]]))
        assert robot.joint_vel.tolist() == [[0.0, 0.0]]
        assert robot.joint_vel_full.tolist() == [[0.0, 0.0]]
        assert robot.base_pos_w.tolist() == [[4.0, 5.0, 6.0]]
        assert robot.base_quat_w.dtype == torch.float32
        torch.testing.assert_close(robot.base_lin_vel_b, torch.tensor([[0.0, -1.0, 0.0]]))
        torch.testing.assert_close(robot.base_ang_vel_b, torch.tensor([[0.0, 0.0, 2.0]]))
        torch.testing.assert_close(robot.gravity_b, torch.tensor([[0.0, 0.0, -1.0]]))
        yaw = env.obs.snapshot().value(f"articulation/{ARTICULATION}/base_yaw")
        torch.testing.assert_close(yaw, torch.tensor([[math.pi / 2]]), atol=1e-6, rtol=0)
    finally:
        env.close()


def test_neutral_env_record_contains_only_recorded_schema_keys() -> None:
    """The record carries canonical leaves and bookkeeping, not derived leaves."""
    env, _ = _build()
    try:
        record = env.record()
        assert set(record) == {
            f"articulation/{ARTICULATION}/joint_pos",
            f"articulation/{ARTICULATION}/joint_vel",
            f"articulation/{ARTICULATION}/gravity_b",
            f"articulation/{ARTICULATION}/base_pos_w",
            f"articulation/{ARTICULATION}/base_quat_w",
            f"articulation/{ARTICULATION}/base_lin_vel_w",
            f"articulation/{ARTICULATION}/base_ang_vel_w",
            f"articulation/{ARTICULATION}/base_lin_vel_b",
            f"articulation/{ARTICULATION}/base_ang_vel_b",
            "time_in_episode",
            "episode_id",
        }
        assert f"articulation/{ARTICULATION}/joint_pos_rel" not in record
        assert f"articulation/{ARTICULATION}/joint_vel_full" not in record
        assert f"articulation/{ARTICULATION}/base_yaw" not in record
        assert all(isinstance(value, torch.Tensor) for value in record.values())
    finally:
        env.close()


def test_neutral_env_step_publishes_command_and_previous_action() -> None:
    """Declared runner-owned slots receive the step's cmd and raw_action."""
    observations = ObservationConfig(robot=(ARTICULATION,), command=True, prev_action=True)
    env, _ = _build(observations=observations)
    try:
        cmd = torch.tensor([[0.25, -0.5]])
        raw = torch.tensor([[0.75]])
        step = env.step((_action([[0.0, 0.0]]),), raw_action=raw, cmd=cmd)
        assert torch.equal(step.obs.command.value, cmd)
        assert torch.equal(step.obs.prev_action.value, raw)
        assert torch.equal(env.obs.command.value, cmd)
    finally:
        env.close()


def test_neutral_env_rejects_explicit_applied_torque_selection() -> None:
    """The omitted torque leaf fails honestly when selected."""
    with pytest.raises(ObsConfigError, match="applied_torque"):
        _build(
            observations=ObservationConfig(
                robot=(ARTICULATION,),
                values=(f"articulation/{ARTICULATION}/applied_torque",),
            )
        )


def test_neutral_env_reset_subset_preserves_order_and_leaves_others() -> None:
    """A subset reset resets only the selected rows and preserves input order."""
    env, backend = _build(num_envs=3, decimation=2)
    try:
        env.step((_action([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),))
        env.set_root_state(
            [1],
            name=ARTICULATION,
            pos_w=torch.tensor([[9.0, 9.0, 9.0]]),
            quat_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            lin_vel_w=torch.zeros(1, 3),
            ang_vel_w=torch.zeros(1, 3),
        )
        ids = env.reset_envs([2, 0])
        assert ids.tolist() == [2, 0]
        record = env.record()
        assert record["episode_id"].tolist() == [2, 1, 2]
        assert record["time_in_episode"].tolist() == pytest.approx([0.0, env.step_dt, 0.0])
        position, _, _, _ = backend.read_root_state([1], ARTICULATION)
        assert position.tolist() == [[9.0, 9.0, 9.0]]
        position, _, _, _ = backend.read_root_state([0], ARTICULATION)
        assert position.tolist() == [[1.0, 2.0, 3.0]]
    finally:
        env.close()


def test_neutral_env_reset_subset_rewrites_root_and_joint_state() -> None:
    """A selected row returns to the declared root spawn and q0."""
    env, backend = _build(num_envs=2)
    try:
        env.set_joint_state(
            [1],
            articulation=ARTICULATION,
            joint_names=JOINT_NAMES,
            position=torch.tensor([[0.7, -0.7]]),
        )
        env.set_root_state(
            [1],
            name=ARTICULATION,
            pos_w=torch.tensor([[8.0, 8.0, 8.0]]),
            quat_wxyz=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            lin_vel_w=torch.zeros(1, 3),
            ang_vel_w=torch.zeros(1, 3),
        )
        env.reset_envs([1])
        position, quaternion, _, _ = backend.read_root_state([1], ARTICULATION)
        assert position.tolist() == [[1.0, 2.0, 3.0]]
        assert quaternion[0, 3] == pytest.approx(math.sin(0.25))
        joints, velocity = backend.read_articulation_joint_state([1], ARTICULATION)
        assert joints.tolist() == [[0.0, 0.0]]
        assert velocity.tolist() == [[0.0, 0.0]]
        assert backend.has_stale_state([1]) is False
        robot = env.obs.robot(ARTICULATION)
        assert robot.joint_pos.tolist() == [[0.0, 0.0], [0.0, 0.0]]
    finally:
        env.close()


def test_neutral_env_reset_all_increments_every_episode() -> None:
    """reset_all resets every row and increments each episode id once."""
    env, _ = _build(num_envs=2)
    try:
        assert env.record()["episode_id"].tolist() == [1, 1]
        ids = env.reset_all()
        assert ids.tolist() == [0, 1]
        assert env.record()["episode_id"].tolist() == [2, 2]
    finally:
        env.close()


def test_neutral_env_empty_reset_is_a_noop() -> None:
    """An empty selection returns an empty int64 tensor without state changes."""
    env, _ = _build()
    try:
        ids = env.reset_envs([])
        assert ids.dtype == torch.int64
        assert ids.numel() == 0
        assert env.record()["episode_id"].tolist() == [1]
    finally:
        env.close()


def test_neutral_env_reset_rejects_duplicate_ids() -> None:
    """Duplicate ids are a contract error, unlike the legacy repeated write."""
    env, _ = _build(num_envs=2)
    try:
        with pytest.raises(InvalidBackendRequest):
            env.reset_envs([0, 0])
    finally:
        env.close()


def test_neutral_env_reset_consumes_no_torch_rng() -> None:
    """Reset is deterministic and never touches global torch RNG."""
    env, _ = _build()
    try:
        torch.manual_seed(1234)
        before = torch.random.get_rng_state().clone()
        env.reset_all()
        assert torch.equal(torch.random.get_rng_state(), before)
    finally:
        env.close()


def test_neutral_env_settle_subset_only_forwards_selected_ids() -> None:
    """settle calls on_reset for the selected rows only."""
    env, backend = _build(num_envs=2)
    try:
        for row in (0, 1):
            env.set_joint_state(
                [row],
                articulation=ARTICULATION,
                joint_names=JOINT_NAMES,
                position=torch.zeros(1, 2),
            )
        assert backend.has_stale_state([0, 1]) is True
        ids = env.settle([1])
        assert ids.tolist() == [1]
        assert backend.has_stale_state([0]) is True
        assert backend.has_stale_state([1]) is False
    finally:
        env.close()
