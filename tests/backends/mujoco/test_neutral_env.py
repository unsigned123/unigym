"""Real MuJoCo composition of ``NeutralEnv`` over ``MujocoBackend``."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from unigym.runtime.actions import NamedAction

ARTICULATION = "tiny"
JOINTS = ("shoulder", "prism", "roll")
FIXTURE = Path(__file__).parent / "fixtures" / "tiny_backend.xml"


def _action(
    values: list[list[float]],
    joints: tuple[str, ...],
    *,
    kind: str = "position",
) -> NamedAction:
    return NamedAction(
        ARTICULATION,
        torch.tensor(values, dtype=torch.float32),
        joints,
        kind,
    )


def test_neutral_env_position_pd_steps_the_real_backend(neutral_env_factory) -> None:
    """Software PD over a real model advances q by the target torque."""
    env = neutral_env_factory(FIXTURE, joints=JOINTS, drive="position_pd", decimation=3)
    step = env.step((_action([[0.2, 0.1, -0.1]], JOINTS),))
    assert step.t == 0
    position = env.obs.robot(ARTICULATION).joint_pos
    assert tuple(position.shape) == (1, len(JOINTS))
    assert bool((position != 0.0).any())
    assert step.record["time_in_episode"].item() == pytest.approx(env.step_dt)


def test_neutral_env_native_torque_steps_the_real_backend(neutral_env_factory) -> None:
    """A torque control writes the native motor target and integrates it."""
    env = neutral_env_factory(
        FIXTURE,
        joints=("roll",),
        drive="torque",
        target="torque",
        decimation=2,
    )
    env.step((_action([[3.0]], ("roll",), kind="torque"),))
    position = env.obs.robot(ARTICULATION).joint_pos
    assert tuple(position.shape) == (1, 1)
    assert position.item() != 0.0


def test_neutral_env_native_position_moves_the_real_joint(neutral_env_factory) -> None:
    """A native position servo moves the compiled position actuator."""
    env = neutral_env_factory(
        FIXTURE,
        joints=("shoulder",),
        drive="position_servo",
        decimation=5,
    )
    env.step((_action([[0.3]], ("shoulder",)),))
    position = env.obs.robot(ARTICULATION).joint_pos
    assert position.item() > 0.0


def test_neutral_env_multi_env_steps_independent_rows(neutral_env_factory) -> None:
    """N=2 keeps one backend MjData per env and returns per-env observations."""
    env = neutral_env_factory(
        FIXTURE,
        num_envs=2,
        joints=("shoulder",),
        drive="position_pd",
        decimation=2,
    )
    assert env.num_envs == 2
    assert env.record()["episode_id"].tolist() == [1, 1]
    env.step((_action([[0.2], [-0.2]], ("shoulder",)),))
    position = env.obs.robot(ARTICULATION).joint_pos
    assert tuple(position.shape) == (2, 1)
    assert position[0, 0] > position[1, 0]


def test_neutral_env_applies_sim_dt_before_compile(neutral_env_factory) -> None:
    """The requested sim_dt, not the MJCF default, drives the policy clock."""
    env = neutral_env_factory(FIXTURE, joints=("shoulder",), sim_dt=0.003, decimation=5)
    assert env.step_dt == pytest.approx(0.015)
    step = env.step((_action([[0.0]], ("shoulder",)),))
    assert step.record["time_in_episode"].item() == pytest.approx(0.015)


def test_neutral_env_reset_restores_spawn_and_q0_on_real_backend(
    neutral_env_factory,
) -> None:
    """Reset rewrites the free root and joint state through the backend."""
    env = neutral_env_factory(
        FIXTURE,
        joints=("shoulder",),
        drive="position_pd",
        spawn={"pos": [0.0, 0.0, 0.5]},
    )
    env.step((_action([[0.4]], ("shoulder",)),))
    env.reset_all()
    assert env.record()["episode_id"].tolist() == [2]
    robot = env.obs.robot(ARTICULATION)
    assert robot.base_pos_w.tolist() == [[0.0, 0.0, 0.5]]
    torch.testing.assert_close(robot.joint_pos, torch.tensor([[0.25]]))
    torch.testing.assert_close(robot.joint_pos_rel, torch.zeros(1, 3))


def test_neutral_env_close_is_idempotent_on_real_backend(neutral_env_factory) -> None:
    """Closing the composed env closes the backend exactly once."""
    env = neutral_env_factory(FIXTURE, joints=("shoulder",))
    env.close()
    env.close()
    with pytest.raises(RuntimeError, match="NeutralEnv is closed"):
        env.settle(None)
