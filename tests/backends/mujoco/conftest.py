"""Real MuJoCo backend fixtures over the shared tiny MJCF asset."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import pytest

ARTICULATION = "tiny"
CONTROL = "tiny"
JOINT_ORDER = ("elbow", "shoulder")
KP = 20.0
KD = 1.0


@pytest.fixture
def neutral_env_factory():
    """Build ``NeutralEnv`` over a real tiny ``MujocoBackend`` and close it."""
    from unigym.assets.asset_ref import AssetRef
    from unigym.env.backends import build_neutral_env
    from unigym.env.obs import ObservationConfig
    from unigym.runtime.controllers import ControlRuntime
    from unigym.scenes.articulation import ArticulationConfig
    from unigym.scenes.scene_ir import Scene

    created = []

    def make(
        mjcf: Path,
        *,
        num_envs: int = 1,
        joints: tuple[str, ...] = JOINT_ORDER,
        drive: str = "position_pd",
        target: str = "position",
        spawn: dict | None = None,
        sim_dt: float = 0.003,
        decimation: int = 4,
        pd_gains: dict[tuple[str, str], tuple[float, float]] | None = None,
        observations=None,
    ):
        config = ArticulationConfig(
            name=ARTICULATION,
            model=AssetRef(mjcf=str(mjcf)),
            root="free",
            spawn={"pos": [0.0, 0.0, 0.5]} if spawn is None else spawn,
        )
        control = ControlRuntime(
            name=CONTROL,
            adapter="manual",
            articulation=ARTICULATION,
            joint_names=joints,
            q0=tuple(0.0 for _ in joints),
            drive=drive,
            target=target,
            required=True,
            role="body",
        )
        gains = (
            {(ARTICULATION, joint): (KP, KD) for joint in joints} if pd_gains is None else pd_gains
        )
        env = build_neutral_env(
            scene=Scene(name="neutral"),
            articulations=(config,),
            profiles={},
            controls=(control,),
            observations=(
                ObservationConfig(robot=(ARTICULATION,)) if observations is None else observations
            ),
            decimation=decimation,
            sim_dt=sim_dt,
            num_envs=num_envs,
            pd_gains=gains,
        )
        created.append(env)
        return env

    yield make

    for env in created:
        env.close()
