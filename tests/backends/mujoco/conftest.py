"""Real MuJoCo backend fixtures over the shared tiny MJCF asset."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from collections.abc import Callable
from pathlib import Path

import pytest

ARTICULATION = "tiny"
CONTROL = "tiny"
JOINT_ORDER = ("elbow", "shoulder")
KP = 20.0
KD = 1.0


def tiny_mjcf_source() -> str:
    """The shared tiny MJCF source (for tests that inject extra bodies)."""
    source = Path(__file__).parents[2] / "_support" / "data" / "tiny_arm.xml"
    return source.read_text(encoding="utf-8")


def build_tiny_env(
    mjcf: Path,
    *,
    num_envs: int = 1,
    spawn: dict | None = None,
    drive: str = "position_pd",
    target: str = "position",
    law: str = "standard_pd",
    gains: dict | None = None,
    parts: tuple[str, ...] | None = None,
    control_joints: tuple[str, ...] = JOINT_ORDER,
    plans: bool = True,
    params: dict | None = None,
    contact_manager=None,
    prop_manager=None,
    asset_plan=None,
    artifact_dir=None,
    adapter=None,
    observations=None,
    sites=None,
    base_body: str | None = "base",
):
    """Construct the real backend from the fixture MJCF (CPU, no managers)."""
    from unigym.actuators import ActuationGroup
    from unigym.actuators.ir import resolve_actuation_groups
    from unigym.adapters.manual import ManualAdapter
    from unigym.env.obs import ObservationConfig
    from unigym.backends.mujoco.env import MujocoEnv
    from unigym.robots.base import BodyBinding, RobotProfile
    from unigym.runtime.actions import OrderedActionGroup, OrderedActionConfig, PolicyBinding
    from unigym.runtime.controllers import build_control_runtimes
    from unigym.scenes.articulation import ArticulationConfig

    profile = RobotProfile(
        name=ARTICULATION,
        joint_sets={"body": JOINT_ORDER},
        default_joint_pos={name: 0.0 for name in JOINT_ORDER},
        assets=None,
        extra_action_sets={},
        base_body=base_body,
        foot_bodies=(),
        body_sets={},
        body_bindings=(
            {} if base_body is None else {"base": BodyBinding("base", {"mjcf": "base"})}
        ),
        sites={} if sites is None else sites,
    )
    actuation = ActuationGroup(
        name="body",
        law=law,
        joints=control_joints,
        gains={"kp": KP, "kd": KD} if gains is None else gains,
        parts=parts,
    )
    articulation = ArticulationConfig(
        name=ARTICULATION,
        spawn={"pos": [0.0, 0.0, 0.8]} if spawn is None else spawn,
        actuation=(actuation,),
        passive_joints=tuple(j for j in JOINT_ORDER if j not in control_joints),
    )
    group = OrderedActionGroup(
        name=CONTROL,
        articulation=ARTICULATION,
        joints=control_joints,
        target=target,
        role="body",
    )
    resolved_plan = resolve_actuation_groups(
        articulation.actuation,
        articulation=ARTICULATION,
        joints=JOINT_ORDER,
        passive_joints=tuple(j for j in JOINT_ORDER if j not in control_joints),
    )
    controls = build_control_runtimes(
        OrderedActionConfig((group,)),
        (PolicyBinding(adapter="manual", groups=((ARTICULATION, CONTROL),)),),
        (articulation,),
        {ARTICULATION: profile},
        {ARTICULATION: resolved_plan},
    )
    actuation_plans = {ARTICULATION: resolved_plan} if plans else None
    return MujocoEnv(
        robot_profile=profile,
        adapter=ManualAdapter() if adapter is None else adapter,
        num_envs=num_envs,
        decimation=4,
        sim_dt=0.005,
        world_base={"mjcf": str(mjcf)},
        backend_params=params or {},
        device="cpu",
        articulations=(articulation,),
        controls=controls,
        profiles={ARTICULATION: profile},
        actuation_plans=actuation_plans,
        contact_manager=contact_manager,
        prop_manager=prop_manager,
        asset_plan=asset_plan,
        artifact_dir=artifact_dir,
        observations=(
            observations
            if observations is not None
            else ObservationConfig(robot=(ARTICULATION,), command=True, prev_action=True)
        ),
    )


@pytest.fixture
def tiny_env_factory(tiny_mjcf: Path) -> Callable[..., object]:
    """Build real backends and close every one of them at teardown."""
    created = []

    def make(
        num_envs: int = 1,
        *,
        spawn: dict | None = None,
        drive: str = "position_pd",
        target: str = "position",
        law: str = "standard_pd",
        gains: dict | None = None,
        parts: tuple[str, ...] | None = None,
        control_joints: tuple[str, ...] = JOINT_ORDER,
        plans: bool = True,
        params: dict | None = None,
        mjcf: Path | None = None,
        contact_manager=None,
        prop_manager=None,
        asset_plan=None,
        artifact_dir=None,
        adapter=None,
        observations=None,
        sites=None,
        base_body: str | None = "base",
    ):
        env = build_tiny_env(
            tiny_mjcf if mjcf is None else mjcf,
            num_envs=num_envs,
            spawn=spawn,
            drive=drive,
            target=target,
            law=law,
            gains=gains,
            parts=parts,
            control_joints=control_joints,
            plans=plans,
            params=params,
            contact_manager=contact_manager,
            prop_manager=prop_manager,
            asset_plan=asset_plan,
            artifact_dir=artifact_dir,
            adapter=adapter,
            observations=observations,
            sites=sites,
            base_body=base_body,
        )
        created.append(env)
        return env

    yield make

    for env in created:
        env.close()


@pytest.fixture
def tiny_env(tiny_env_factory: Callable[..., object]):
    """One single-env real MuJoCo backend over the shared tiny MJCF."""
    return tiny_env_factory()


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
