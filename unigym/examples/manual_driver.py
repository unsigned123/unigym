"""Manual external-driver example: step a tiny MJCF with named actions.

Run the packaged quickstart directly::

    python -m unigym.examples.manual_driver

No robot asset, policy adapter, or task pack is involved.  The manual
adapter deliberately has no ``act`` forward; the caller owns the clock and
supplies ``Sequence[NamedAction]`` through ``ExternalRunner.step``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from unigym.actuators import ActuationGroup
from unigym.actuators.ir import resolve_actuation_groups
from unigym.adapters.manual import ManualAdapter
from unigym.env.obs import ObservationConfig
from unigym.backends.mujoco.env import MujocoEnv
from unigym.robots.base import BodyBinding, CanonicalBodyId, RobotProfile
from unigym.runner import ExternalRunner
from unigym.runtime.actions import (
    NamedAction,
    OrderedActionGroup,
    OrderedActionConfig,
    PolicyBinding,
)
from unigym.runtime.controllers import build_control_runtimes
from unigym.scenes.articulation import ArticulationConfig

MJCF = Path(__file__).resolve().parent / "tiny_arm.xml"


def make_env():
    """Build the tiny free-base arm and its manual control group."""
    profile = RobotProfile(
        name="tiny",
        joint_sets={"body": ("hinge",)},
        default_joint_pos={"hinge": 0.0},
        assets=None,
        extra_action_sets={},
        base_body=CanonicalBodyId("base"),
        foot_bodies=(),
        body_sets={},
        body_bindings={
            CanonicalBodyId("base"): BodyBinding(CanonicalBodyId("base"), {"mjcf": "base"})
        },
    )
    actuation = ActuationGroup(
        name="body",
        law="standard_pd",
        joints=("hinge",),
        gains={"kp": 40.0, "kd": 2.0},
    )
    articulation = ArticulationConfig(
        name="tiny",
        spawn={"pos": [0.0, 0.0, 0.8]},
        actuation=(actuation,),
    )
    actuation_plans = {
        "tiny": resolve_actuation_groups(
            articulation.actuation,
            articulation="tiny",
            joints=("hinge",),
        )
    }
    group = OrderedActionGroup(
        name="tiny",
        articulation="tiny",
        joints=("hinge",),
        target="position",
        role="body",
    )
    controls = build_control_runtimes(
        OrderedActionConfig((group,)),
        (PolicyBinding(adapter="manual", groups=(("tiny", "tiny"),)),),
        (articulation,),
        {"tiny": profile},
        actuation_plans,
    )
    env = MujocoEnv(
        robot_profile=profile,
        adapter=ManualAdapter(),
        num_envs=1,
        decimation=4,
        sim_dt=0.005,
        world_base={"mjcf": str(MJCF)},
        backend_params={},
        device="cpu",
        articulations=(articulation,),
        controls=controls,
        profiles={"tiny": profile},
        actuation_plans=actuation_plans,
        observations=ObservationConfig(robot=("tiny",)),
    )
    setattr(env, "adapter_joint_targets", {"manual": {("tiny", "hinge"): "position"}})
    return env


def main() -> None:
    """Drive five ticks with caller-supplied position targets."""
    env = make_env()
    runner = ExternalRunner(env)
    try:
        for step in range(5):
            target = 0.1 * (step + 1)
            action = NamedAction(
                articulation="tiny",
                values=torch.tensor([[target]], dtype=torch.float32),
                joint_names=("hinge",),
                kind="position",
            )
            result = runner.step((action,))
            print(f"t={result.t} target={target}")
        print("final hinge qpos:", float(env.mj_data.qpos[-1]))
    finally:
        env.close()


if __name__ == "__main__":
    main()
