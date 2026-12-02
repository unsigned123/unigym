"""Manual external-driver example: step a tiny MJCF with named actions.

Run the packaged quickstart directly::

    python -m unigym.examples.manual_driver

No robot pack, policy adapter or task pack is involved.  The manual adapter
deliberately has no ``act`` forward; the caller owns the clock and supplies
``Sequence[NamedAction]`` through ``ExternalRunner.step``.  The engine path is
the N1 neutral MuJoCo adapter.
"""

from __future__ import annotations

from pathlib import Path

import torch

from unigym.assets.asset_ref import AssetRef
from unigym.env.backends import build_neutral_env
from unigym.env.obs import ObservationConfig
from unigym.runtime.actions import NamedAction
from unigym.runtime.controllers import ControlRuntime
from unigym.runner import ExternalRunner
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

MJCF = Path(__file__).resolve().parent / "tiny_arm.xml"
KP = 40.0
KD = 2.0


def make_env():
    """Build the tiny free-base arm and its single position-PD control."""
    articulation = ArticulationConfig(
        name="tiny",
        model=AssetRef(mjcf=str(MJCF)),
        root="free",
        spawn={"pos": [0.0, 0.0, 0.8]},
    )
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation="tiny",
        joint_names=("hinge",),
        q0=torch.tensor([0.0]),
        drive="position_pd",
        target="position",
        required=True,
        role="body",
    )
    return build_neutral_env(
        scene=Scene(name="empty"),
        articulations=(articulation,),
        profiles={},
        controls=(control,),
        observations=ObservationConfig(robot=("tiny",)),
        decimation=4,
        sim_dt=0.005,
        num_envs=1,
        pd_gains={("tiny", "hinge"): (KP, KD)},
    )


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
    finally:
        env.close()


if __name__ == "__main__":
    main()
