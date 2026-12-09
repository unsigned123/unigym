"""Manual external-driver example: step a tiny MJCF with named actions.

Run the packaged quickstart directly::

    python -m unigym.examples.manual_driver

No robot pack, policy adapter or task pack is involved.  The caller owns the
clock and supplies ``Sequence[NamedAction]`` through ``ExternalRunner.step``.
The engine path is the neutral MuJoCo backend.
"""

from __future__ import annotations

from pathlib import Path

import torch

from unigym.assets.asset_ref import AssetRef
from unigym.backends.compose import build_backend
from unigym.components.observation import BackendObservationComponent
from unigym.observation import ObservationConfig, build_observation_schema
from unigym.run._build.components import build_external_pipeline
from unigym.runtime.actions import NamedAction
from unigym.runtime.controllers import ControlRuntime
from unigym.runner import ExternalRunner
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

MJCF = Path(__file__).resolve().parent / "tiny_arm.xml"
KP = 40.0
KD = 2.0


def make_runner() -> ExternalRunner:
    """Build the tiny free-base arm and its caller-driven runner."""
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
    built = build_backend(
        scene=Scene(name="empty"),
        articulations=(articulation,),
        profiles={},
        sim_dt=0.005,
        num_envs=1,
    )
    observations = ObservationConfig(robot=("tiny",))
    schema = build_observation_schema(
        observations,
        full_joint_names={"tiny": ("hinge",)},
        policy_joint_names={"tiny": ("hinge",)},
    )
    observation = BackendObservationComponent(
        observations=observations,
        schema=schema,
        num_envs=1,
        device="cpu",
    )
    components, action = build_external_pipeline(
        articulations=built.articulations,
        controls=(control,),
        action_groups=(),
        observation_component=observation,
        decimation=4,
        pd_gains={("tiny", "hinge"): (KP, KD)},
    )
    return ExternalRunner(built.backend, components, action_component=action)


def main() -> None:
    """Drive five ticks with caller-supplied position targets."""
    runner = make_runner()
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
        runner.close()


if __name__ == "__main__":
    main()
