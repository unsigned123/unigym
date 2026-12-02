"""The packaged manual-driver example builds and steps the neutral env."""

from __future__ import annotations

import torch

from unigym.examples.manual_driver import make_env
from unigym.runner import ExternalRunner
from unigym.runtime.actions import NamedAction


def test_manual_driver_steps_five_ticks() -> None:
    env = make_env()
    runner = ExternalRunner(env)
    try:
        for step in range(5):
            action = NamedAction(
                articulation="tiny",
                values=torch.tensor([[0.1 * (step + 1)]], dtype=torch.float32),
                joint_names=("hinge",),
                kind="position",
            )
            result = runner.step((action,))
            assert result.t == step
        assert tuple(env.obs.robot("tiny").joint_pos.shape) == (1, 1)
    finally:
        env.close()
