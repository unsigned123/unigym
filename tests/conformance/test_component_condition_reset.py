"""Condition and reset components agree on multi-env due selection over a fake."""

from __future__ import annotations

import numpy as np
import torch

from unigym.components.base import ComponentPhase, RunnerContext
from unigym.components.condition import ConditionComponent
from unigym.components.output import RUNTIME_RECORD_PREFIX
from unigym.components.reset import ResetComponent
from unigym.runtime.controllers import ArticulationRuntime
from unigym.runner.sync import ComponentRunner
from unigym.terminations import FallTermination, TerminationGroup

from tests._support.fakes.backend_contract import (
    ARTICULATION_NAME,
    JOINT_NAMES,
    FakeSceneBackend,
)

_HEIGHT = f"{RUNTIME_RECORD_PREFIX}articulation/{ARTICULATION_NAME}/base_pos_w"
_GRAVITY = f"{RUNTIME_RECORD_PREFIX}articulation/{ARTICULATION_NAME}/gravity_b"


class _RecordProbe:
    """Publish a fixed record before the condition component evaluates it."""

    name = "record-probe"
    phase: ComponentPhase = "after_step"
    priority = 600

    def __init__(self, heights: torch.Tensor) -> None:
        self._heights = heights

    def on_tick(self, ctx: RunnerContext) -> None:
        publisher = ctx.value_store.publisher("observation")
        publisher.publish(_HEIGHT, self._heights)
        publisher.publish(
            _GRAVITY,
            torch.tensor([[0.0, 0.0, -1.0]] * self._heights.shape[0], dtype=torch.float32),
        )

    def after_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


def _articulation() -> ArticulationRuntime:
    return ArticulationRuntime(
        name=ARTICULATION_NAME,
        root="free",
        joint_names=JOINT_NAMES,
        q0=torch.tensor([0.25, -0.25], dtype=torch.float32),
        spawn={"pos": (0.0, 0.0, 1.0), "yaw": 0.0},
    )


def test_component_condition_due_resets_exactly_the_multi_env_selection() -> None:
    """The runner resets only the condition-selected rows through ResetComponent."""
    backend = FakeSceneBackend(num_envs=3)
    heights = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.05], [0.0, 0.0, 1.0]], dtype=torch.float32
    )
    conditions = ConditionComponent(
        term_group=TerminationGroup(
            [FallTermination({"articulation": ARTICULATION_NAME}, name="fall")]
        ),
        articulations={ARTICULATION_NAME: _articulation()},
        controls=(),
        reset_on_termination=True,
        num_envs=3,
    )
    runner = ComponentRunner(
        backend,
        [
            _RecordProbe(heights),
            conditions,
            ResetComponent(articulations={ARTICULATION_NAME: _articulation()}),
        ],
        total_steps=1,
    )

    result = runner.tick()

    assert result.reset_env_ids == (1,)
    positions, _, _, _ = backend.read_root_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(positions[1], [0.0, 0.0, 1.0])
    q, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(q[1], [0.25, -0.25])
    assert runner.ticks_done == 1
