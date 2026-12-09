"""ConditionComponent evaluates published record values and publishes facts."""

from __future__ import annotations

import torch

from unigym.components.base import RunnerContext
from unigym.components.condition import ConditionComponent
from unigym.components.output import (
    RUNTIME_ALIVE_VALUE,
    RUNTIME_RECORD_PREFIX,
    RUNTIME_TERM_METRICS_VALUE,
)
from unigym.runtime.controllers import ArticulationRuntime
from unigym.terminations import FallTermination, TerminationGroup
from unigym.values import ValueStore

from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests
from tests._support.fakes.backend_contract import (
    ARTICULATION_NAME,
    JOINT_NAMES,
    FakeSceneBackend,
)

_HEIGHT = f"{RUNTIME_RECORD_PREFIX}articulation/{ARTICULATION_NAME}/base_pos_w"
_GRAVITY = f"{RUNTIME_RECORD_PREFIX}articulation/{ARTICULATION_NAME}/gravity_b"


def _articulation() -> ArticulationRuntime:
    return ArticulationRuntime(
        name=ARTICULATION_NAME,
        root="free",
        joint_names=JOINT_NAMES,
        q0=torch.zeros(len(JOINT_NAMES)),
    )


def _publish_record(store: ValueStore, heights: torch.Tensor) -> None:
    publisher = store.publisher("observation")
    publisher.publish(_HEIGHT, heights)
    publisher.publish(
        _GRAVITY,
        torch.tensor([[0.0, 0.0, -1.0]] * heights.shape[0], dtype=torch.float32),
    )


def _context(backend: FakeSceneBackend, store: ValueStore) -> RunnerContext:
    return RunnerContext(
        backend=backend,
        value_store=store,
        action_writer=bound_action_writer(backend),
        control_requests=bound_control_requests(
            store, component="condition", capabilities=frozenset({"terminal"})
        ),
        tick=0,
        env_ids=tuple(range(backend.settings.num_envs)),
        output_dir=None,
        run_dir=None,
        component_count=1,
    )


def test_condition_evaluates_record_envelopes_and_publishes_runtime_facts() -> None:
    """The condition fires from published record values, not an observation handle."""
    backend = FakeSceneBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    heights = torch.tensor([[0.0, 0.0, 0.05], [0.0, 0.0, 1.0]], dtype=torch.float32)
    _publish_record(store, heights)
    component = ConditionComponent(
        term_group=TerminationGroup(
            [FallTermination({"articulation": ARTICULATION_NAME}, name="fall")]
        ),
        articulations={ARTICULATION_NAME: _articulation()},
        controls=(),
        reset_on_termination=True,
        num_envs=2,
    )
    ctx = _context(backend, store)

    store.begin_tick(0)
    component.on_tick(ctx)

    alive = store.latest(RUNTIME_ALIVE_VALUE)
    assert alive is not None
    torch.testing.assert_close(alive.payload, torch.tensor([0.0, 1.0], dtype=torch.float32))
    metrics = store.latest(RUNTIME_TERM_METRICS_VALUE)
    assert metrics is not None
    assert metrics.payload == {"terminated": 0.5, "fallen": 0.5}
    event = store.latest("condition/fall")
    assert event is not None
    assert event.payload == {"env_ids": [0], "tick": 0}
    request = store.latest("runtime/control/terminal/condition")
    assert request is not None
    assert request.payload == {
        "kind": "terminal",
        "requester": "condition",
        "tick": 0,
        "env_ids": [0],
        "reason": None,
    }
    assert backend.step_count == 0
    store.end_tick()


def test_condition_without_reset_policy_still_publishes_condition_events() -> None:
    """A fired condition is a fact even when the runner owns no reset policy."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    _publish_record(store, torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32))
    component = ConditionComponent(
        term_group=TerminationGroup(
            [FallTermination({"articulation": ARTICULATION_NAME}, name="fall")]
        ),
        articulations={ARTICULATION_NAME: _articulation()},
        controls=(),
        reset_on_termination=False,
        num_envs=1,
    )

    store.begin_tick(0)
    component.on_tick(_context(backend, store))

    assert store.latest("condition/fall") is not None
    assert store.latest("runtime/control/terminal/condition") is None
    store.end_tick()


def test_empty_condition_group_publishes_alive_and_no_condition_event() -> None:
    """An empty group never fires but still publishes the default runtime facts."""
    backend = FakeSceneBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    _publish_record(store, torch.ones((2, 3), dtype=torch.float32))
    component = ConditionComponent(
        term_group=TerminationGroup(),
        articulations={ARTICULATION_NAME: _articulation()},
        controls=(),
        reset_on_termination=True,
        num_envs=2,
    )

    store.begin_tick(0)
    component.on_tick(_context(backend, store))

    alive = store.latest(RUNTIME_ALIVE_VALUE)
    assert alive is not None
    torch.testing.assert_close(alive.payload, torch.ones(2, dtype=torch.float32))
    assert store.latest("condition/fall") is None
    assert store.latest("runtime/control/terminal/condition") is None
    store.end_tick()
