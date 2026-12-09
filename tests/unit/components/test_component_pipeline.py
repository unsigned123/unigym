"""Action and observation components share one fake backend and value store."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from unigym.components.action import ControlActionComponent
from unigym.components.base import RunnerContext
from unigym.components.observation import BackendObservationComponent
from unigym.observation import ObservationConfig, build_observation_schema
from unigym.runtime.actions import NamedAction
from unigym.runtime.controllers import ControlRuntime
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests


class _Source:
    """A static action source for the pipeline."""

    def __init__(self, raw: torch.Tensor, actions: Sequence[NamedAction]) -> None:
        self.raw = raw
        self.actions = tuple(actions)

    def act(self, ctx: RunnerContext) -> torch.Tensor | None:
        return self.raw

    def postprocess(
        self,
        raw: torch.Tensor | None,
        ctx: RunnerContext,
    ) -> Sequence[NamedAction]:
        return self.actions

    def on_reset(self, ctx: RunnerContext) -> None:
        return None

    def on_close(self, ctx: RunnerContext) -> None:
        return None


class _CommandSource:
    """A static command source for the pipeline."""

    def __init__(self, command: torch.Tensor) -> None:
        self.command_value = command

    def command(self, ctx: RunnerContext) -> torch.Tensor | None:
        return self.command_value


def _context(backend: FakeSceneBackend, store: ValueStore, tick: int) -> RunnerContext:
    return RunnerContext(
        backend=backend,
        value_store=store,
        action_writer=bound_action_writer(backend),
        control_requests=bound_control_requests(store),
        tick=tick,
        env_ids=tuple(range(backend.settings.num_envs)),
        output_dir=None,
        run_dir=None,
        component_count=2,
    )


def test_action_and_observation_components_exchange_values_through_the_store() -> None:
    """A torque action moves the fake backend and the observation reads it back."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive="torque",
        target="torque",
        role="body",
    )
    raw = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
    action = NamedAction(
        articulation=ARTICULATION_NAME,
        values=raw,
        joint_names=JOINT_NAMES,
        kind="torque",
    )
    action_component = ControlActionComponent(
        controls={(ARTICULATION_NAME, "body"): control},
        source=_Source(raw, (action,)),
    )
    config = ObservationConfig(
        robot=(ARTICULATION_NAME,),
        values=("articulation/arm/joint_pos",),
    )
    schema = build_observation_schema(
        config,
        full_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        policy_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        include_applied_torque=False,
    )
    observation_component = BackendObservationComponent(
        observations=config,
        schema=schema,
        num_envs=1,
        device="cpu",
    )
    ctx = _context(backend, store, tick=0)

    assert action_component.phase == "before_step"
    assert action_component.priority == 0
    assert observation_component.phase == "after_step"
    assert observation_component.priority == 1000

    store.begin_tick(0)
    action_component.on_tick(ctx)
    backend.step(1)
    observation_component.on_tick(ctx)
    store.end_tick()

    expected_q = raw.numpy() * backend.settings.physics_dt
    torch.testing.assert_close(
        store.get("obs/articulation/arm/joint_pos"),
        torch.as_tensor(expected_q, dtype=torch.float32),
    )
    assert torch.equal(store.get("action/raw"), raw)
    np.testing.assert_allclose(
        backend.read_articulation_joint_state(None, ARTICULATION_NAME)[0],
        raw.numpy().astype(np.float64) * backend.settings.physics_dt,
    )


def test_the_action_component_command_becomes_the_command_observation() -> None:
    """The action component produces action/command for the command observation."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive="torque",
        target="torque",
        role="body",
    )
    raw = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
    command = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    action = NamedAction(
        articulation=ARTICULATION_NAME,
        values=raw,
        joint_names=JOINT_NAMES,
        kind="torque",
    )
    action_component = ControlActionComponent(
        controls={(ARTICULATION_NAME, "body"): control},
        source=_Source(raw, (action,)),
        command_source=_CommandSource(command),
    )
    config = ObservationConfig(
        robot=(ARTICULATION_NAME,),
        command=True,
        values=("command",),
    )
    schema = build_observation_schema(
        config,
        full_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        policy_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        include_applied_torque=False,
    )
    observation_component = BackendObservationComponent(
        observations=config,
        schema=schema,
        num_envs=1,
        device="cpu",
    )
    ctx = _context(backend, store, tick=0)

    store.begin_tick(0)
    action_component.on_tick(ctx)
    backend.step(1)
    observation_component.on_tick(ctx)
    store.end_tick()

    assert torch.equal(store.get("action/command"), command)
    assert torch.equal(store.get("obs/command"), command)
