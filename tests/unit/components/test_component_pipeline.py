"""Adapter action and observation components share one fake backend and store."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from unigym.adapters.base import Adapter
from unigym.components.adapter import AdapterComponent
from unigym.components.base import RunnerContext
from unigym.components.condition import ConditionFrameSource
from unigym.components.observation import BackendObservationComponent
from unigym.observation import ObservationConfig, build_observation_schema
from unigym.run._build.components import SamplerCommandComponent, _AdapterCommandState
from unigym.runtime.actions import NamedAction
from unigym.runtime.controllers import ControlRuntime
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests


class _StaticAdapter(Adapter):
    """A static adapter that returns one scripted action every tick."""

    def __init__(self, raw: torch.Tensor, actions: Sequence[NamedAction]) -> None:
        self.raw = raw
        self.actions = tuple(actions)
        self.last_command: torch.Tensor | None = None

    @property
    def obs_dim(self) -> int:
        return self.raw.shape[-1]

    @property
    def control_dt(self) -> float:
        return 0.01

    def compute_obs(self, obs, env) -> torch.Tensor:
        del obs, env
        return self.raw

    def act(self, obs: torch.Tensor | None) -> torch.Tensor:
        del obs
        return self.raw

    def postprocess_action(self, raw: torch.Tensor) -> Sequence[NamedAction]:
        del raw
        return self.actions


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


def _control() -> ControlRuntime:
    return ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive="torque",
        target="torque",
        role="body",
    )


def test_action_and_observation_components_exchange_values_through_the_store() -> None:
    """A torque action moves the fake backend and the observation reads it back."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
    action = NamedAction(
        articulation=ARTICULATION_NAME,
        values=raw,
        joint_names=JOINT_NAMES,
        kind="torque",
    )
    action_component = AdapterComponent(
        adapter=_StaticAdapter(raw, (action,)),
        controls={(ARTICULATION_NAME, "body"): _control()},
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


def test_the_adapter_command_component_still_publishes_action_command() -> None:
    """The after-step adapter command owner keeps the action/command value."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    command = torch.tensor([[1.0, -1.0]], dtype=torch.float32)
    adapter = _StaticAdapter(
        torch.zeros(1, len(JOINT_NAMES)),
        (
            NamedAction(
                articulation=ARTICULATION_NAME,
                values=torch.zeros(1, len(JOINT_NAMES)),
                joint_names=JOINT_NAMES,
                kind="torque",
            ),
        ),
    )
    adapter.last_command = command
    component = SamplerCommandComponent(source=_AdapterCommandState(adapter))
    ctx = _context(backend, store, tick=0)

    store.begin_tick(0)
    component.on_tick(ctx)
    store.end_tick()

    assert torch.equal(store.get("action/command"), command)


def test_the_action_component_satisfies_the_condition_frame_source() -> None:
    """The action component exposes the frame the condition component consumes."""
    adapter = _StaticAdapter(torch.zeros(1, len(JOINT_NAMES)), ())
    action_component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )

    assert isinstance(action_component, ConditionFrameSource)
    assert action_component.obs_frame is None
