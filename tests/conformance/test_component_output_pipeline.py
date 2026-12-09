"""Action, observation and collect output components agree on one fake backend."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import torch

from unigym.adapters.base import Adapter
from unigym.components.adapter import AdapterComponent
from unigym.components.base import RunnerContext
from unigym.components.observation import BackendObservationComponent
from unigym.components.output import (
    ACTION_COMMAND_VALUE,
    ACTION_GROUP_PREFIX,
    ACTION_RAW_VALUE,
    CollectOutputComponent,
)
from unigym.observation import ObservationConfig, build_observation_schema
from unigym.io.writer import ShardWriter
from unigym.logger import DataCollectLogger
from unigym.runtime.actions import NamedAction, OrderedActionGroup
from unigym.runtime.controllers import ControlRuntime, ResolvedControl
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests

OBS_JOINT = f"articulation/{ARTICULATION_NAME}/joint_pos"
OBS_POS = f"articulation/{ARTICULATION_NAME}/base_pos_w"
OBS_LIN = f"articulation/{ARTICULATION_NAME}/base_lin_vel_b"
OBS_ANG = f"articulation/{ARTICULATION_NAME}/base_ang_vel_b"


class _StaticAdapter(Adapter):
    """A static adapter that returns one scripted action every tick."""

    def __init__(
        self,
        raw: torch.Tensor,
        actions: Sequence[NamedAction],
    ) -> None:
        self.raw = raw
        self.actions = tuple(actions)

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


class _CommandPublisher:
    """Publish the action command value the output test records."""

    name = "action:command"
    phase = "after_step"
    priority = 1100
    requires: tuple[str, ...] = ()

    def __init__(self, command: torch.Tensor) -> None:
        self._command = command

    def on_tick(self, ctx: RunnerContext) -> None:
        ctx.value_store.publisher("action").publish(ACTION_COMMAND_VALUE, self._command)

    def after_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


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
        component_count=3,
    )


def test_collect_output_records_the_action_and_observation_pipeline(tmp_path) -> None:
    """The output component records the obs and action values its peers publish."""
    num_envs = 2
    backend = FakeSceneBackend(num_envs=num_envs)
    store = ValueStore(num_envs=num_envs, device="cpu")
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
    group = OrderedActionGroup(
        name="body",
        articulation=ARTICULATION_NAME,
        joints=JOINT_NAMES,
        target="torque",
        role="body",
    )
    resolved = ResolvedControl(
        name="body",
        articulation=ARTICULATION_NAME,
        adapter="manual",
        joint_set=None,
        source="manual",
        joint_names=JOINT_NAMES,
        drive="torque",
        target="torque",
        q0=(0.0, 0.0),
        role="body",
    )
    raw = torch.tensor([[0.5, -0.25], [0.1, 0.2]], dtype=torch.float32)
    command = torch.tensor([[1.0, -1.0], [0.5, -0.5]], dtype=torch.float32)
    action = NamedAction(
        articulation=ARTICULATION_NAME,
        values=raw,
        joint_names=JOINT_NAMES,
        kind="torque",
    )
    adapter = _StaticAdapter(raw, (action,))
    action_component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): control},
        action_groups=(group,),
    )
    command_component = _CommandPublisher(command)
    config = ObservationConfig(
        robot=(ARTICULATION_NAME,),
        command=True,
        prev_action=True,
        values=(OBS_JOINT, OBS_POS, OBS_LIN, OBS_ANG, "command", "prev_action"),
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
        num_envs=num_envs,
        device="cpu",
    )
    directory = str(tmp_path)
    output_component = CollectOutputComponent(
        writer=ShardWriter(directory, shard_steps=100),
        logger=DataCollectLogger({}, directory, num_envs, total_steps=2, policy_dt=0.01),
        language_gen=None,
        lang_interval=1,
        recorder=None,
        adapter=None,
        controls=(resolved,),
        articulation_facts={ARTICULATION_NAME: {}},
        num_envs=num_envs,
        total_steps=2,
        device="cpu",
        policy_dt=0.01,
        out_dir=directory,
        seed=0,
        command_dim=2,
        action_groups=(group,),
        obs_values=(OBS_JOINT,),
        record_values=(OBS_POS, OBS_LIN, OBS_ANG),
    )

    for tick in range(2):
        ctx = _context(backend, store, tick)
        store.begin_tick(tick)
        action_component.on_tick(ctx)
        backend.step(1)
        observation_component.on_tick(ctx)
        command_component.on_tick(ctx)
        output_component.on_tick(ctx)
        store.end_tick()

    output_component.on_close(_context(backend, store, 2))

    store_snapshot = store.snapshot()
    np.testing.assert_array_equal(store_snapshot[ACTION_RAW_VALUE].numpy(), raw.numpy())
    np.testing.assert_array_equal(store_snapshot[ACTION_COMMAND_VALUE].numpy(), command.numpy())
    np.testing.assert_array_equal(
        store_snapshot[f"{ACTION_GROUP_PREFIX}{ARTICULATION_NAME}/body"].numpy(),
        raw.numpy(),
    )
    with np.load(os.path.join(directory, "shard_0000.npz")) as shard:
        np.testing.assert_array_equal(shard["obs"][-1], store_snapshot[f"obs/{OBS_JOINT}"].numpy())
        np.testing.assert_array_equal(shard["action_raw"], np.stack([raw.numpy()] * 2))
        np.testing.assert_array_equal(shard["action_target/body"], np.stack([raw.numpy()] * 2))
        np.testing.assert_array_equal(shard["command"], np.stack([command.numpy()] * 2))
        assert shard["obs"].shape[0] == 2
        assert shard["obs"].shape[-1] == len(JOINT_NAMES)
