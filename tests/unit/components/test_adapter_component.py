"""Adapter action and observation components own frames and guarded writes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from unigym.adapters.base import Adapter
from unigym.components.adapter import (
    AdapterComponent,
    AdapterEnvView,
    AdapterObservationComponent,
)
from unigym.components.base import RunnerContext
from unigym.components.observation import BackendObservationComponent
from unigym.components.output import OBS_COLLECT_VALUE
from unigym.observation import ObservationConfig, build_observation_schema
from unigym.runtime.actions import NamedAction
from unigym.runtime.controllers import ControlRuntime
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests


class _RecordingBackend(FakeSceneBackend):
    """Fake backend that records native torque writes."""

    def __init__(self, num_envs: int = 1) -> None:
        super().__init__(num_envs=num_envs)
        self.native_torque: list[np.ndarray] = []

    def write_native_joint_torque_target(
        self,
        env_ids,
        articulation: str,
        joint_names: Sequence[str],
        target: np.ndarray,
    ) -> None:
        super().write_native_joint_torque_target(env_ids, articulation, joint_names, target)
        self.native_torque.append(np.array(target, copy=True))


class _ScriptedAdapter(Adapter):
    """A deterministic adapter that records every call it receives."""

    def __init__(
        self,
        raw: torch.Tensor | None,
        actions: Sequence[NamedAction] = (),
    ) -> None:
        self.raw = raw
        self.actions = tuple(actions)
        self.frame = torch.zeros(1, len(JOINT_NAMES))
        self.collect_frame: torch.Tensor | None = None
        self.act_frames: list[torch.Tensor | None] = []
        self.postprocess_calls = 0
        self.compute_calls = 0
        self.collect_calls = 0
        self.collect_inputs: list[torch.Tensor] = []
        self.snapshots: list[object] = []
        self.envs: list[object] = []
        self.reset_ids: list[torch.Tensor] = []

    @property
    def obs_dim(self) -> int:
        return len(JOINT_NAMES)

    @property
    def control_dt(self) -> float:
        return 0.01

    def compute_obs(self, obs, env) -> torch.Tensor:
        self.compute_calls += 1
        self.snapshots.append(obs)
        self.envs.append(env)
        return self.frame

    def compute_obs_collect(self, obs_frame, obs, env) -> torch.Tensor:
        self.collect_calls += 1
        self.collect_inputs.append(obs_frame)
        self.snapshots.append(obs)
        self.envs.append(env)
        return obs_frame if self.collect_frame is None else self.collect_frame

    def act(self, obs: torch.Tensor | None) -> torch.Tensor:
        self.act_frames.append(obs)
        assert self.raw is not None
        return self.raw

    def postprocess_action(self, raw: torch.Tensor) -> Sequence[NamedAction]:
        self.postprocess_calls += 1
        del raw
        return self.actions

    def on_reset(self, env_ids: torch.Tensor) -> None:
        self.reset_ids.append(env_ids.clone())


class _WrongTypeAdapter(_ScriptedAdapter):
    """An adapter that violates the tensor return contract."""

    def act(self, obs: torch.Tensor | None) -> torch.Tensor:
        self.act_frames.append(obs)
        return np.zeros((1, len(JOINT_NAMES)), dtype=np.float32)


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


def _action(values: torch.Tensor) -> NamedAction:
    return NamedAction(
        articulation=ARTICULATION_NAME,
        values=values,
        joint_names=JOINT_NAMES,
        kind="torque",
    )


def _context(
    backend: FakeSceneBackend,
    store: ValueStore,
    tick: int = 0,
    env_ids: tuple[int, ...] | None = None,
) -> RunnerContext:
    return RunnerContext(
        backend=backend,
        value_store=store,
        action_writer=bound_action_writer(backend),
        control_requests=bound_control_requests(store),
        tick=tick,
        env_ids=tuple(range(backend.settings.num_envs)) if env_ids is None else env_ids,
        output_dir=None,
        run_dir=None,
        component_count=2,
    )


def _observation(*, num_envs: int = 1) -> BackendObservationComponent:
    config = ObservationConfig(robot=(ARTICULATION_NAME,))
    schema = build_observation_schema(
        config,
        full_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        policy_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        include_applied_torque=False,
    )
    return BackendObservationComponent(
        observations=config,
        schema=schema,
        num_envs=num_envs,
        device="cpu",
    )


def test_on_tick_acts_on_the_latest_frame_and_writes_through_the_writer() -> None:
    """The adapter receives the stored frame, postprocesses and writes a target."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
    adapter = _ScriptedAdapter(raw, (_action(raw),))
    component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )
    ctx = _context(backend, store)

    component.on_tick(ctx)

    assert adapter.act_frames == [None]
    assert adapter.postprocess_calls == 1
    assert len(backend.native_torque) == 1
    np.testing.assert_array_equal(backend.native_torque[0], raw.numpy())
    assert torch.equal(store.get("action/raw"), raw)
    assert store.get("action/command") is None


def test_on_tick_passes_the_frame_refreshed_after_the_observation_phase() -> None:
    """A refreshed adapter frame is consumed by the next action tick."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
    adapter = _ScriptedAdapter(raw, (_action(raw),))
    component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )
    frame = torch.ones(1, len(JOINT_NAMES))
    adapter.frame = frame
    observation = _observation()
    component.update_observation(
        snapshot=observation.obs.snapshot(),
        env=AdapterEnvView(
            backend=backend,
            obs=observation.obs,
            device="cpu",
        ),
    )

    component.on_tick(_context(backend, store))

    assert adapter.compute_calls == 1
    assert adapter.act_frames[-1] is frame


def test_on_tick_rejects_a_non_tensor_raw_before_any_write() -> None:
    """A non-tensor adapter action fails before any backend write."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    adapter = _WrongTypeAdapter(torch.zeros(1, len(JOINT_NAMES)))
    component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )

    with pytest.raises(TypeError, match="Adapter.act return"):
        component.on_tick(_context(backend, store))

    assert backend.native_torque == []


def test_on_tick_rejects_wrong_raw_shape_before_any_write() -> None:
    """An adapter action with the wrong row count fails before writing."""
    backend = _RecordingBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    adapter = _ScriptedAdapter(torch.zeros(1, len(JOINT_NAMES)))
    component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )

    with pytest.raises(ValueError, match="2 env rows"):
        component.on_tick(_context(backend, store))

    assert backend.native_torque == []


def test_update_observation_computes_each_frame_exactly_once() -> None:
    """compute_obs and compute_obs_collect run once with the produced frame."""
    backend = _RecordingBackend()
    adapter = _ScriptedAdapter(torch.zeros(1, len(JOINT_NAMES)))
    component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )
    observation = _observation()
    env = AdapterEnvView(backend=backend, obs=observation.obs, device="cpu")

    component.update_observation(snapshot=observation.obs.snapshot(), env=env)

    assert adapter.compute_calls == 1
    assert adapter.collect_calls == 1
    assert adapter.collect_inputs == [adapter.frame]
    assert component.obs_frame is adapter.frame
    assert component.collect_frame is adapter.frame


def test_after_reset_clears_lowering_state_and_resets_the_adapter() -> None:
    """Reset drops lowered targets and forwards exactly the context env ids."""
    backend = _RecordingBackend(num_envs=3)
    store = ValueStore(num_envs=3, device="cpu")
    raw = torch.zeros(3, len(JOINT_NAMES))
    gains = {
        (ARTICULATION_NAME, "shoulder"): (10.0, 1.0),
        (ARTICULATION_NAME, "elbow"): (20.0, 2.0),
    }
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive="position_pd",
        target="position",
        role="body",
    )
    action = NamedAction(
        articulation=ARTICULATION_NAME,
        values=raw,
        joint_names=JOINT_NAMES,
        kind="position",
    )
    adapter = _ScriptedAdapter(raw, (action,))
    component = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): control},
        pd_gains=gains,
    )
    ctx = _context(backend, store, env_ids=(0, 2))
    component.on_tick(ctx)

    component.after_reset(ctx)

    assert len(adapter.reset_ids) == 1
    assert torch.equal(adapter.reset_ids[0], torch.tensor([0, 2], dtype=torch.int64))
    with pytest.raises(RuntimeError, match="requires apply to lower targets first"):
        component.before_substep(ctx)


def test_adapter_observation_component_publishes_collect_and_refreshes_frames() -> None:
    """The observation hook refreshes the action frames and publishes collect."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.5, -0.25]], dtype=torch.float32)
    adapter = _ScriptedAdapter(raw, (_action(raw),))
    action = AdapterComponent(
        adapter=adapter,
        controls={(ARTICULATION_NAME, "body"): _control()},
    )
    observation = _observation()
    component = AdapterObservationComponent(action=action, observation=observation)
    ctx = _context(backend, store)

    store.begin_tick(0)
    component.on_tick(ctx)
    store.end_tick()

    assert adapter.compute_calls == 1
    assert action.obs_frame is adapter.frame
    assert action.collect_frame is adapter.frame
    assert torch.equal(store.get(OBS_COLLECT_VALUE), adapter.frame)


def test_adapter_env_view_exposes_only_the_narrow_face() -> None:
    """The adapter env view carries num_envs, device and the registry only."""
    backend = _RecordingBackend(num_envs=4)
    observation = _observation(num_envs=4)
    view = AdapterEnvView(backend=backend, obs=observation.obs, device="cpu")

    assert vars(view) == {"num_envs": 4, "device": "cpu", "obs": observation.obs}
