"""ActionComponent lowers joint actions and writes backend control targets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest
import torch

from unigym.backend_contract import BackendCapabilities, CapabilityNotSupported, EnvIds
from unigym.components.action import ActionComponent, ControlActionComponent
from unigym.components.base import RunnerContext
from unigym.runtime.actions import NamedAction, OrderedActionGroup
from unigym.runtime.controllers import ControlRuntime
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests


class _RecordingBackend(FakeSceneBackend):
    """Fake backend that records every control-target write it receives."""

    def __init__(
        self,
        num_envs: int = 1,
        capabilities: BackendCapabilities | None = None,
    ) -> None:
        super().__init__(num_envs=num_envs, capabilities=capabilities)
        self.native_position: list[np.ndarray] = []
        self.native_torque: list[np.ndarray] = []
        self.soft_torque: list[np.ndarray] = []

    def write_native_joint_position_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: np.ndarray,
    ) -> None:
        super().write_native_joint_position_target(env_ids, articulation, joint_names, target)
        self.native_position.append(np.array(target, copy=True))

    def write_native_joint_torque_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: np.ndarray,
    ) -> None:
        super().write_native_joint_torque_target(env_ids, articulation, joint_names, target)
        self.native_torque.append(np.array(target, copy=True))

    def write_soft_joint_torque(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: np.ndarray,
    ) -> None:
        super().write_soft_joint_torque(env_ids, articulation, joint_names, torque)
        self.soft_torque.append(np.array(torque, copy=True))


class _Source:
    """A deterministic action source for one scripted action."""

    def __init__(self, raw: torch.Tensor | None, actions: Sequence[NamedAction]) -> None:
        self.raw = raw
        self.actions = tuple(actions)
        self.reset_calls = 0
        self.close_calls = 0

    def act(self, ctx: RunnerContext) -> torch.Tensor | None:
        return self.raw

    def postprocess(
        self,
        raw: torch.Tensor | None,
        ctx: RunnerContext,
    ) -> Sequence[NamedAction]:
        return self.actions

    def on_reset(self, ctx: RunnerContext) -> None:
        self.reset_calls += 1

    def on_close(self, ctx: RunnerContext) -> None:
        self.close_calls += 1


class _WrongTypeSource(_Source):
    """An action source that deliberately violates the tensor return contract."""

    def act(self, ctx: RunnerContext) -> torch.Tensor | None:
        return cast(torch.Tensor, np.zeros((1, 2), dtype=np.float32))


class _CommandSource:
    """An explicit command source for one scripted command."""

    def __init__(self, command: torch.Tensor | None) -> None:
        self.command_value = command

    def command(self, ctx: RunnerContext) -> torch.Tensor | None:
        return self.command_value


def _control(*, drive: str = "position_servo", target: str = "position") -> ControlRuntime:
    return ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive=drive,
        target=target,
        role="body",
    )


def _component(
    *,
    backend: _RecordingBackend,
    source: _Source,
    control: ControlRuntime,
    groups: Sequence[OrderedActionGroup] = (),
    command_source: _CommandSource | None = None,
    pd_gains: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> ControlActionComponent:
    return ControlActionComponent(
        controls={(control.articulation, control.name): control},
        action_groups=groups,
        source=source,
        command_source=command_source,
        pd_gains=pd_gains,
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


def _action(values: torch.Tensor, *, kind: str = "position") -> NamedAction:
    return NamedAction(
        articulation=ARTICULATION_NAME,
        values=values,
        joint_names=JOINT_NAMES,
        kind=kind,
    )


def test_action_component_writes_native_position_targets_and_publishes_values() -> None:
    """Native position drives route action columns and publish action envelopes."""
    backend = _RecordingBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    raw = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32)
    action = _action(raw)
    group = OrderedActionGroup("body", ARTICULATION_NAME, JOINT_NAMES, "position", role="body")
    component = _component(
        backend=backend,
        source=_Source(raw, (action,)),
        control=_control(),
        groups=(group,),
    )

    component.on_tick(_context(backend, store))

    assert len(backend.native_position) == 1
    np.testing.assert_array_equal(backend.native_position[0], raw.numpy())
    assert torch.equal(store.get("action/raw"), raw)
    assert torch.equal(store.get("action/group/arm/body"), raw)
    assert backend.step_count == 0


def test_action_component_publishes_the_explicit_command_source_value() -> None:
    """The action component owns action/command and publishes its source value."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    command = torch.tensor([[0.7, -0.7]], dtype=torch.float32)
    component = _component(
        backend=backend,
        source=_Source(raw, (_action(raw),)),
        control=_control(),
        command_source=_CommandSource(command),
    )

    component.on_tick(_context(backend, store))

    assert torch.equal(store.get("action/command"), command)


def test_action_component_clears_an_absent_command() -> None:
    """A command source returning None clears action/command instead of staling."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    component = _component(
        backend=backend,
        source=_Source(raw, (_action(raw),)),
        control=_control(),
        command_source=_CommandSource(None),
    )

    component.on_tick(_context(backend, store))

    assert store.get("action/command") is None


def test_action_component_writes_native_torque_targets() -> None:
    """A torque drive writes the routed action through the native torque path."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    values = torch.tensor([[1.5, -2.0]], dtype=torch.float32)
    component = _component(
        backend=backend,
        source=_Source(values, (_action(values, kind="torque"),)),
        control=_control(drive="torque", target="torque"),
    )

    component.on_tick(_context(backend, store))

    assert len(backend.native_torque) == 1
    np.testing.assert_array_equal(backend.native_torque[0], values.numpy())


def test_action_component_writes_software_pd_once_per_tick_and_substep() -> None:
    """Software PD rewrites torque from the latest state on every substep hook."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    q = np.array([[0.2, -0.1]], dtype=np.float64)
    qd = np.array([[0.5, 0.25]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q, qd)
    target = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    gains = {
        (ARTICULATION_NAME, "shoulder"): (10.0, 1.0),
        (ARTICULATION_NAME, "elbow"): (20.0, 2.0),
    }
    component = _component(
        backend=backend,
        source=_Source(target, (_action(target),)),
        control=_control(drive="position_pd", target="position"),
        pd_gains=gains,
    )
    ctx = _context(backend, store)
    expected = np.array([[10.0 * (1.0 - 0.2) - 1.0 * 0.5, 20.0 * (0.5 + 0.1) - 2.0 * 0.25]])

    component.on_tick(ctx)
    assert len(backend.soft_torque) == 1
    np.testing.assert_allclose(backend.soft_torque[0], expected)

    q2 = np.array([[0.4, -0.2]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q2, qd)
    component.before_substep(ctx)

    expected2 = np.array([[10.0 * (1.0 - 0.4) - 1.0 * 0.5, 20.0 * (0.5 + 0.2) - 2.0 * 0.25]])
    assert len(backend.soft_torque) == 2
    np.testing.assert_allclose(backend.soft_torque[1], expected2)


def test_action_component_fails_when_a_required_joint_is_unaddressed() -> None:
    """Routing validates required coverage before any target write."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    partial = NamedAction(
        articulation=ARTICULATION_NAME,
        values=torch.zeros(1, 1),
        joint_names=("shoulder",),
        kind="position",
    )
    component = _component(
        backend=backend,
        source=_Source(None, (partial,)),
        control=_control(),
    )

    with pytest.raises(ValueError, match="required joints are unaddressed"):
        component.on_tick(_context(backend, store))

    assert backend.native_position == []


def test_action_component_writes_only_selected_env_rows() -> None:
    """A subset env selection writes the selected rows, not every env row."""
    backend = _RecordingBackend(num_envs=3)
    store = ValueStore(num_envs=3, device="cpu")
    raw = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=torch.float32)
    component = _component(
        backend=backend,
        source=_Source(raw, (_action(raw),)),
        control=_control(),
    )

    component.on_tick(_context(backend, store, env_ids=(0, 2)))

    assert len(backend.native_position) == 1
    np.testing.assert_array_equal(backend.native_position[0], raw.numpy()[[0, 2]])


@pytest.mark.parametrize(
    ("drive", "target", "missing", "recording_attr", "pd_gains"),
    [
        (
            "position_servo",
            "position",
            "native_position_control",
            "native_position",
            None,
        ),
        (
            "torque",
            "torque",
            "native_torque_control",
            "native_torque",
            None,
        ),
        (
            "position_pd",
            "position",
            "soft_torque_control",
            "soft_torque",
            {
                (ARTICULATION_NAME, "shoulder"): (10.0, 1.0),
                (ARTICULATION_NAME, "elbow"): (20.0, 2.0),
            },
        ),
    ],
)
def test_action_component_rejects_missing_control_capabilities_before_writes(
    drive: str,
    target: str,
    missing: str,
    recording_attr: str,
    pd_gains: dict[tuple[str, str], tuple[float, float]] | None,
) -> None:
    """A backend without the required control path fails before writing targets."""
    capabilities = BackendCapabilities(
        multi_env=True,
        state_write=True,
        native_position_control=missing != "native_position_control",
        native_torque_control=missing != "native_torque_control",
        soft_torque_control=missing != "soft_torque_control",
        props=True,
    )
    backend = _RecordingBackend(capabilities=capabilities)
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.5, -0.5]], dtype=torch.float32)
    component = _component(
        backend=backend,
        source=_Source(raw, (_action(raw, kind=target),)),
        control=_control(drive=drive, target=target),
        pd_gains=pd_gains,
    )

    with pytest.raises(CapabilityNotSupported, match=missing):
        component.on_tick(_context(backend, store))

    assert getattr(backend, recording_attr) == []


def test_action_component_rejects_a_non_tensor_action_before_writes() -> None:
    """An ActionSource returning a non-tensor fails before any backend write."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    component = _component(
        backend=backend,
        source=_WrongTypeSource(None, ()),
        control=_control(),
    )

    with pytest.raises(TypeError, match="ActionSource.act return"):
        component.on_tick(_context(backend, store))

    assert backend.native_position == []


def test_action_component_rejects_wrong_action_shape_before_writes() -> None:
    """An ActionSource returning the wrong row count fails before writing."""
    backend = _RecordingBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    component = _component(
        backend=backend,
        source=_Source(torch.zeros(1, 2), ()),
        control=_control(),
    )

    with pytest.raises(ValueError, match="2 env rows"):
        component.on_tick(_context(backend, store))

    assert backend.native_position == []


def test_action_component_rejects_unsupported_drives_at_construction() -> None:
    """A drive outside N1's action semantics fails before the run starts."""
    control = ControlRuntime(
        name="body",
        adapter="manual",
        articulation=ARTICULATION_NAME,
        joint_names=JOINT_NAMES,
        q0=(0.0, 0.0),
        drive="velocity",
        target="velocity",
        role="body",
    )

    with pytest.raises(NotImplementedError, match="velocity"):
        ControlActionComponent(
            controls={(ARTICULATION_NAME, "body"): control},
            source=_Source(None, ()),
        )


def test_action_component_delegates_reset_and_close_to_the_source() -> None:
    """Lifecycle hooks are forwarded exactly once to the action source."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    source = _Source(None, ())
    component = _component(backend=backend, source=source, control=_control())
    ctx = _context(backend, store)

    component.after_reset(ctx)
    component.on_close(ctx)

    assert source.reset_calls == 1
    assert source.close_calls == 1


def test_action_component_short_name_is_the_control_component() -> None:
    """The plan's short component name resolves to the control component."""
    assert ActionComponent is ControlActionComponent
