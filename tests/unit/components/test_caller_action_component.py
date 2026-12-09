"""CallerActionComponent lowers one caller tick into guarded control writes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from unigym.backend_contract import BackendCapabilities, CapabilityNotSupported, EnvIds
from unigym.components.action import CallerActionComponent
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
    control: ControlRuntime | None = None,
    groups: Sequence[OrderedActionGroup] = (),
    pd_gains: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> CallerActionComponent:
    row = _control() if control is None else control
    return CallerActionComponent(
        controls={(row.articulation, row.name): row},
        action_groups=groups,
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


def test_caller_component_writes_native_targets_and_publishes_groups() -> None:
    """A caller tick routes columns, writes targets and publishes its group."""
    backend = _RecordingBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    raw = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32)
    group = OrderedActionGroup("body", ARTICULATION_NAME, JOINT_NAMES, "position", role="body")
    component = _component(groups=(group,))

    component.set((_action(raw),))
    component.on_tick(_context(backend, store))

    assert len(backend.native_position) == 1
    np.testing.assert_array_equal(backend.native_position[0], raw.numpy())
    assert store.get("action/raw") is None
    assert torch.equal(store.get("action/group/arm/body"), raw)
    assert backend.step_count == 0


def test_caller_component_publishes_and_clears_the_command() -> None:
    """The caller's command reaches action/command and a missing command clears it."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    command = torch.tensor([[0.7, -0.7]], dtype=torch.float32)
    component = _component()

    component.set((_action(raw),), command)
    component.on_tick(_context(backend, store))
    assert torch.equal(store.get("action/command"), command)

    component.set((_action(raw),), None)
    component.on_tick(_context(backend, store))
    assert store.get("action/command") is None


def test_caller_component_writes_native_torque_targets() -> None:
    """A torque drive writes the routed action through the native torque path."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    values = torch.tensor([[1.5, -2.0]], dtype=torch.float32)
    component = _component(control=_control(drive="torque", target="torque"))

    component.set((_action(values, kind="torque"),))
    component.on_tick(_context(backend, store))

    assert len(backend.native_torque) == 1
    np.testing.assert_array_equal(backend.native_torque[0], values.numpy())


def test_caller_component_writes_software_pd_once_per_tick_and_substep() -> None:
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
    component = _component(control=_control(drive="position_pd"), pd_gains=gains)
    ctx = _context(backend, store)
    component.set((_action(target),))

    component.on_tick(ctx)
    assert len(backend.soft_torque) == 1

    q2 = np.array([[0.4, -0.2]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q2, qd)
    component.before_substep(ctx)
    assert len(backend.soft_torque) == 2


def test_caller_component_requires_a_set_tick_before_on_tick() -> None:
    """A tick with no caller actions is a teaching error, not a silent no-op."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    component = _component()

    with pytest.raises(RuntimeError, match="no actions"):
        component.on_tick(_context(backend, store))

    assert backend.native_position == []


def test_caller_component_validates_set_inputs() -> None:
    """The caller tick validates its sequence, entries and command type."""
    component = _component()
    raw = torch.zeros(1, len(JOINT_NAMES))

    with pytest.raises(TypeError, match="Sequence"):
        component.set("not-a-sequence")
    with pytest.raises(TypeError, match="NamedAction"):
        component.set((raw,))
    with pytest.raises(TypeError, match="torch.Tensor"):
        component.set((_action(raw),), command="nope")


def test_caller_component_rejects_wrong_command_shape_before_writes() -> None:
    """A command with the wrong env row count fails before any target write."""
    backend = _RecordingBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    raw = torch.zeros(2, len(JOINT_NAMES))
    component = _component()
    component.set((_action(raw),), torch.zeros(1, 2))

    with pytest.raises(ValueError, match="2 env rows"):
        component.on_tick(_context(backend, store))

    assert backend.native_position == []


def test_caller_component_writes_only_selected_env_rows() -> None:
    """A subset env selection writes the selected rows, not every env row."""
    backend = _RecordingBackend(num_envs=3)
    store = ValueStore(num_envs=3, device="cpu")
    raw = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=torch.float32)
    component = _component()
    component.set((_action(raw),))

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
def test_caller_component_rejects_missing_control_capabilities_before_writes(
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
        control=_control(drive=drive, target=target),
        pd_gains=pd_gains,
    )
    component.set((_action(raw, kind=target),))

    with pytest.raises(CapabilityNotSupported, match=missing):
        component.on_tick(_context(backend, store))

    assert getattr(backend, recording_attr) == []


def test_caller_component_reset_and_close_clear_the_tick() -> None:
    """Reset and close drop the caller tick so it cannot leak into a later step."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.zeros(1, len(JOINT_NAMES))
    component = _component()
    ctx = _context(backend, store)

    component.set((_action(raw),), torch.zeros(1, 1))
    component.after_reset(ctx)
    with pytest.raises(RuntimeError, match="no actions"):
        component.on_tick(ctx)

    component.set((_action(raw),))
    component.on_close(ctx)
    with pytest.raises(RuntimeError, match="no actions"):
        component.on_tick(ctx)
