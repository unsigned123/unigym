"""ActionLowering owns target lowering, guarded writes and value publication."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from unigym.backend_contract import BackendCapabilities, CapabilityNotSupported, EnvIds
from unigym.components.action import ActionLowering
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


def _lowering(
    *,
    control: ControlRuntime | None = None,
    groups: Sequence[OrderedActionGroup] = (),
    pd_gains: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> ActionLowering:
    row = _control() if control is None else control
    return ActionLowering(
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


def test_native_position_lowering_writes_targets_and_publishes_values() -> None:
    """Native position drives route action columns and publish action envelopes."""
    backend = _RecordingBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    raw = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32)
    group = OrderedActionGroup("body", ARTICULATION_NAME, JOINT_NAMES, "position", role="body")
    lowering = _lowering(groups=(group,))

    lowering.apply(
        _context(backend, store),
        raw=raw,
        command=None,
        actions=(_action(raw),),
        publish_command=False,
    )

    assert len(backend.native_position) == 1
    np.testing.assert_array_equal(backend.native_position[0], raw.numpy())
    assert torch.equal(store.get("action/raw"), raw)
    assert torch.equal(store.get("action/group/arm/body"), raw)
    assert store.get("action/command") is None
    assert backend.step_count == 0


def test_apply_publishes_the_supplied_command_only_when_enabled() -> None:
    """The lowering owns action/command only when publish_command is true."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    command = torch.tensor([[0.7, -0.7]], dtype=torch.float32)
    lowering = _lowering()

    lowering.apply(
        _context(backend, store),
        raw=raw,
        command=command,
        actions=(_action(raw),),
        publish_command=True,
    )
    assert torch.equal(store.get("action/command"), command)

    lowering.apply(
        _context(backend, store),
        raw=raw,
        command=None,
        actions=(_action(raw),),
        publish_command=True,
    )
    assert store.get("action/command") is None


def test_native_torque_lowering_writes_native_torque_targets() -> None:
    """A torque drive writes the routed action through the native torque path."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    values = torch.tensor([[1.5, -2.0]], dtype=torch.float32)
    lowering = _lowering(control=_control(drive="torque", target="torque"))

    lowering.apply(
        _context(backend, store),
        raw=values,
        command=None,
        actions=(_action(values, kind="torque"),),
        publish_command=False,
    )

    assert len(backend.native_torque) == 1
    np.testing.assert_array_equal(backend.native_torque[0], values.numpy())


def test_software_pd_rewrites_torque_from_fresh_state_on_each_substep() -> None:
    """Software PD lowering and substep rewrites use the latest joint state."""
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
    lowering = _lowering(control=_control(drive="position_pd"), pd_gains=gains)
    ctx = _context(backend, store)

    lowering.apply(
        ctx,
        raw=target,
        command=None,
        actions=(_action(target),),
        publish_command=False,
    )
    expected = np.array([[10.0 * (1.0 - 0.2) - 1.0 * 0.5, 20.0 * (0.5 + 0.1) - 2.0 * 0.25]])
    assert len(backend.soft_torque) == 1
    np.testing.assert_allclose(backend.soft_torque[0], expected)

    q2 = np.array([[0.4, -0.2]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q2, qd)
    lowering.before_substep(ctx)

    expected2 = np.array([[10.0 * (1.0 - 0.4) - 1.0 * 0.5, 20.0 * (0.5 + 0.2) - 2.0 * 0.25]])
    assert len(backend.soft_torque) == 2
    np.testing.assert_allclose(backend.soft_torque[1], expected2)


def test_only_selected_env_rows_are_written() -> None:
    """A subset env selection writes the selected rows, not every env row."""
    backend = _RecordingBackend(num_envs=3)
    store = ValueStore(num_envs=3, device="cpu")
    raw = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=torch.float32)
    lowering = _lowering()

    lowering.apply(
        _context(backend, store, env_ids=(0, 2)),
        raw=raw,
        command=None,
        actions=(_action(raw),),
        publish_command=False,
    )

    assert len(backend.native_position) == 1
    np.testing.assert_array_equal(backend.native_position[0], raw.numpy()[[0, 2]])


def test_required_joint_coverage_fails_before_any_write() -> None:
    """Routing validates required coverage before any target write."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    partial = NamedAction(
        articulation=ARTICULATION_NAME,
        values=torch.zeros(1, 1),
        joint_names=("shoulder",),
        kind="position",
    )
    lowering = _lowering()

    with pytest.raises(ValueError, match="required joints are unaddressed"):
        lowering.apply(
            _context(backend, store),
            raw=None,
            command=None,
            actions=(partial,),
            publish_command=False,
        )

    assert backend.native_position == []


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
def test_missing_control_capabilities_fail_before_writes(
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
    lowering = _lowering(
        control=_control(drive=drive, target=target),
        pd_gains=pd_gains,
    )

    with pytest.raises(CapabilityNotSupported, match=missing):
        lowering.require_capabilities(backend)

    assert getattr(backend, recording_attr) == []


def test_unsupported_drives_are_rejected_at_construction() -> None:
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
        ActionLowering(controls={(ARTICULATION_NAME, "body"): control})


def test_position_pd_requires_explicit_gains_at_construction() -> None:
    """Software-PD controls fail fast when a joint has no declared gain pair."""
    with pytest.raises(ValueError, match="requires explicit pd_gains"):
        ActionLowering(
            controls={
                (ARTICULATION_NAME, "body"): _control(drive="position_pd", target="position")
            },
        )


def test_reset_drops_last_targets_and_actions() -> None:
    """Reset clears the derived lowering state but keeps the configuration."""
    backend = _RecordingBackend()
    store = ValueStore(num_envs=1, device="cpu")
    raw = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    lowering = _lowering()
    lowering.apply(
        _context(backend, store),
        raw=raw,
        command=None,
        actions=(_action(raw),),
        publish_command=False,
    )
    assert lowering.last_targets is not None
    assert lowering.last_actions is not None

    lowering.reset()

    assert lowering.last_targets is None
    assert lowering.last_actions is None
