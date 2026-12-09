"""ObservationComponent reads backend state and publishes selected obs values."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from unigym._typing import JsonValue
from unigym.backend_contract import EnvIds
from unigym.components.base import RunnerContext
from unigym.components.observation import (
    BackendObservationComponent,
    ObservationComponent,
)
from unigym.observation import (
    ObsConfigError,
    ObservationConfig,
    ObservationSchema,
    ObservationSpec,
    build_observation_schema,
)
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend
from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests

ROBOT = (ARTICULATION_NAME,)


def _config(**overrides: JsonValue) -> ObservationConfig:
    fields: dict[str, JsonValue] = {"robot": list(ROBOT)}
    fields.update(overrides)
    return ObservationConfig.from_mapping(fields)


def _schema(config: ObservationConfig) -> ObservationSchema:
    return build_observation_schema(
        config,
        full_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        policy_joint_names={ARTICULATION_NAME: JOINT_NAMES},
        include_applied_torque=False,
    )


def _context(backend: FakeSceneBackend, store: ValueStore, tick: int = 0) -> RunnerContext:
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


def _write_pose(
    backend: FakeSceneBackend,
    *,
    position: np.ndarray,
    quaternion: np.ndarray,
    linear: np.ndarray,
    angular: np.ndarray,
) -> None:
    backend.write_root_state(None, ARTICULATION_NAME, position, quaternion, linear, angular)


def test_observation_component_publishes_only_selected_obs_values() -> None:
    """Backend state becomes canonical ``obs/<key>`` values for selected keys."""
    backend = FakeSceneBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    q = np.array([[0.1, -0.2], [0.3, -0.4]], dtype=np.float64)
    qd = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q, qd)
    position = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    quaternion = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1))
    linear = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float64)
    angular = np.array([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]], dtype=np.float64)
    _write_pose(
        backend,
        position=position,
        quaternion=quaternion,
        linear=linear,
        angular=angular,
    )
    selected = (
        "articulation/arm/joint_pos",
        "articulation/arm/joint_pos_rel",
        "articulation/arm/joint_vel",
        "articulation/arm/base_pos_w",
        "articulation/arm/gravity_b",
        "articulation/arm/base_yaw",
    )
    config = _config(values=selected)
    component = BackendObservationComponent(
        observations=config,
        schema=_schema(config),
        num_envs=2,
        device="cpu",
    )

    component.on_tick(_context(backend, store))

    torch.testing.assert_close(
        store.get("obs/articulation/arm/joint_pos"),
        torch.as_tensor(q, dtype=torch.float32),
    )
    torch.testing.assert_close(
        store.get("obs/articulation/arm/joint_pos_rel"),
        torch.as_tensor(q, dtype=torch.float32),
    )
    torch.testing.assert_close(
        store.get("obs/articulation/arm/joint_vel"),
        torch.as_tensor(qd, dtype=torch.float32),
    )
    torch.testing.assert_close(
        store.get("obs/articulation/arm/base_pos_w"),
        torch.as_tensor(position, dtype=torch.float32),
    )
    gravity = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    torch.testing.assert_close(store.get("obs/articulation/arm/gravity_b"), gravity)
    torch.testing.assert_close(
        store.get("obs/articulation/arm/base_yaw"),
        torch.zeros(2, 1),
    )
    assert "obs/articulation/arm/base_lin_vel_w" not in store


def test_observation_component_reads_command_and_previous_action_from_the_store() -> None:
    """Command and prev_action observations read the store-provided action values."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    command = torch.tensor([[0.5, -0.5]], dtype=torch.float32)
    raw = torch.tensor([[0.1, 0.2]], dtype=torch.float32)
    store.publish("script", "action/command", command)
    store.publish("script", "action/raw", raw)
    config = _config(command=True, prev_action=True, values=("command", "prev_action"))
    component = BackendObservationComponent(
        observations=config,
        schema=_schema(config),
        num_envs=1,
        device="cpu",
    )

    component.on_tick(_context(backend, store))

    assert torch.equal(store.get("obs/command"), command)
    assert torch.equal(store.get("obs/prev_action"), raw)


def test_observation_component_clears_a_missing_command() -> None:
    """An absent action/command publishes no command observation, never a stale one."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    config = _config(command=True, values=("command",))
    component = BackendObservationComponent(
        observations=config,
        schema=_schema(config),
        num_envs=1,
        device="cpu",
    )

    component.on_tick(_context(backend, store))

    assert store.get("obs/command") is None


def test_observation_component_refreshes_values_on_reset() -> None:
    """Reset refresh republishes observations from the post-reset backend state."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    config = _config(values=("articulation/arm/joint_pos",))
    component = BackendObservationComponent(
        observations=config,
        schema=_schema(config),
        num_envs=1,
        device="cpu",
    )
    ctx = _context(backend, store)
    q0 = np.array([[0.1, -0.2]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q0)
    component.on_tick(ctx)
    q1 = np.array([[0.7, 0.8]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION_NAME, JOINT_NAMES, q1)

    component.after_reset(ctx)

    torch.testing.assert_close(
        store.get("obs/articulation/arm/joint_pos"),
        torch.as_tensor(q1, dtype=torch.float32),
    )


def test_observation_component_does_not_write_physics_state() -> None:
    """A pure observation refresh leaves the backend transient state untouched."""
    backend = FakeSceneBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    config = _config(values=("articulation/arm/joint_pos",))
    component = BackendObservationComponent(
        observations=config,
        schema=_schema(config),
        num_envs=1,
        device="cpu",
    )

    component.on_tick(_context(backend, store))

    assert backend.has_stale_state() is False


@pytest.mark.parametrize("section", ["contact", "object", "camera", "site"])
def test_observation_component_rejects_unsupported_sources(section: str) -> None:
    """Unsupported observation sources fail at construction, never silently drop."""
    base = _config()
    observations = _config(**{section: ("extra",)})

    with pytest.raises(NotImplementedError, match=section):
        BackendObservationComponent(
            observations=observations,
            schema=_schema(base),
            num_envs=1,
            device="cpu",
        )


def test_observation_component_rejects_camera_values() -> None:
    """Camera/depth keys cannot be selected as value-store observations."""
    schema = ObservationSchema(
        {
            "cam/ego/rgb": ObservationSpec(
                "cam/ego/rgb", (2, 2, 3), "u8", source="camera", record=False
            )
        }
    )

    with pytest.raises(ObsConfigError, match="camera"):
        BackendObservationComponent(
            observations=_config(values=("cam/ego/rgb",)),
            schema=schema,
            num_envs=1,
            device="cpu",
        )


def test_observation_component_propagates_unsupported_backend_reads() -> None:
    """A backend read that the backend cannot serve is not swallowed."""

    class _BrokenBackend(FakeSceneBackend):
        def read_root_state(
            self,
            env_ids: EnvIds | Sequence[int] | None,
            name: str,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            del env_ids, name
            raise NotImplementedError("root read unavailable")

    backend = _BrokenBackend(num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    config = _config(values=("articulation/arm/joint_pos",))
    component = BackendObservationComponent(
        observations=config,
        schema=_schema(config),
        num_envs=1,
        device="cpu",
    )

    with pytest.raises(NotImplementedError, match="root read unavailable"):
        component.on_tick(_context(backend, store))


def test_observation_component_short_name_is_the_backend_component() -> None:
    """The plan's short component name resolves to the backend observation component."""
    assert ObservationComponent is BackendObservationComponent
