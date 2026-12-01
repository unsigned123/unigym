"""Backend ABC surface: descriptors, lifecycle and explicit typed read/write methods."""

from __future__ import annotations

import inspect
from collections.abc import Mapping

import numpy as np

from unigym.backend_contract import (
    Backend,
    BackendArticulation,
    BackendCapabilities,
    BackendProp,
    BackendScene,
    BackendSettings,
    EnvIds,
)

_EXPECTED_ABSTRACT = {
    "capabilities",
    "settings",
    "scene",
    "articulations",
    "props",
    "step",
    "on_reset",
    "close",
}

_READ_METHODS = {
    "read_articulation_joint_state",
    "read_prop_joint_state",
    "read_root_state",
    "read_body_pose",
    "read_site_pose",
    "read_com_state",
    "read_camera_frame",
    "read_contact_manifold",
    "read_jacobian",
    "read_geometry_aabb",
    "read_geometry_distance",
}

_WRITE_METHODS = {
    "write_articulation_joint_state",
    "write_prop_joint_state",
    "write_root_state",
    "write_native_joint_position_target",
    "write_native_joint_velocity_target",
    "write_native_joint_torque_target",
    "write_soft_joint_torque",
    "write_model_parameter",
}

_FORBIDDEN_MEMBERS = (
    "read",
    "write",
    "reset_envs",
    "reset_all",
    "record",
    "obs",
    "query",
    "snapshot",
    "restore",
    "native",
    "model_edit",
    "step_dt",
    "num_envs",
    "device",
    "perm_il2pol",
    "perm_pol2il",
    "to_policy_order",
    "set_root_state",
    "set_joint_state",
    "settle",
    "write_actuator_target",
    "read_geometry",
    "read_joint_state",
    "write_joint_state",
)


class _DefaultsOnlyBackend(Backend):
    """Minimal concrete backend used to prove read/write defaults fail loudly."""

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities()

    @property
    def settings(self) -> BackendSettings:
        return BackendSettings("defaults", 1, 0.01)

    @property
    def scene(self) -> BackendScene:
        raise NotImplementedError

    @property
    def articulations(self) -> Mapping[str, BackendArticulation]:
        return {}

    @property
    def props(self) -> Mapping[str, BackendProp]:
        return {}

    def step(self, steps: int = 1) -> None:
        return None

    def on_reset(self, env_ids: EnvIds) -> None:
        return None

    def close(self) -> None:
        return None


def test_backend_is_abstract_with_exactly_properties_and_lifecycle() -> None:
    """Backend's abstract set is descriptors plus step/on_reset/close only."""
    assert inspect.isabstract(Backend)
    assert Backend.__abstractmethods__ == _EXPECTED_ABSTRACT


def test_backend_exposes_explicit_typed_read_and_write_methods() -> None:
    """Every neutral quantity has its own method and there is no generic verb."""
    for name in _READ_METHODS | _WRITE_METHODS:
        assert callable(getattr(Backend, name)), name
        assert name not in Backend.__abstractmethods__, name
    for name in _FORBIDDEN_MEMBERS:
        assert not hasattr(Backend, name), name


def test_read_write_methods_default_to_not_implemented() -> None:
    """An unimplemented quantity raises NotImplementedError instead of a no-op."""
    backend = _DefaultsOnlyBackend()
    zeros = np.zeros((1, 2), dtype=np.float64)
    ids = np.array([0], dtype=np.int64)
    calls = [
        lambda: backend.read_articulation_joint_state(ids, "arm"),
        lambda: backend.read_prop_joint_state(ids, "ball"),
        lambda: backend.read_root_state(ids, "arm"),
        lambda: backend.read_body_pose(ids, "arm", "body"),
        lambda: backend.read_site_pose(ids, "arm", "site"),
        lambda: backend.read_com_state(ids, "arm"),
        lambda: backend.read_camera_frame(ids, "camera"),
        lambda: backend.read_contact_manifold(ids, "group"),
        lambda: backend.read_jacobian(ids, "arm", "body"),
        lambda: backend.read_geometry_aabb(ids, "body"),
        lambda: backend.read_geometry_distance(ids, "body", "other"),
        lambda: backend.write_articulation_joint_state(ids, "arm", ("joint",), zeros),
        lambda: backend.write_prop_joint_state(ids, "ball", ("joint",), zeros),
        lambda: backend.write_root_state(
            ids,
            "arm",
            zeros[:, :3],
            np.zeros((1, 4), dtype=np.float64),
            zeros[:, :3],
            zeros[:, :3],
        ),
        lambda: backend.write_native_joint_position_target(ids, "arm", ("joint",), zeros[:, :1]),
        lambda: backend.write_native_joint_velocity_target(ids, "arm", ("joint",), zeros[:, :1]),
        lambda: backend.write_native_joint_torque_target(ids, "arm", ("joint",), zeros[:, :1]),
        lambda: backend.write_soft_joint_torque(ids, "arm", ("joint",), zeros[:, :1]),
        lambda: backend.write_model_parameter("arm", {"damping": 0.5}),
    ]
    for call in calls:
        try:
            call()
        except NotImplementedError:
            continue
        raise AssertionError("read/write default must raise NotImplementedError")


def test_backend_step_defaults_to_one_substep() -> None:
    """The step verb defaults to one engine substep."""
    signature = inspect.signature(Backend.step)
    assert signature.parameters["steps"].default == 1


def test_backend_context_manager_is_concrete() -> None:
    """The context-manager hooks are concrete, not part of the abstract set."""
    assert "__enter__" not in Backend.__abstractmethods__
    assert "__exit__" not in Backend.__abstractmethods__
    assert callable(Backend.__enter__)
    assert callable(Backend.__exit__)
