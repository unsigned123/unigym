"""Write request validation, name/shape rules and receipts."""

from __future__ import annotations

import numpy as np
import pytest

from unigym.backend_contract import (
    ActuatorTargetWrite,
    InvalidBackendRequest,
    JointStateWrite,
    ModelParameterWrite,
    RootStateWrite,
    WriteKind,
    validate_write_request,
)


def _joint(
    *,
    env_ids: np.ndarray | None = None,
    position: np.ndarray | None = None,
    velocity: np.ndarray | None = None,
    joint_names: tuple[str, ...] = ("shoulder", "elbow"),
) -> JointStateWrite:
    if position is None:
        position = np.zeros((2, len(joint_names)), dtype=np.float64)
    return JointStateWrite(
        env_ids=env_ids,
        articulation="arm",
        joint_names=joint_names,
        position=position,
        velocity=velocity,
    )


def _root(*, quaternion: np.ndarray | None = None) -> RootStateWrite:
    count = 2
    if quaternion is None:
        quaternion = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (count, 1))
    return RootStateWrite(
        env_ids=None,
        name="arm",
        position=np.zeros((count, 3), dtype=np.float64),
        quaternion_wxyz=quaternion,
        linear_velocity=np.zeros((count, 3), dtype=np.float64),
        angular_velocity=np.zeros((count, 3), dtype=np.float64),
    )


def test_joint_write_receipt_normalizes_ids_and_requires_reset():
    """A joint write reports its kind, ordered ids and reset requirement."""
    receipt = validate_write_request(_joint(env_ids=np.array([1, 0], dtype=np.int64)), num_envs=2)
    assert receipt.kind is WriteKind.JOINT_STATE
    np.testing.assert_array_equal(receipt.env_ids, np.array([1, 0], dtype=np.int64))
    assert receipt.requires_on_reset is True


def test_joint_write_allows_none_velocity():
    """A joint write without velocity is valid."""
    receipt = validate_write_request(_joint(), num_envs=2)
    assert receipt.kind is WriteKind.JOINT_STATE


@pytest.mark.parametrize(
    "joint_names",
    [(), ("shoulder", "shoulder"), ("shoulder", "")],
)
def test_joint_write_rejects_bad_name_tuples(joint_names):
    """Empty, duplicate or blank joint name tuples fail fast."""
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(_joint(joint_names=joint_names), num_envs=2)
    assert "joint_names" in str(excinfo.value)


def test_joint_write_rejects_row_count_mismatch():
    """The position row count must match the normalized env id count."""
    position = np.zeros((3, 2), dtype=np.float64)
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(_joint(position=position), num_envs=2)
    assert "position" in str(excinfo.value)


def test_joint_write_rejects_wrong_dtype():
    """A float32 write array fails fast."""
    position = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(_joint(position=position), num_envs=2)
    assert "position" in str(excinfo.value)


def test_joint_write_rejects_non_finite_values():
    """A NaN write array fails fast."""
    position = np.zeros((2, 2), dtype=np.float64)
    position[0, 0] = np.inf
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(_joint(position=position), num_envs=2)
    assert "position" in str(excinfo.value)


def test_joint_write_rejects_non_contiguous_array():
    """A non-C-contiguous write array fails fast."""
    position = np.zeros((2, 4), dtype=np.float64)[:, ::2]
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(_joint(position=position), num_envs=2)
    assert "position" in str(excinfo.value)


def test_root_write_requires_reset():
    """A root write reports requires_on_reset True."""
    receipt = validate_write_request(_root(), num_envs=2)
    assert receipt.kind is WriteKind.ROOT_STATE
    assert receipt.requires_on_reset is True


def test_root_write_rejects_zero_norm_quaternion():
    """A zero-norm quaternion row fails fast."""
    quaternion = np.zeros((2, 4), dtype=np.float64)
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(_root(quaternion=quaternion), num_envs=2)
    assert "quaternion_wxyz" in str(excinfo.value)


def test_actuator_write_does_not_require_reset():
    """An actuator target write reports requires_on_reset False."""
    request = ActuatorTargetWrite(
        env_ids=None,
        articulation="arm",
        actuator_names=("motor",),
        target=np.zeros((2, 1), dtype=np.float64),
    )
    receipt = validate_write_request(request, num_envs=2)
    assert receipt.kind is WriteKind.ACTUATOR_TARGET
    assert receipt.requires_on_reset is False


def test_model_parameter_write_requires_reset_and_covers_all_envs():
    """A model parameter write requires reset and reports every env id."""
    request = ModelParameterWrite(
        name="arm", fields={"damping": 0.5, "stiffness": np.array([1.0, 2.0])}
    )
    receipt = validate_write_request(request, num_envs=3)
    assert receipt.kind is WriteKind.MODEL_PARAMETER
    assert receipt.requires_on_reset is True
    np.testing.assert_array_equal(receipt.env_ids, np.array([0, 1, 2], dtype=np.int64))


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"damping": np.nan},
        {"damping": np.inf},
        {"damping": True},
        {"damping": "x"},
        {"damping": np.zeros((2,), dtype=np.float32)},
    ],
)
def test_model_parameter_write_rejects_bad_fields(fields):
    """Empty, non-finite or mistyped model fields fail fast."""
    request = ModelParameterWrite(name="arm", fields=fields)
    with pytest.raises(InvalidBackendRequest) as excinfo:
        validate_write_request(request, num_envs=1)
    assert "fields" in str(excinfo.value)
