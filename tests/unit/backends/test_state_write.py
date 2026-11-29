"""Unit contract for the optional state-write helpers."""

from __future__ import annotations

import pytest
import torch

from unigym.capabilities.traits import (
    ISAACLAB2_TRAITS,
    ISAACLAB3_NEWTON_TRAITS,
    ISAACLAB3_PHYSX_TRAITS,
    MJWARP_TRAITS,
    MUJOCO_TRAITS,
    Trait,
)
from unigym.env.backends.base import (
    BackendCapabilities,
    normalize_state_env_ids,
    normalize_state_quat,
    validate_state_tensor,
)


def test_normalize_env_ids_none_selects_every_env() -> None:
    """env_ids=None is the whole batch, returned as int64."""
    ids = normalize_state_env_ids(None, 3)

    assert ids.dtype == torch.int64
    assert ids.tolist() == [0, 1, 2]


def test_normalize_env_ids_preserves_input_order_and_rejects_out_of_range() -> None:
    """Subset order is preserved; ids outside the batch fail fast."""
    assert normalize_state_env_ids([2, 0], 3).tolist() == [2, 0]
    assert normalize_state_env_ids(torch.tensor([], dtype=torch.int64), 3).numel() == 0
    with pytest.raises(ValueError, match="outside"):
        normalize_state_env_ids([0, 3], 3)


def test_normalize_env_ids_rejects_floating_and_multi_dimensional_ids() -> None:
    """Float/bool ids and non-1-D selections are teaching errors."""
    with pytest.raises(TypeError, match="integer ids"):
        normalize_state_env_ids(torch.tensor([0.0]), 3)
    with pytest.raises(ValueError, match="must be 1-D"):
        normalize_state_env_ids(torch.zeros(1, 1, dtype=torch.int64), 3)


def test_validate_state_tensor_checks_shape_dtype_device_and_finiteness() -> None:
    """The boundary validates shape, dtype, device and finite values."""
    validate_state_tensor(torch.zeros(2, 3), field="pos_w", rows=2, cols=3, device="cpu")
    with pytest.raises(ValueError, match=r"pos_w shape"):
        validate_state_tensor(torch.zeros(2, 2), field="pos_w", rows=2, cols=3, device="cpu")
    with pytest.raises(TypeError, match="floating tensor"):
        validate_state_tensor(
            torch.zeros(2, 3, dtype=torch.int64),
            field="pos_w",
            rows=2,
            cols=3,
            device="cpu",
        )
    with pytest.raises(ValueError, match="contains non-finite"):
        validate_state_tensor(
            torch.tensor([[0.0, float("inf"), 0.0]]),
            field="pos_w",
            rows=1,
            cols=3,
            device="cpu",
        )


def test_normalize_state_quat_normalizes_and_rejects_zero_norm() -> None:
    """Quaternions are normalized by core; a zero norm is a teaching error."""
    unit = normalize_state_quat(torch.tensor([[2.0, 0.0, 0.0, 0.0]]), rows=1, device="cpu")

    assert unit[0].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="zero-norm"):
        normalize_state_quat(torch.zeros(1, 4), rows=1, device="cpu")


def test_state_write_is_an_optional_trait() -> None:
    """Every registered backend declares STATE_WRITE after the C2 trait pass."""
    assert Trait.STATE_WRITE in MUJOCO_TRAITS
    assert Trait.STATE_WRITE in ISAACLAB2_TRAITS
    assert Trait.STATE_WRITE in MJWARP_TRAITS
    assert Trait.STATE_WRITE in ISAACLAB3_PHYSX_TRAITS
    assert Trait.STATE_WRITE in ISAACLAB3_NEWTON_TRAITS

    assert Trait.STATE_WRITE in BackendCapabilities(state_write=True).traits()
    assert Trait.STATE_WRITE not in BackendCapabilities().traits()
