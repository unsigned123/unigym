"""BackendCapabilities strictness, immutability and frozen field set."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from unigym.backend_contract import BackendCapabilities, BackendInvariantError

_EXPECTED_FIELDS = (
    "multi_env",
    "state_write",
    "native_position_control",
    "native_velocity_control",
    "native_torque_control",
    "soft_torque_control",
    "camera_read",
    "camera_rgb",
    "camera_depth",
    "contact_body_read",
    "contact_read",
    "contact_detail_read",
    "contact_moment_read",
    "contact_constraint_read",
    "contact_wrench_read",
    "jacobian_read",
    "geometry_read",
    "props",
    "model_edit",
    "native_handle",
)


def test_capabilities_default_every_field_false():
    """Every capability bool defaults to False."""
    caps = BackendCapabilities()
    for name in _EXPECTED_FIELDS:
        assert getattr(caps, name) is False


def test_capabilities_has_exactly_the_frozen_fields():
    """The field set is exactly the frozen capability bools."""
    names = tuple(field.name for field in dataclasses.fields(BackendCapabilities))
    assert names == _EXPECTED_FIELDS


@pytest.mark.parametrize("bad", [1, 0, "yes", None, np.bool_(True)])
def test_capabilities_rejects_non_bool_values(bad):
    """A non-bool capability value fails fast naming the field and type."""
    with pytest.raises(BackendInvariantError) as excinfo:
        BackendCapabilities(multi_env=bad)
    message = str(excinfo.value)
    assert "multi_env" in message
    assert type(bad).__name__ in message


def test_capabilities_is_frozen():
    """A constructed capabilities object cannot be mutated."""
    caps = BackendCapabilities()
    with pytest.raises(dataclasses.FrozenInstanceError):
        caps.multi_env = True


def test_capabilities_has_no_legacy_capability_machinery():
    """No traits/full/rule/spec/query vocabulary exists on the dataclass."""
    for name in ("traits", "full", "Trait", "TraitRule", "BackendSpec", "QueryCapabilities"):
        assert not hasattr(BackendCapabilities, name)
