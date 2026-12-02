"""Public surface of the neutral backend contract package."""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest

import unigym.backend_contract as contract
from unigym.backend_contract import (
    BackendCapabilities,
    CameraFrame,
)

_LEGACY_NAMES = (
    "Trait",
    "TraitRule",
    "TraitScope",
    "BackendSpec",
    "QueryCapabilities",
    "PropBackendCap",
    "ModelEditField",
)

_REMOVED_REQUEST_NAMES = (
    "READ_REQUIRED_KEYS",
    "ReadKind",
    "ReadRequest",
    "ReadResult",
    "WriteKind",
    "WriteRequest",
    "WriteReceipt",
    "JointStateWrite",
    "RootStateWrite",
    "ActuatorTargetWrite",
    "ModelParameterWrite",
    "validate_read_result",
    "validate_write_request",
)


def test_contract_api_version_is_one():
    """The contract is frozen at API version 1."""
    assert contract.CONTRACT_API_VERSION == 1


def test_every_exported_name_resolves_and_is_owned_by_the_package():
    """Every ``__all__`` name is importable and defined in the package."""
    for name in contract.__all__:
        assert hasattr(contract, name), name
        value = getattr(contract, name)
        if inspect.isclass(value) or inspect.isfunction(value):
            assert value.__module__.startswith("unigym.backend_contract"), (name, value.__module__)


_EXPECTED_CAPABILITY_FIELDS = (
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


def test_capabilities_have_exactly_the_frozen_bools():
    """BackendCapabilities has the frozen bool fields and no legacy machinery."""
    names = tuple(field.name for field in dataclasses.fields(BackendCapabilities))
    assert names == _EXPECTED_CAPABILITY_FIELDS
    assert not hasattr(BackendCapabilities, "traits")
    assert not hasattr(BackendCapabilities, "full")
    for name in _LEGACY_NAMES:
        assert not hasattr(contract, name), name


def test_generic_request_result_wrappers_are_gone():
    """The contract exposes no generic read/write request/result wrappers."""
    for name in _REMOVED_REQUEST_NAMES:
        assert not hasattr(contract, name), name
    assert not hasattr(contract.Backend, "read")
    assert not hasattr(contract.Backend, "write")


def test_optional_read_payloads_are_small_frozen_records():
    """Camera payloads are frozen data, not validated wrapper objects."""
    frame = CameraFrame(rgb=np.zeros((1, 2, 2, 3), dtype=np.uint8))
    with pytest.raises(dataclasses.FrozenInstanceError):
        frame.depth = np.zeros((1, 2, 2), dtype=np.float64)


def test_backend_contract_no_longer_owns_the_raw_contact_point_record():
    """The canonical raw contact point record lives in ``contact_contract``."""
    assert not hasattr(contract, "ContactManifold")
    assert not hasattr(contract.Backend, "read_contact_manifold")


def test_backend_declares_the_two_raw_contact_verbs() -> None:
    """L0/L1 contact reads exist and are not silent no-ops by default."""
    for name in ("read_contact_body", "read_contact_points"):
        method = getattr(contract.Backend, name)
        assert callable(method)
        with pytest.raises(NotImplementedError):
            method(None, None)
