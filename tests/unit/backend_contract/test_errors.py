"""Contract error hierarchy and self-describing messages."""

from __future__ import annotations

from unigym.backend_contract import (
    BackendClosedError,
    BackendContractError,
    BackendInvariantError,
    CapabilityNotSupported,
    InvalidBackendRequest,
    UnknownEntityError,
)
from unigym.errors import UniGymError


def test_contract_errors_share_the_public_base():
    """Every contract error derives from the public UniGymError base."""
    for error in (
        BackendClosedError,
        BackendInvariantError,
        CapabilityNotSupported,
        InvalidBackendRequest,
        UnknownEntityError,
    ):
        assert issubclass(error, BackendContractError)
        assert issubclass(error, UniGymError)


def test_capability_not_supported_is_a_not_implemented_error():
    """CapabilityNotSupported keeps the NotImplementedError compatibility."""
    error = CapabilityNotSupported(backend="fake", capability="camera_read", kind="camera_frame")
    assert isinstance(error, NotImplementedError)
    message = str(error)
    assert "fake" in message
    assert "camera_read" in message
    assert "camera_frame" in message


def test_invalid_backend_request_is_a_value_error_with_field_expected_actual():
    """InvalidBackendRequest names the field, expected and actual values."""
    error = InvalidBackendRequest(field="env_ids", expected="ids in [0, 2)", actual="[5]")
    assert isinstance(error, ValueError)
    message = str(error)
    assert "env_ids" in message
    assert "expected" in message
    assert "[5]" in message


def test_unknown_entity_error_lists_available_names():
    """UnknownEntityError names the missing entity and the alternatives."""
    error = UnknownEntityError(entity_kind="body", name="tail", available=("base", "tip"))
    message = str(error)
    assert "body" in message
    assert "tail" in message
    assert "base" in message
    assert "tip" in message


def test_backend_closed_error_names_the_backend():
    """BackendClosedError names the closed backend."""
    error = BackendClosedError("fake")
    assert "fake" in str(error)
