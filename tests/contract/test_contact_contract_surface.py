"""Public surface of the neutral contact contract package."""

from __future__ import annotations

import dataclasses

import unigym.backend_contract as backend_contract
import unigym.contact_contract as contract

_EXPECTED_EXPORTS = (
    "CONTRACT_API_VERSION",
    "BackendContactConfig",
    "ContactBodyInfo",
    "ContactContractError",
    "ContactPointInfo",
)

_EXPECTED_FIELDS = {
    "ContactBodyInfo": (
        "snapshot_id",
        "env_ids",
        "bodies",
        "active",
        "force",
        "net_moment",
    ),
    "ContactPointInfo": (
        "snapshot_id",
        "env_ids",
        "counts",
        "point_id",
        "body_a",
        "body_b",
        "position",
        "normal_a_to_b",
        "force_on_b",
        "impulse_on_b",
        "physics_dt",
        "truncated",
        "separation",
        "friction",
        "collider_a",
        "collider_b",
    ),
    "BackendContactConfig": (
        "body_info",
        "point_info",
        "point_detail",
        "bodies",
        "body_match",
        "max_points",
    ),
}

_LEGACY_NAMES = (
    "ContactForceSummary",
    "ContactDetailedInfo",
    "ContactManifold",
    "ContactManager",
    "ContactPoint",
    "ContactBodyRef",
)


def test_contact_contract_api_version_is_two() -> None:
    """The contract is frozen at API version 2."""
    assert contract.CONTRACT_API_VERSION == 2


def test_public_exports_are_exact() -> None:
    """The package exports exactly the five frozen public names."""
    assert tuple(contract.__all__) == _EXPECTED_EXPORTS
    for name in _EXPECTED_EXPORTS:
        assert hasattr(contract, name), name


def test_records_are_frozen_slotted_dataclasses_with_exact_fields() -> None:
    """Each public record has the exact frozen field order and slots."""
    for record_name, expected in _EXPECTED_FIELDS.items():
        record_type = getattr(contract, record_name)
        assert dataclasses.is_dataclass(record_type), record_name
        assert record_type.__dataclass_params__.frozen is True, record_name
        assert tuple(field.name for field in dataclasses.fields(record_type)) == expected
        slots = getattr(record_type, "__slots__", ())
        assert tuple(slots) == expected, record_name


def test_no_legacy_contact_names_are_exported() -> None:
    """No aggregate/manifold/manager name leaks into the neutral leaf."""
    for name in _LEGACY_NAMES:
        assert not hasattr(contract, name), name


def test_backend_contract_no_longer_owns_the_raw_contact_point_type() -> None:
    """``ContactPointInfo`` is the sole canonical raw point snapshot."""
    assert not hasattr(backend_contract, "ContactManifold")
    assert not hasattr(backend_contract.Backend, "read_contact_manifold")
