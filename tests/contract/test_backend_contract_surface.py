"""Public surface of the neutral backend contract package."""

from __future__ import annotations

import dataclasses
import inspect
import json

import numpy as np

import unigym.backend_contract as contract
from unigym.backend_contract import (
    BackendCapabilities,
    ReadKind,
    ReadResult,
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


def test_capabilities_have_exactly_the_nine_frozen_bools():
    """BackendCapabilities has the nine bool fields and no legacy machinery."""
    names = tuple(field.name for field in dataclasses.fields(BackendCapabilities))
    assert len(names) == 9
    assert not hasattr(BackendCapabilities, "traits")
    assert not hasattr(BackendCapabilities, "full")
    for name in _LEGACY_NAMES:
        assert not hasattr(contract, name), name


def test_read_meta_accepts_only_json_round_trips():
    """ReadResult meta is plain JSON data that round-trips through json."""
    result = ReadResult(
        kind=ReadKind.COM_STATE,
        env_ids=np.zeros(1, dtype=np.int64),
        values={
            "position": np.zeros((1, 3), dtype=np.float64),
            "linear_velocity": np.zeros((1, 3), dtype=np.float64),
        },
        meta={"stale": False, "labels": ["a", "b"], "count": 2},
    )
    round_tripped = json.loads(json.dumps(dict(result.meta)))
    assert round_tripped == {"stale": False, "labels": ["a", "b"], "count": 2}
