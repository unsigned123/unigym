"""BackendProp ABC surface, PropKind and frozen prop description."""

from __future__ import annotations

import dataclasses
import inspect
import typing

import pytest

from unigym.backend_contract import BackendProp, PropDescription, PropKind

_EXPECTED_ABSTRACT = {
    "name",
    "kind",
    "is_free",
    "body_names",
    "joint_names",
    "actuator_names",
    "describe",
}


def test_backend_prop_is_abstract_with_exact_descriptor_surface():
    """BackendProp is abstract and exposes descriptors only."""
    assert inspect.isabstract(BackendProp)
    assert BackendProp.__abstractmethods__ == _EXPECTED_ABSTRACT
    for verb in ("read", "write", "step", "on_reset", "close"):
        assert not hasattr(BackendProp, verb)


def test_prop_kind_covers_the_frozen_vocabulary():
    """PropKind is the declared five-kind literal vocabulary."""
    assert set(typing.get_args(PropKind)) == {
        "rigid",
        "sphere",
        "articulation",
        "free_articulation",
        "usd",
    }


def test_prop_description_is_frozen_and_json_serializable_fields():
    """A prop description is an immutable neutral record."""
    description = PropDescription(
        name="ball",
        kind="sphere",
        is_free=True,
        body_names=("ball",),
        joint_names=(),
        actuator_names=(),
    )
    assert description.kind == "sphere"
    with pytest.raises(dataclasses.FrozenInstanceError):
        description.name = "other"
