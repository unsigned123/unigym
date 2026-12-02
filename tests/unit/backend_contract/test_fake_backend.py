"""Pure helper behavior of the backend-contract fake."""

from __future__ import annotations

import numpy as np
import pytest

from tests._support.fakes.backend_contract import (
    ARTICULATION_BODIES,
    ARTICULATION_NAME,
    ARTICULATION_SITES,
    FakeArticulation,
    FakeProp,
    FakeScene,
    JOINTED_PROP_BODIES,
    JOINTED_PROP_JOINTS,
    JOINTED_PROP_NAME,
    PROP_NAME,
    make_backend,
)
from unigym.backend_contract import (
    BackendCapabilities,
    BackendInvariantError,
)


def test_fake_articulation_round_trips_declared_order():
    """Name-to-vector and vector-to-name translations round-trip."""
    articulation = FakeArticulation()
    vector = articulation.to_joint_vector({"elbow": 2.0, "shoulder": 1.0})
    np.testing.assert_array_equal(vector, np.array([1.0, 2.0]))
    assert articulation.from_joint_vector(vector) == {
        "shoulder": 1.0,
        "elbow": 2.0,
    }


def test_fake_articulation_resolves_declared_order_indices():
    """Joint name resolution returns indices into declared joint order."""
    articulation = FakeArticulation()
    indices = articulation.resolve_joint_indices(("elbow", "shoulder"))
    np.testing.assert_array_equal(indices, np.array([1, 0], dtype=np.int64))


def test_fake_articulation_descriptors():
    """The fake articulation has zero default joint positions and symmetric pi limits."""
    articulation = FakeArticulation()
    np.testing.assert_array_equal(articulation.default_joint_positions, np.zeros(2))
    limits = articulation.joint_limits
    assert limits is not None
    lower, upper = limits
    np.testing.assert_array_equal(lower, np.full(2, -np.pi))
    np.testing.assert_array_equal(upper, np.full(2, np.pi))


def test_fake_prop_description():
    """The fake prop is a free sphere with one body."""
    prop = FakeProp()
    description = prop.describe()
    assert description.name == PROP_NAME
    assert description.kind == "sphere"
    assert description.is_free is True
    assert description.body_names == ("ball",)


def test_fake_jointed_prop_description():
    """The fake drawer prop is anchored and exposes one slide joint."""
    prop = FakeProp(
        name=JOINTED_PROP_NAME,
        kind="articulation",
        is_free=False,
        body_names=JOINTED_PROP_BODIES,
        joint_names=JOINTED_PROP_JOINTS,
    )
    description = prop.describe()
    assert description.name == JOINTED_PROP_NAME
    assert description.kind == "articulation"
    assert description.is_free is False
    assert description.body_names == JOINTED_PROP_BODIES
    assert description.joint_names == JOINTED_PROP_JOINTS


def test_fake_scene_inventory():
    """The fake scene lists one arm and one rigid plus one jointed prop."""
    scene = FakeScene()
    assert scene.articulations() == (ARTICULATION_NAME,)
    assert scene.props() == (PROP_NAME, JOINTED_PROP_NAME)
    assert scene.bodies(articulation=ARTICULATION_NAME) == ARTICULATION_BODIES
    assert scene.bodies(prop=PROP_NAME) == ("ball",)
    assert scene.bodies(prop=JOINTED_PROP_NAME) == JOINTED_PROP_BODIES
    assert scene.sites(articulation=ARTICULATION_NAME) == ARTICULATION_SITES
    names = {entity.name for entity in scene.describes().entities}
    assert {
        ARTICULATION_NAME,
        PROP_NAME,
        JOINTED_PROP_NAME,
        *ARTICULATION_BODIES,
        *JOINTED_PROP_BODIES,
    } <= names


def test_fake_backend_props_empty_when_capability_false():
    """A backend without the props capability exposes no prop descriptors."""
    backend = make_backend(1, BackendCapabilities(props=False))
    try:
        assert backend.props == {}
        assert backend.scene.props() == ()
    finally:
        backend.close()


def test_fake_backend_rejects_unsupported_capability():
    """The fake refuses a capability it does not implement."""
    with pytest.raises(BackendInvariantError) as excinfo:
        make_backend(1, BackendCapabilities(camera_read=True))
    assert "camera_read" in str(excinfo.value)


@pytest.mark.parametrize(
    "capability",
    [
        "contact_body_read",
        "contact_read",
        "contact_detail_read",
        "contact_moment_read",
        "contact_constraint_read",
        "contact_wrench_read",
    ],
)
def test_fake_backend_rejects_every_contact_capability(capability: str) -> None:
    """The fake cannot silently claim any contact read level."""
    with pytest.raises(BackendInvariantError) as excinfo:
        make_backend(1, BackendCapabilities(**{capability: True}))
    assert capability in str(excinfo.value)
