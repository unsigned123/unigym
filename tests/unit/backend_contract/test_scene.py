"""BackendScene ABC surface and frozen scene records."""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from unigym.backend_contract import BackendScene, SceneDescription, SceneEntity

_EXPECTED_ABSTRACT = {
    "name",
    "num_envs",
    "articulations",
    "props",
    "bodies",
    "sites",
    "geoms",
    "cameras",
    "contact_groups",
    "describes",
}


def test_backend_scene_is_abstract_with_exact_descriptor_surface():
    """BackendScene is abstract and exposes only inventory descriptors."""
    assert inspect.isabstract(BackendScene)
    assert BackendScene.__abstractmethods__ == _EXPECTED_ABSTRACT
    for verb in ("read", "write", "step", "on_reset", "close"):
        assert not hasattr(BackendScene, verb)


def test_scene_entity_is_frozen():
    """A scene entity record cannot be mutated."""
    entity = SceneEntity(name="arm", kind="articulation")
    with pytest.raises(dataclasses.FrozenInstanceError):
        entity.name = "other"


def test_scene_description_is_frozen():
    """A scene description record cannot be mutated."""
    description = SceneDescription(
        name="fake",
        entities=(SceneEntity(name="arm", kind="articulation"),),
    )
    assert description.entities[0].owner is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        description.name = "other"
