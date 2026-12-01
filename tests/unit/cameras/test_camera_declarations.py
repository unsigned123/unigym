"""Camera declarations on the neutral containers (B2c-0 slice 2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from unigym.camera_contract import CameraConfig
from unigym.cameras.config import CameraConfig as LegacyCameraConfig
from unigym.props.base import PropConfig
from unigym.scenes import (
    build_scene_from_provider,
    register_scene_provider,
    restore_scene_providers,
    snapshot_scene_providers,
)
from unigym.scenes.artifacts import write_scene_json
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene
from unigym.world import Box, World


@pytest.fixture(autouse=True)
def _isolated_scene_providers():
    """Snapshot and restore the scene-provider registry around each test."""
    snapshot = snapshot_scene_providers()
    try:
        yield snapshot
    finally:
        restore_scene_providers(snapshot)


def _camera(*, name: str = "front", body: str | None = None) -> CameraConfig:
    """Build one neutral camera declaration."""
    return CameraConfig(
        name=name,
        body=body,
        position=(0.0, 0.0, 1.0),
        quaternion_wxyz=(0.0, 0.0, 0.0, 1.0),
        width=640,
        height=480,
        hfov_deg=60.0,
    )


def test_scene_cameras_default_to_empty_tuple() -> None:
    """An undeclared scene has no cameras."""
    assert Scene(name="table").cameras == ()


def test_articulation_cameras_default_to_empty_tuple() -> None:
    """An undeclared articulation has no cameras."""
    assert ArticulationConfig(name="arm").cameras == ()


def test_prop_cameras_default_to_empty_tuple() -> None:
    """An undeclared prop has no cameras."""
    assert PropConfig(name="ball", type="sphere").cameras == ()


def test_scene_positional_construction_keeps_camera_default() -> None:
    """The old seven-argument positional Scene call still works."""
    positional = Scene("table", (), (), (), (), {}, None)

    assert positional.cameras == ()
    assert positional == Scene(name="table")


def test_world_inline_preserves_cameras() -> None:
    """An inline world serves the base scene's world camera unchanged."""
    camera = _camera()
    world = World.inline(Scene(name="inline", cameras=(camera,)))

    assert world.to_scene().cameras == (camera,)


def test_world_inline_preserves_cameras_when_objects_are_added() -> None:
    """Adding dynamic objects does not drop the base scene's cameras."""
    camera = _camera()
    world = World.inline(Scene(name="inline", cameras=(camera,)))

    world.add(Box((0.1, 0.1, 0.1), name="cube"))

    assert world.to_scene().cameras == (camera,)


def test_articulation_config_preserves_declared_cameras() -> None:
    """The articulation-owned camera tuple is stored exactly as declared."""
    camera = _camera(body="base")
    config = ArticulationConfig(name="arm", cameras=(camera,))

    assert config.cameras == (camera,)


def test_prop_config_preserves_declared_cameras() -> None:
    """The prop-owned camera tuple is stored exactly as declared."""
    camera = _camera(body="base")
    config = PropConfig(name="ball", type="sphere", cameras=(camera,))

    assert config.cameras == (camera,)


def test_prop_config_construction_from_legacy_mapping_keeps_camera_default() -> None:
    """A legacy mapping without cameras still constructs with the default."""
    config = PropConfig(**{"name": "ball", "type": "sphere", "radius": 0.05})

    assert config.cameras == ()


def test_scene_provider_returns_declared_cameras_unchanged() -> None:
    """A provider's returned cameras survive scene validation untouched."""
    camera = _camera()

    def provider(params, context):
        """Return a scene with one declared camera."""
        return Scene(name="provider", cameras=(camera,))

    register_scene_provider("acme.camera_scene", provider)

    scene = build_scene_from_provider("acme.camera_scene", {})

    assert scene.cameras == (camera,)


def test_scene_equality_includes_cameras() -> None:
    """Equality now reflects the declared camera field."""
    camera = _camera()

    assert Scene(name="a", cameras=(camera,)) != Scene(name="a")


def test_scene_json_artifact_includes_cameras(tmp_path: Path) -> None:
    """The dataclass serializer emits the declared cameras as a list."""
    camera = _camera()

    declared_path = write_scene_json(tmp_path / "declared", Scene(name="table", cameras=(camera,)))
    default_path = write_scene_json(tmp_path / "default", Scene(name="table"))

    declared = json.loads(Path(declared_path).read_text())
    default = json.loads(Path(default_path).read_text())

    assert declared["cameras"][0]["name"] == "front"
    assert declared["cameras"][0]["body"] is None
    assert default["cameras"] == []


def test_old_camera_namespace_is_unchanged() -> None:
    """The legacy camera class is distinct from the neutral contract class."""
    assert LegacyCameraConfig is not CameraConfig
    assert CameraConfig.__module__ == "unigym.camera_contract.config"
