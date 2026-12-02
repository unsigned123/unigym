"""Declared-camera builder coverage for the ``mujoco_next`` backend."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import BackendInvariantError, UnknownEntityError
from unigym.backends.mujoco_next import MujocoScene, UnsupportedSceneFeature
from unigym.backends.mujoco_next.camera import MujocoCameraDescriptor
from unigym.camera_contract import CameraConfig, CameraStream
from unigym.core.quat import camera_isaac_to_mujoco
from unigym.props.base import PropConfig
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

ROBOT = """
<mujoco model="camera_robot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="torso" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom name="torso_geom" type="box" size="0.08 0.08 0.08" mass="2"/>
      <body name="head" pos="0 0 0.2">
        <joint name="neck" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="head_geom" type="sphere" size="0.05" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

OTHER_ROBOT = """
<mujoco model="other_robot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="other" pos="1 0 0.2">
      <joint name="other_joint" type="slide" axis="1 0 0" range="-1 1"/>
      <geom name="other_geom" type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

PEDESTAL = """
<mujoco model="camera_pedestal">
  <compiler angle="radian"/>
  <worldbody>
    <body name="pedestal" pos="0 0 0.2">
      <joint name="pedestal_hinge" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom name="pedestal_geom" type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

ASSET_CAMERA_ROBOT = """
<mujoco model="asset_camera_robot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="torso" pos="0 0 0.5">
      <joint name="torso_joint" type="hinge" axis="0 1 0" range="-1 1"/>
      <geom name="torso_geom" type="box" size="0.08 0.08 0.08" mass="2"/>
      <camera name="asset_cam" pos="0 0 0.1" xyaxes="0 1 0 -1 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _camera(
    *,
    name: str = "front",
    body: str | None = None,
    streams: tuple[CameraStream, ...] = ("rgb",),
    width: int = 64,
    height: int = 48,
    hfov_deg: float = 90.0,
    position: tuple[float, float, float] = (1.0, 0.0, 0.5),
) -> CameraConfig:
    return CameraConfig(
        name=name,
        body=body,
        position=position,
        quaternion_wxyz=(0.0, 0.0, 0.0, 1.0),
        width=width,
        height=height,
        hfov_deg=hfov_deg,
        streams=streams,
    )


def _robot(tmp_path: Path, *, name: str = "arm", xml: str = ROBOT) -> ArticulationConfig:
    return ArticulationConfig(
        name=name,
        model=AssetRef(mjcf=str(_write(tmp_path, f"{name}.xml", xml))),
        root="free" if name == "arm" else "fixed",
    )


def _pedestal_prop(tmp_path: Path, *, camera: CameraConfig | None = None) -> PropConfig:
    return PropConfig(
        name="pedestal",
        type="articulation",
        asset=str(_write(tmp_path, "pedestal.xml", PEDESTAL)),
        joints={"pedestal_hinge": {"mode": "passive"}},
        cameras=() if camera is None else (camera,),
    )


def _camera_object_id(model: mujoco.MjModel, name: str) -> int:
    return int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_CAMERA), name))


def _body_object_id(model: mujoco.MjModel, name: str) -> int:
    return int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_BODY), name))


def test_world_camera_descriptor_and_compiled_orientation(tmp_path: Path) -> None:
    camera = _camera(width=80, height=60, hfov_deg=75.0)
    scene = MujocoScene.from_descriptions(
        Scene(name="world_camera", cameras=(camera,)),
        [_robot(tmp_path)],
    )

    descriptor = scene.get_camera("front")
    assert descriptor.owner == "world"
    assert descriptor.owner_name is None
    assert descriptor.mount_body is None
    assert descriptor.streams == ("rgb",)
    assert scene.camera_descriptors() == {"front": descriptor}
    assert scene.owner_of_camera("front") is None
    assert "front" in scene.cameras()

    model = scene.model
    camera_id = _camera_object_id(model, "front")
    assert descriptor.camera_id == camera_id
    np.testing.assert_allclose(model.cam_pos[camera_id], camera.position)
    np.testing.assert_allclose(
        model.cam_quat[camera_id],
        camera_isaac_to_mujoco(np.asarray(camera.quaternion_wxyz, dtype=np.float64)),
    )
    expected_fovy = math.degrees(
        2.0
        * math.atan(
            math.tan(math.radians(camera.hfov_deg) / 2.0)
            * float(camera.height)
            / float(camera.width)
        )
    )
    assert float(model.cam_fovy[camera_id]) == pytest.approx(expected_fovy)


def test_articulation_camera_mounts_a_nested_body(tmp_path: Path) -> None:
    camera = _camera(body="head", name="head_cam", position=(0.0, 0.0, 0.1))
    articulation = ArticulationConfig(
        name="arm",
        model=AssetRef(mjcf=str(_write(tmp_path, "arm.xml", ROBOT))),
        root="free",
        cameras=(camera,),
    )
    scene = MujocoScene.from_descriptions(Scene(name="body_camera"), [articulation])

    descriptor = scene.get_camera("head_cam")
    assert descriptor.owner == "articulation"
    assert descriptor.owner_name == "arm"
    assert descriptor.mount_body == "head"
    assert scene.owner_of_camera("head_cam") == "arm"
    model = scene.model
    assert int(model.cam_bodyid[descriptor.camera_id]) == _body_object_id(model, "head")
    np.testing.assert_allclose(model.cam_pos[descriptor.camera_id], camera.position)


def test_prop_camera_mounts_a_prop_body(tmp_path: Path) -> None:
    camera = _camera(body="pedestal", name="pedestal_cam")
    prop = _pedestal_prop(tmp_path, camera=camera)
    scene = MujocoScene.from_descriptions(
        Scene(name="prop_camera"),
        [_robot(tmp_path)],
        props=[prop],
    )

    descriptor = scene.get_camera("pedestal_cam")
    assert descriptor.owner == "prop"
    assert descriptor.owner_name == "pedestal"
    assert descriptor.mount_body == "pedestal"
    assert scene.owner_of_camera("pedestal_cam") == "pedestal"
    model = scene.model
    assert int(model.cam_bodyid[descriptor.camera_id]) == _body_object_id(model, "pedestal")


def test_camera_unknown_body_fails_with_the_owner_body_list(tmp_path: Path) -> None:
    camera = _camera(body="missing", name="bad_cam")
    articulation = ArticulationConfig(
        name="arm",
        model=AssetRef(mjcf=str(_write(tmp_path, "arm.xml", ROBOT))),
        root="free",
        cameras=(camera,),
    )

    with pytest.raises(UnsupportedSceneFeature) as error:
        MujocoScene.from_descriptions(Scene(name="missing_body"), [articulation])

    assert error.value.field == "articulations['arm'].cameras[0]"
    assert error.value.feature == "camera mount"
    message = str(error.value)
    assert "missing" in message
    assert "torso" in message
    assert "head" in message


def test_cross_owner_camera_mount_is_rejected(tmp_path: Path) -> None:
    first = ArticulationConfig(
        name="arm",
        model=AssetRef(mjcf=str(_write(tmp_path, "arm.xml", ROBOT))),
        root="free",
        cameras=(_camera(body="other", name="cross_cam"),),
    )
    second = ArticulationConfig(
        name="other",
        model=AssetRef(mjcf=str(_write(tmp_path, "other.xml", OTHER_ROBOT))),
        root="fixed",
    )

    with pytest.raises(UnsupportedSceneFeature) as error:
        MujocoScene.from_descriptions(Scene(name="cross"), [first, second])

    assert error.value.field == "articulations['arm'].cameras[0]"
    assert error.value.feature == "camera mount"
    message = str(error.value)
    assert "other" in message
    assert "torso" in message


def test_depth_only_camera_is_rejected(tmp_path: Path) -> None:
    camera = _camera(streams=("depth",))
    with pytest.raises(UnsupportedSceneFeature) as error:
        MujocoScene.from_descriptions(
            Scene(name="depth_only", cameras=(camera,)),
            [_robot(tmp_path)],
        )

    assert error.value.field == "scene.cameras[0]"
    assert error.value.feature == "depth-only camera stream"
    assert "CameraFrame.rgb is required" in str(error.value)


def test_rgb_depth_camera_keeps_both_declared_streams(tmp_path: Path) -> None:
    camera = _camera(streams=("rgb", "depth"))
    scene = MujocoScene.from_descriptions(
        Scene(name="rgb_depth", cameras=(camera,)),
        [_robot(tmp_path)],
    )

    assert scene.get_camera("front").streams == ("rgb", "depth")


@pytest.mark.parametrize("collision", ["world-vs-body", "world-vs-asset", "body-vs-prop"])
def test_duplicate_camera_names_are_rejected(tmp_path: Path, collision: str) -> None:
    robot_camera = _camera(body="torso", name="shared")
    camera = _camera(name="shared")
    if collision == "world-vs-body":
        articulation = ArticulationConfig(
            name="arm",
            model=AssetRef(mjcf=str(_write(tmp_path, "arm.xml", ROBOT))),
            root="free",
            cameras=(robot_camera,),
        )
        scene = Scene(name="duplicate", cameras=(camera,))
        props: list[PropConfig] = []
    elif collision == "world-vs-asset":
        articulation = ArticulationConfig(
            name="arm",
            model=AssetRef(mjcf=str(_write(tmp_path, "asset.xml", ASSET_CAMERA_ROBOT))),
            root="fixed",
        )
        scene = Scene(name="duplicate", cameras=(_camera(name="asset_cam"),))
        props = []
    else:
        articulation = ArticulationConfig(
            name="arm",
            model=AssetRef(mjcf=str(_write(tmp_path, "arm.xml", ROBOT))),
            root="free",
            cameras=(robot_camera,),
        )
        scene = Scene(name="duplicate")
        props = [_pedestal_prop(tmp_path, camera=_camera(body="pedestal", name="shared"))]

    with pytest.raises(UnsupportedSceneFeature) as error:
        MujocoScene.from_descriptions(scene, [articulation], props=props)

    assert error.value.field == "scene"
    assert error.value.feature == "duplicate camera names after attachment"
    assert "shared" in str(error.value) or "asset_cam" in str(error.value)


def test_undeclared_scene_keeps_asset_camera_inventory(tmp_path: Path) -> None:
    articulation = ArticulationConfig(
        name="arm",
        model=AssetRef(mjcf=str(_write(tmp_path, "asset.xml", ASSET_CAMERA_ROBOT))),
        root="fixed",
    )
    scene = MujocoScene.from_descriptions(Scene(name="asset_only"), [articulation])

    assert scene.camera_descriptors() == {}
    assert scene.cameras() == ("asset_cam",)
    assert scene.owner_of_camera("asset_cam") == "arm"
    with pytest.raises(UnknownEntityError) as error:
        scene.get_camera("asset_cam")
    assert error.value.entity_kind == "camera"
    with pytest.raises(UnknownEntityError):
        scene.owner_of_camera("nope")


def test_scene_rejects_a_descriptor_with_a_wrong_compiled_id(tmp_path: Path) -> None:
    scene = MujocoScene.from_descriptions(
        Scene(name="guard", cameras=(_camera(),)),
        [_robot(tmp_path)],
    )
    descriptor = scene.get_camera("front")
    wrong = MujocoCameraDescriptor(
        name=descriptor.name,
        camera_id=descriptor.camera_id + 1,
        owner=descriptor.owner,
        owner_name=descriptor.owner_name,
        mount_body=descriptor.mount_body,
        width=descriptor.width,
        height=descriptor.height,
        hfov_deg=descriptor.hfov_deg,
        near_clip=descriptor.near_clip,
        far_clip=descriptor.far_clip,
        streams=descriptor.streams,
    )

    with pytest.raises(BackendInvariantError) as error:
        MujocoScene(
            model=scene.model,
            name=scene.name,
            articulations=scene.articulation_descriptors(),
            props=scene.prop_descriptors(),
            camera_descriptors={"front": wrong},
        )

    assert "compiled id" in str(error.value)


def test_camera_descriptor_rejects_missing_rgb_and_wrong_world_mount() -> None:
    with pytest.raises(BackendInvariantError, match="contain 'rgb'"):
        MujocoCameraDescriptor(
            name="depth",
            camera_id=0,
            owner="world",
            owner_name=None,
            mount_body=None,
            width=1,
            height=1,
            hfov_deg=90.0,
            near_clip=0.1,
            far_clip=10.0,
            streams=("depth",),
        )
    with pytest.raises(BackendInvariantError, match="world camera"):
        MujocoCameraDescriptor(
            name="world",
            camera_id=0,
            owner="world",
            owner_name="arm",
            mount_body=None,
            width=1,
            height=1,
            hfov_deg=90.0,
            near_clip=0.1,
            far_clip=10.0,
            streams=("rgb",),
        )
