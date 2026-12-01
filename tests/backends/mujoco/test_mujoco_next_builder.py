"""B2b scene-builder coverage for ``mujoco_next``.

These are backend-lane tests: they exercise the private builder only through the
public ``MujocoScene.from_descriptions`` surface and prove multi-articulation,
prop, owner-map, unsupported-feature and builder-privacy behavior against real
MuJoCo compilation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backends.mujoco_next import (
    MujocoBackend,
    MujocoScene,
    UnsupportedSceneFeature,
)
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import AssetInstance, Instance, Material, Pose, Scene

ROBOT_A = """
<mujoco model="robot_a">
  <compiler angle="radian"/>
  <option timestep="0.001"/>
  <worldbody>
    <body name="robot_a" pos="0 0 0.4">
      <freejoint name="robot_a_root"/>
      <geom name="robot_a_geom" type="box" size="0.05 0.05 0.05" mass="1"/>
      <body name="robot_a_arm" pos="0 0 -0.1">
        <joint name="robot_a_joint" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="robot_a_arm_geom" type="capsule" fromto="0 0 0 0 0 -0.1"
              size="0.02" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

ROBOT_B = """
<mujoco model="robot_b">
  <compiler angle="radian"/>
  <worldbody>
    <body name="robot_b">
      <joint name="robot_b_joint" type="slide" axis="1 0 0" range="-0.2 0.2"/>
      <geom name="robot_b_geom" type="sphere" size="0.04" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""

CRATE = """
<mujoco model="crate">
  <compiler angle="radian"/>
  <worldbody>
    <body name="crate">
      <freejoint name="crate_free"/>
      <geom name="crate_geom" type="box" size="0.1 0.1 0.1" mass="2"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _two_robot_scene(tmp_path: Path) -> Scene:
    robot_a = _write(tmp_path, "robot_a.xml", ROBOT_A)
    robot_b = _write(tmp_path, "robot_b.xml", ROBOT_B)
    authoring = Scene(name="multi")
    articulations = [
        ArticulationConfig(
            name="robot_a",
            model=AssetRef(mjcf=str(robot_a)),
            root="free",
        ),
        ArticulationConfig(
            name="robot_b",
            model=AssetRef(mjcf=str(robot_b)),
            root="fixed",
        ),
    ]
    return MujocoScene.from_descriptions(authoring, articulations)


def test_multiple_articulations_and_owner_map(tmp_path: Path) -> None:
    scene = _two_robot_scene(tmp_path)
    assert scene.articulations() == ("robot_a", "robot_b")
    assert scene.props() == ()
    assert scene.bodies(articulation="robot_a") == ("robot_a", "robot_a_arm")
    assert scene.bodies(articulation="robot_b") == ("robot_b",)
    assert scene.owner_of_body("robot_a_arm") == "robot_a"
    assert scene.owner_of_body("robot_b") == "robot_b"
    assert scene.owner_of_joint("robot_a_joint") == "robot_a"
    assert scene.owner_of_joint("robot_b_joint") == "robot_b"

    backend = MujocoBackend(scene)
    try:
        assert backend.settings.physics_dt == pytest.approx(0.001)
        assert backend.articulations["robot_a"].root_body == "robot_a"
        assert backend.articulations["robot_b"].root_body is None
        position_a, _ = backend.read_joint_state(None, "robot_a")
        position_b, _ = backend.read_joint_state(None, "robot_b")
        assert position_a.shape == (1, 1)
        assert position_b.shape == (1, 1)

        backend.write_joint_state(
            None,
            "robot_a",
            ("robot_a_joint",),
            np.array([[0.3]], dtype=np.float64),
        )
        backend.write_joint_state(
            None,
            "robot_b",
            ("robot_b_joint",),
            np.array([[0.1]], dtype=np.float64),
        )
        read_a, _ = backend.read_joint_state(None, "robot_a")
        read_b, _ = backend.read_joint_state(None, "robot_b")
        np.testing.assert_array_equal(read_a, np.array([[0.3]]))
        np.testing.assert_array_equal(read_b, np.array([[0.1]]))
    finally:
        backend.close()


def test_dynamic_asset_prop_and_primitive_instance(tmp_path: Path) -> None:
    robot_b = _write(tmp_path, "robot_b.xml", ROBOT_B)
    crate = _write(tmp_path, "crate.xml", CRATE)
    authoring = Scene(
        name="props",
        materials=(Material("mat", {"rgba": [0.2, 0.4, 0.6, 1.0]}),),
        instances=(
            Instance(
                id="slab",
                generator="box",
                params={"size": (0.2, 0.3, 0.1), "material": "mat"},
                pose=Pose(xyz=(0.0, 0.0, 0.05)),
                source="test:slab",
            ),
        ),
        asset_instances=(
            AssetInstance(
                id="crate",
                asset=AssetRef(mjcf=str(crate)),
                pose=Pose(xyz=(0.5, 0.0, 0.2)),
                source="test:crate",
                kind="dynamic_rigid",
            ),
        ),
    )
    articulation = ArticulationConfig(
        name="robot_b",
        model=AssetRef(mjcf=str(robot_b)),
        root="fixed",
    )
    scene = MujocoScene.from_descriptions(authoring, [articulation])
    assert scene.props() == ("crate",)
    assert scene.owner_of_body("crate") == "crate"
    assert scene.owner_of_body("slab") is None
    assert "slab_geom" in scene.geoms()

    backend = MujocoBackend(scene)
    try:
        assert backend.capabilities.props is True
        prop = backend.props["crate"]
        assert prop.is_free is True
        assert prop.describe().body_names == ("crate",)
        position, quaternion, linear, angular = backend.read_root_state(None, "crate")
        assert position.shape == (1, 3)
        assert quaternion.shape == (1, 4)
        assert linear.shape == (1, 3)
        assert angular.shape == (1, 3)
        backend.write_root_state(
            None,
            "crate",
            np.array([[0.2, 0.3, 0.4]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        backend.on_reset(np.array([0], dtype=np.int64))
        updated, _, _, _ = backend.read_root_state(None, "crate")
        np.testing.assert_allclose(updated, np.array([[0.2, 0.3, 0.4]]), atol=1e-12)
    finally:
        backend.close()


def test_generated_native_actuators_from_actuation_groups(tmp_path: Path) -> None:
    robot_b = _write(tmp_path, "robot_b.xml", ROBOT_B)
    articulation = ArticulationConfig(
        name="robot_b",
        model=AssetRef(mjcf=str(robot_b)),
        root="fixed",
        actuation=(
            {
                "name": "drive",
                "law": "direct_torque",
                "joints": ["robot_b_joint"],
            },
        ),
    )
    scene = MujocoScene.from_descriptions(Scene(name="actuated"), [articulation])
    descriptor = scene.articulation_descriptors()["robot_b"]
    native = descriptor.native_actuators
    assert native is not None
    assert list(native) == ["robot_b__robot_b_joint__torque"]
    assert native["robot_b__robot_b_joint__torque"].target_kind == "torque"

    backend = MujocoBackend(scene)
    try:
        assert backend.capabilities.native_torque_control is True
        backend.write_native_joint_torque_target(
            None,
            "robot_b",
            ("robot_b_joint",),
            np.array([[0.5]], dtype=np.float64),
        )
        data = backend._require_data()
        torque = native["robot_b__robot_b_joint__torque"]
        np.testing.assert_allclose(data.ctrl[torque.ctrl_index], 0.5, atol=1e-12)
    finally:
        backend.close()


def _actuated_scene(
    tmp_path: Path,
    actuation: tuple[dict, ...],
) -> MujocoScene:
    robot_b = _write(tmp_path, "robot_b.xml", ROBOT_B)
    articulation = ArticulationConfig(
        name="robot_b",
        model=AssetRef(mjcf=str(robot_b)),
        root="fixed",
        actuation=actuation,
    )
    return MujocoScene.from_descriptions(Scene(name="actuated"), [articulation])


@pytest.mark.parametrize(
    ("law", "gains"),
    [
        ("standard_pd", {"kp": 20.0, "kd": 1.0}),
        ("computed_torque_pd", {"kp": 1000.0, "kd": 200.0}),
    ],
)
def test_software_laws_record_metadata_without_native_actuator(
    tmp_path: Path,
    law: str,
    gains: dict[str, float],
) -> None:
    scene = _actuated_scene(
        tmp_path,
        (
            {
                "name": "soft",
                "law": law,
                "joints": ["robot_b_joint"],
                "gains": gains,
            },
        ),
    )
    descriptor = scene.articulation_descriptors()["robot_b"]
    assert descriptor.native_actuators is None
    assert descriptor.actuator_names == ()
    assert descriptor.software_joint_names == ("robot_b_joint",)

    backend = MujocoBackend(scene)
    try:
        assert backend.articulations["robot_b"].software_joint_names == ("robot_b_joint",)
    finally:
        backend.close()


def test_native_servo_with_kp_generates_position_actuator(tmp_path: Path) -> None:
    scene = _actuated_scene(
        tmp_path,
        (
            {
                "name": "servo",
                "law": "native_servo",
                "joints": ["robot_b_joint"],
                "params": {"kp": 4.0},
            },
        ),
    )
    descriptor = scene.articulation_descriptors()["robot_b"]
    assert descriptor.software_joint_names == ()
    native = descriptor.native_actuators
    assert native is not None
    assert list(native) == ["robot_b__robot_b_joint__position"]
    assert native["robot_b__robot_b_joint__position"].target_kind == "position"


def test_native_servo_without_kp_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedSceneFeature) as error:
        _actuated_scene(
            tmp_path,
            (
                {
                    "name": "servo",
                    "law": "native_servo",
                    "joints": ["robot_b_joint"],
                },
            ),
        )
    assert error.value.field == "articulations['robot_b'].actuation['servo'].kp"
    assert "kp" in error.value.feature


def test_native_servo_with_kd_fails_fast(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedSceneFeature) as error:
        _actuated_scene(
            tmp_path,
            (
                {
                    "name": "servo",
                    "law": "native_servo",
                    "joints": ["robot_b_joint"],
                    "params": {"kp": 4.0, "kd": 1.0},
                },
            ),
        )
    assert error.value.field == "articulations['robot_b'].actuation['servo'].kd"
    assert "kd" in error.value.feature


def test_unsupported_scene_features_fail_with_field_and_feature(tmp_path: Path) -> None:
    robot_b = _write(tmp_path, "robot_b.xml", ROBOT_B)
    articulation = ArticulationConfig(
        name="robot_b",
        model=AssetRef(mjcf=str(robot_b)),
        root="fixed",
    )

    welded = ArticulationConfig(
        name="robot_b",
        model=AssetRef(mjcf=str(robot_b)),
        root="welded",
    )
    with pytest.raises(UnsupportedSceneFeature) as welded_error:
        MujocoScene.from_descriptions(Scene(name="welded"), [welded])
    assert welded_error.value.field == "articulations['robot_b'].root"
    assert "welded" in welded_error.value.feature

    urdf = ArticulationConfig(
        name="robot_b",
        model=AssetRef(urdf=str(tmp_path / "robot.urdf")),
        root="fixed",
    )
    with pytest.raises(UnsupportedSceneFeature) as urdf_error:
        MujocoScene.from_descriptions(Scene(name="urdf"), [urdf])
    assert urdf_error.value.field == "articulations['robot_b'].model"
    assert "asset format" in urdf_error.value.feature

    room = Instance(
        id="room",
        generator="room_shell",
        params={
            "width": 2.0,
            "depth": 2.0,
            "height": 1.0,
            "wall_material": "mat",
            "floor_material": "mat",
        },
        pose=Pose(),
        source="test:room",
    )
    with pytest.raises(UnsupportedSceneFeature) as generator_error:
        MujocoScene.from_descriptions(
            Scene(
                name="room",
                materials=(Material("mat", {"rgba": [1, 1, 1, 1]}),),
                instances=(room,),
            ),
            [articulation],
        )
    assert generator_error.value.field == "instances['room'].generator"
    assert "room_shell" in generator_error.value.feature

    from unigym.scenes.scene_ir import Slot

    slot = Slot(id="surface", frame="world", extent=(1.0, 1.0))
    with pytest.raises(UnsupportedSceneFeature) as slot_error:
        MujocoScene.from_descriptions(Scene(name="slot", slots=(slot,)), [articulation])
    assert slot_error.value.field == "slots"


def test_builder_stays_private() -> None:
    import unigym.backends.mujoco_next as package
    from unigym.backends.mujoco_next import _builder

    assert "_MjSpecBuilder" not in package.__all__
    assert not hasattr(package, "_MjSpecBuilder")
    assert _builder.__all__ == []
    assert hasattr(_builder, "_MjSpecBuilder")
    with pytest.raises(ImportError):
        from unigym.backends.mujoco_next import _MjSpecBuilder  # noqa: F401
