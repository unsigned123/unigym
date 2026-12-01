"""Conformance slice for the mujoco_next backend over the neutral contract.

This is the backend-local counterpart of
``tests/conformance/test_backend_contract_fake.py``.  Conformance itself stays
simulator-free (``docs/testing.md``), so the same cases are proved here against
a tiny real ``MjModel``: descriptor mapping, joint/root/body reads, joint
state and native/soft control writes, ``step``, ``on_reset``, capability
gating, close and post-close.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import (
    BackendCapabilities,
    BackendClosedError,
    BackendInvariantError,
    CapabilityNotSupported,
    InvalidBackendRequest,
    UnknownEntityError,
)
from unigym.backends.mujoco_next import MujocoBackend, MujocoScene
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_backend.xml"
ARTICULATION = "base"
JOINT_NAMES = ("shoulder", "prism", "roll")
NATIVE_POSITION = "shoulder_position"
NATIVE_VELOCITY = "prism_velocity"
NATIVE_TORQUE = "roll_motor"
ROOT_BODY = "base"

FIXED_ROOT_XML = """
<mujoco model="fixed_backend">
  <compiler angle="radian"/>
  <option timestep="0.001"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <joint name="hinge" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom name="base_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor" joint="hinge"/>
  </actuator>
</mujoco>
"""

ACTIVE_ACTUATOR_XML = """
<mujoco model="active_actuator_backend">
  <compiler angle="radian"/>
  <option timestep="0.001"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <joint name="hinge" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom name="base_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <actuator>
    <general name="motor" joint="hinge" dyntype="filter" dynprm="0.1"/>
  </actuator>
</mujoco>
"""


GEARED_XML = """
<mujoco model="geared_backend">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base">
      <joint name="hinge" type="hinge" axis="0 0 1"/>
      <geom name="base_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pos" joint="hinge" kp="10" gear="2" ctrlrange="-1 1"/>
    <motor name="mot" joint="hinge" gear="4" ctrlrange="-5 5"/>
  </actuator>
</mujoco>
"""

SOFT_ONLY_XML = """
<mujoco model="soft_only_backend">
  <compiler angle="radian"/>
  <option timestep="0.001"/>
  <worldbody>
    <body name="base" pos="0 0 0.2">
      <joint name="hinge" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom name="base_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _load_fixture() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(FIXTURE.read_text(encoding="utf-8"))


def _scene_from_xml(
    xml: str,
    tmp_path: Path,
    *,
    root: str = "free",
    articulation: str = ARTICULATION,
) -> MujocoScene:
    path = tmp_path / "model.xml"
    path.write_text(xml, encoding="utf-8")
    authoring = Scene(name="mujoco_next")
    config = ArticulationConfig(
        name=articulation,
        model=AssetRef(mjcf=str(path)),
        root=root,
    )
    return MujocoScene.from_descriptions(authoring, [config])


def _scene_from_fixture(tmp_path: Path, *, root: str = "free") -> MujocoScene:
    return _scene_from_xml(
        FIXTURE.read_text(encoding="utf-8"),
        tmp_path,
        root=root,
    )


def _object_id(model: mujoco.MjModel, objtype: int, name: str) -> int:
    return int(mujoco.mj_name2id(model, objtype, name))


def _joint_qpos_address(model: mujoco.MjModel, name: str) -> int:
    joint = _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name)
    return int(model.jnt_qposadr[joint])


def _joint_dof_address(model: mujoco.MjModel, name: str) -> int:
    joint = _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name)
    return int(model.jnt_dofadr[joint])


@pytest.fixture
def model() -> mujoco.MjModel:
    return _load_fixture()


@pytest.fixture
def scene(tmp_path: Path) -> MujocoScene:
    return _scene_from_fixture(tmp_path)


@pytest.fixture
def backend(scene: MujocoScene) -> Iterator[MujocoBackend]:
    instance = MujocoBackend(scene)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def direct(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return data


def test_descriptors_match_the_mj_model(backend: MujocoBackend, model: mujoco.MjModel) -> None:
    assert backend.settings.name == "mujoco_next"
    assert backend.settings.num_envs == 1
    assert backend.settings.physics_dt == float(model.opt.timestep)
    assert backend.capabilities == BackendCapabilities(
        multi_env=True,
        state_write=True,
        native_position_control=True,
        native_velocity_control=True,
        native_torque_control=True,
        soft_torque_control=True,
        jacobian_read=True,
        geometry_read=True,
    )
    assert backend.props == {}

    scene = backend.scene
    assert scene.name == "mujoco_next"
    assert scene.articulations() == (ARTICULATION,)
    assert scene.props() == ()
    assert scene.bodies() == ("base", "arm", "slider", "wrist")
    assert scene.bodies(articulation=ARTICULATION) == ("base", "arm", "slider", "wrist")
    assert scene.sites() == ("probe",)
    assert scene.sites(articulation=ARTICULATION) == ("probe",)
    assert scene.geoms() == ("floor", "base_geom", "arm_geom", "slider_geom", "wrist_geom")
    assert scene.geoms(articulation=ARTICULATION) == (
        "base_geom",
        "arm_geom",
        "slider_geom",
        "wrist_geom",
    )
    assert scene.cameras() == ("side",)
    assert scene.contact_groups() == ()

    articulation = backend.articulations[ARTICULATION]
    assert articulation.name == ARTICULATION
    assert articulation.joint_names == JOINT_NAMES
    assert articulation.root_body == ROOT_BODY

    expected_default = np.array(
        [model.qpos0[_joint_qpos_address(model, name)] for name in JOINT_NAMES],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(articulation.default_joint_positions, expected_default)

    native = articulation.native_actuators
    assert native is not None
    assert set(native) == {NATIVE_POSITION, NATIVE_VELOCITY, NATIVE_TORQUE}
    position = native[NATIVE_POSITION]
    assert position.name == NATIVE_POSITION
    assert position.joint_name == "shoulder"
    assert position.target_kind == "position"
    assert position.ctrl_index == _object_id(
        model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), NATIVE_POSITION
    )
    assert position.gear == pytest.approx(1.0)
    assert position.ctrl_range == pytest.approx((-1.2, 0.7))
    velocity = native[NATIVE_VELOCITY]
    assert velocity.joint_name == "prism"
    assert velocity.target_kind == "velocity"
    torque = native[NATIVE_TORQUE]
    assert torque.joint_name == "roll"
    assert torque.target_kind == "torque"
    lower = np.array(
        [
            model.jnt_range[_object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name), 0]
            for name in JOINT_NAMES
        ]
    )
    upper = np.array(
        [
            model.jnt_range[_object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name), 1]
            for name in JOINT_NAMES
        ]
    )
    limits = articulation.joint_limits
    assert limits is not None
    np.testing.assert_array_equal(limits[0], lower)
    np.testing.assert_array_equal(limits[1], upper)

    np.testing.assert_array_equal(
        articulation.resolve_joint_indices(("roll", "shoulder")),
        np.array([2, 0], dtype=np.int64),
    )
    vector = articulation.to_joint_vector({"roll": 3.0, "shoulder": 1.0})
    np.testing.assert_array_equal(vector, np.array([1.0, 0.0, 3.0]))
    assert articulation.from_joint_vector(vector) == {
        "shoulder": 1.0,
        "prism": 0.0,
        "roll": 3.0,
    }

    description = scene.describes()
    entities = {(entity.name, entity.kind): entity.owner for entity in description.entities}
    assert entities[(ARTICULATION, "articulation")] is None
    assert entities[("arm", "body")] == ARTICULATION
    assert entities[("floor", "geom")] is None
    assert entities[("wrist_geom", "geom")] == ARTICULATION
    assert entities[("probe", "site")] == ARTICULATION
    assert entities[("side", "camera")] == ARTICULATION


def test_reads_match_direct_mjdata(
    backend: MujocoBackend, model: mujoco.MjModel, direct: mujoco.MjData
) -> None:
    qpos_addresses = [_joint_qpos_address(model, name) for name in JOINT_NAMES]
    dof_addresses = [_joint_dof_address(model, name) for name in JOINT_NAMES]

    position, velocity = backend.read_articulation_joint_state(None, ARTICULATION)
    assert position.dtype == np.dtype(np.float64)
    assert position.flags["C_CONTIGUOUS"]
    assert position.shape == (1, len(JOINT_NAMES))
    np.testing.assert_array_equal(position[0], direct.qpos[qpos_addresses])
    np.testing.assert_array_equal(velocity[0], direct.qvel[dof_addresses])

    root_position, root_quaternion, root_linear, root_angular = backend.read_root_state(
        None, ARTICULATION
    )
    for array in (root_position, root_quaternion, root_linear, root_angular):
        assert array.dtype == np.dtype(np.float64)
        assert array.flags["C_CONTIGUOUS"]
    root_body = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), ROOT_BODY)
    np.testing.assert_array_equal(root_position[0], direct.xpos[root_body])
    np.testing.assert_array_equal(root_quaternion[0], direct.xquat[root_body])
    np.testing.assert_array_equal(root_linear[0], direct.qvel[0:3])
    assert root_quaternion[0, 0] == pytest.approx(1.0)

    for body in ("base", "arm", "slider", "wrist"):
        body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), body)
        body_position, body_quaternion = backend.read_body_pose(None, ARTICULATION, body)
        assert body_position.shape == (1, 3)
        assert body_quaternion.shape == (1, 4)
        for array in (body_position, body_quaternion):
            assert array.dtype == np.dtype(np.float64)
            assert array.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(body_position[0], direct.xpos[body_id])
        np.testing.assert_array_equal(body_quaternion[0], direct.xquat[body_id])


def test_read_articulation_joint_state_preserves_request_order(
    backend: MujocoBackend, model: mujoco.MjModel, direct: mujoco.MjData
) -> None:
    position, _ = backend.read_articulation_joint_state(None, ARTICULATION, ("roll", "shoulder"))
    np.testing.assert_array_equal(
        position,
        np.array(
            [
                [
                    direct.qpos[_joint_qpos_address(model, "roll")],
                    direct.qpos[_joint_qpos_address(model, "shoulder")],
                ]
            ]
        ),
    )


def test_env_ids_accept_none_zero_and_empty_for_a_multi_env_capable_backend(
    backend: MujocoBackend,
) -> None:
    """An N=1 backend that declares ``multi_env`` accepts ``None``/``[0]``/``[]``."""
    assert backend.read_articulation_joint_state(None, ARTICULATION)[0].shape == (
        1,
        len(JOINT_NAMES),
    )
    assert backend.read_articulation_joint_state([0], ARTICULATION)[0].shape == (
        1,
        len(JOINT_NAMES),
    )
    assert backend.read_articulation_joint_state([], ARTICULATION)[0].shape == (
        0,
        len(JOINT_NAMES),
    )
    for bad in ([0, 0], [1], [-1]):
        with pytest.raises(InvalidBackendRequest):
            backend.read_articulation_joint_state(bad, ARTICULATION)
    backend.on_reset(np.empty(0, dtype=np.int64))
    with pytest.raises(InvalidBackendRequest):
        backend.on_reset(np.array([0, 0], dtype=np.int64))


def test_write_articulation_joint_state_subset_uses_request_order(
    backend: MujocoBackend,
) -> None:
    backend.write_articulation_joint_state(
        None,
        ARTICULATION,
        ("roll", "shoulder"),
        np.array([[0.2, 0.1]], dtype=np.float64),
        np.array([[0.3, 0.4]], dtype=np.float64),
    )
    position, velocity = backend.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(position[0], np.array([0.1, 0.05, 0.2]))
    np.testing.assert_array_equal(velocity[0], np.array([0.4, 0.0, 0.3]))


def test_write_articulation_joint_state_roundtrip_and_on_reset_derived_state(
    backend: MujocoBackend, model: mujoco.MjModel, direct: mujoco.MjData
) -> None:
    stale_body, _ = backend.read_body_pose(None, ARTICULATION, "slider")
    position = np.array([[0.1, -0.02, 0.3]], dtype=np.float64)
    velocity = np.array([[0.5, 0.1, -0.2]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, position, velocity)

    read_position, read_velocity = backend.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(read_position, position)
    np.testing.assert_array_equal(read_velocity, velocity)

    after_write, _ = backend.read_body_pose(None, ARTICULATION, "slider")
    np.testing.assert_array_equal(after_write, stale_body)

    backend.on_reset(np.array([0], dtype=np.int64))
    for index, name in enumerate(JOINT_NAMES):
        direct.qpos[_joint_qpos_address(model, name)] = position[0, index]
        direct.qvel[_joint_dof_address(model, name)] = velocity[0, index]
    mujoco.mj_forward(model, direct)
    fresh_body, fresh_quaternion = backend.read_body_pose(None, ARTICULATION, "slider")
    slider_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), "slider")
    np.testing.assert_allclose(fresh_body[0], direct.xpos[slider_id], atol=1e-12)
    np.testing.assert_allclose(fresh_quaternion[0], direct.xquat[slider_id], atol=1e-12)
    after_reset, _ = backend.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(after_reset, position)


def test_write_root_state_normalizes_quaternion_and_requires_on_reset(
    backend: MujocoBackend,
) -> None:
    stale_position, stale_quaternion, _, _ = backend.read_root_state(None, ARTICULATION)
    position = np.array([[0.25, -0.5, 0.75]], dtype=np.float64)
    quaternion = np.array([[0.0, 3.0, 0.0, 0.0]], dtype=np.float64)
    linear = np.array([[0.5, 0.1, -0.2]], dtype=np.float64)
    angular = np.array([[0.3, -0.4, 0.5]], dtype=np.float64)

    backend.write_root_state(None, ARTICULATION, position, quaternion, linear, angular)

    # write_root_state writes raw qpos/qvel and never forwards, so derived pose
    # reads stay stale until on_reset.
    stale_after, stale_quaternion_after, _, _ = backend.read_root_state(None, ARTICULATION)
    np.testing.assert_array_equal(stale_after, stale_position)
    np.testing.assert_array_equal(stale_quaternion_after, stale_quaternion)

    backend.on_reset(np.array([0], dtype=np.int64))

    read_position, read_quaternion, read_linear, read_angular = backend.read_root_state(
        None, ARTICULATION
    )
    np.testing.assert_allclose(read_position, position, atol=1e-12)
    np.testing.assert_allclose(
        read_quaternion,
        np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float64),
        atol=1e-12,
    )
    np.testing.assert_allclose(read_linear, linear, atol=1e-12)
    np.testing.assert_allclose(read_angular, angular, atol=1e-12)


def test_write_root_state_validates_inputs(backend: MujocoBackend) -> None:
    zero3 = np.zeros((1, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    with pytest.raises(InvalidBackendRequest) as zero_quaternion:
        backend.write_root_state(None, ARTICULATION, zero3, np.zeros((1, 4)), zero3, zero3)
    assert "quaternion_wxyz" in str(zero_quaternion.value)

    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(None, ARTICULATION, np.zeros((1, 2)), identity, zero3, zero3)
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            None,
            ARTICULATION,
            zero3.astype(np.float32),
            identity,
            zero3,
            zero3,
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            None,
            ARTICULATION,
            zero3,
            np.tile(identity, (1, 2))[:, ::2],
            zero3,
            zero3,
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            None,
            ARTICULATION,
            zero3,
            identity,
            np.full((1, 3), np.nan, dtype=np.float64),
            zero3,
        )
    with pytest.raises(UnknownEntityError):
        backend.write_root_state(None, "missing", zero3, identity, zero3, zero3)


def test_write_native_position_and_velocity_targets_write_ctrl(
    backend: MujocoBackend, model: mujoco.MjModel
) -> None:
    backend.write_native_joint_position_target(
        None, ARTICULATION, ("shoulder",), np.array([[0.25]], dtype=np.float64)
    )
    backend.write_native_joint_velocity_target(
        None, ARTICULATION, ("prism",), np.array([[-0.3]], dtype=np.float64)
    )
    data = backend._require_datas()[0]
    shoulder = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), NATIVE_POSITION)
    prism = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), NATIVE_VELOCITY)
    np.testing.assert_allclose(data.ctrl[shoulder], 0.25, atol=1e-12)
    np.testing.assert_allclose(data.ctrl[prism], -0.3, atol=1e-12)


def test_write_native_torque_target_writes_ctrl_and_step_advances_physics(
    backend: MujocoBackend, model: mujoco.MjModel, direct: mujoco.MjData
) -> None:
    backend.write_native_joint_torque_target(
        None, ARTICULATION, ("roll",), np.array([[2.5]], dtype=np.float64)
    )
    roll = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), NATIVE_TORQUE)
    data = backend._require_datas()[0]
    np.testing.assert_allclose(data.ctrl[roll], 2.5, atol=1e-12)
    direct.ctrl[roll] = 2.5
    for _ in range(20):
        backend.step(1)
        mujoco.mj_step(model, direct)

    position, velocity = backend.read_articulation_joint_state(None, ARTICULATION)
    qpos_addresses = [_joint_qpos_address(model, name) for name in JOINT_NAMES]
    dof_addresses = [_joint_dof_address(model, name) for name in JOINT_NAMES]
    np.testing.assert_allclose(position[0], direct.qpos[qpos_addresses], atol=1e-12)
    np.testing.assert_allclose(velocity[0], direct.qvel[dof_addresses], atol=1e-12)


def test_native_target_uses_gear_and_enforces_ctrl_range(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(GEARED_XML)
    scene = _scene_from_xml(GEARED_XML, tmp_path, root="fixed")
    backend = MujocoBackend(scene)
    try:
        backend.write_native_joint_position_target(
            None, ARTICULATION, ("hinge",), np.array([[0.4]], dtype=np.float64)
        )
        backend.write_native_joint_torque_target(
            None, ARTICULATION, ("hinge",), np.array([[2.0]], dtype=np.float64)
        )
        data = backend._require_datas()[0]
        position = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), "pos")
        torque = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), "mot")
        np.testing.assert_allclose(data.ctrl[position], 0.8, atol=1e-12)
        np.testing.assert_allclose(data.ctrl[torque], 0.5, atol=1e-12)
        with pytest.raises(InvalidBackendRequest):
            backend.write_native_joint_position_target(
                None, ARTICULATION, ("hinge",), np.array([[0.6]], dtype=np.float64)
            )
        with pytest.raises(InvalidBackendRequest):
            backend.write_native_joint_torque_target(
                None, ARTICULATION, ("hinge",), np.array([[30.0]], dtype=np.float64)
            )
    finally:
        backend.close()


def test_write_soft_joint_torque_uses_qfrc_applied_and_step(
    backend: MujocoBackend, model: mujoco.MjModel, direct: mujoco.MjData
) -> None:
    torque = np.array([[0.4, -0.2, 0.3]], dtype=np.float64)
    backend.write_soft_joint_torque(None, ARTICULATION, JOINT_NAMES, torque)
    data = backend._require_datas()[0]
    dof_addresses = [_joint_dof_address(model, name) for name in JOINT_NAMES]
    np.testing.assert_array_equal(data.qfrc_applied[dof_addresses], torque[0])
    direct.qfrc_applied[dof_addresses] = torque[0]
    for _ in range(20):
        backend.step(1)
        mujoco.mj_step(model, direct)

    position, velocity = backend.read_articulation_joint_state(None, ARTICULATION)
    qpos_addresses = [_joint_qpos_address(model, name) for name in JOINT_NAMES]
    np.testing.assert_allclose(position[0], direct.qpos[qpos_addresses], atol=1e-12)
    np.testing.assert_allclose(velocity[0], direct.qvel[dof_addresses], atol=1e-12)


def test_on_reset_clears_transients_and_preserves_state(
    backend: MujocoBackend,
) -> None:
    position = np.array([[0.1, -0.02, 0.3]], dtype=np.float64)
    velocity = np.array([[0.5, 0.1, -0.2]], dtype=np.float64)
    backend.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, position, velocity)
    backend.write_native_joint_torque_target(
        None, ARTICULATION, ("roll",), np.array([[1.0]], dtype=np.float64)
    )
    backend.write_soft_joint_torque(
        None, ARTICULATION, JOINT_NAMES, np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    )
    # The mujoco_next backend owns its MjData; inspect the engine transients
    # directly so the test proves on_reset clears them.
    data = backend._require_datas()[0]
    data.xfrc_applied[:] = 5.0
    data.qacc_warmstart[:] = 3.0

    backend.on_reset(np.array([0], dtype=np.int64))

    np.testing.assert_array_equal(data.ctrl, np.zeros_like(data.ctrl))
    np.testing.assert_array_equal(data.qfrc_applied, np.zeros_like(data.qfrc_applied))
    np.testing.assert_array_equal(data.xfrc_applied, np.zeros_like(data.xfrc_applied))
    np.testing.assert_array_equal(data.qacc_warmstart, np.zeros_like(data.qacc_warmstart))
    read_position, read_velocity = backend.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(read_position, position)
    np.testing.assert_array_equal(read_velocity, velocity)


def test_root_velocity_maps_body_angular_to_world_frame(
    backend: MujocoBackend, model: mujoco.MjModel, direct: mujoco.MjData
) -> None:
    free_joint = _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), "root")
    qpos_address = int(model.jnt_qposadr[free_joint])
    dof_address = int(model.jnt_dofadr[free_joint])
    root_body = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), ROOT_BODY)

    position = np.array([[0.2, -0.1, 0.6]], dtype=np.float64)
    quaternion = np.array([[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]], dtype=np.float64)
    linear = np.array([[0.3, -0.2, 0.1]], dtype=np.float64)
    angular = np.array([[0.4, 0.0, -0.8]], dtype=np.float64)

    rotation = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, quaternion[0])
    rotation = rotation.reshape(3, 3)
    body_angular = rotation.T @ angular[0]

    backend.write_root_state(None, ARTICULATION, position, quaternion, linear, angular)
    backend.on_reset(np.array([0], dtype=np.int64))

    direct.qpos[qpos_address : qpos_address + 3] = position[0]
    direct.qpos[qpos_address + 3 : qpos_address + 7] = quaternion[0]
    direct.qvel[dof_address : dof_address + 3] = linear[0]
    direct.qvel[dof_address + 3 : dof_address + 6] = body_angular
    mujoco.mj_forward(model, direct)

    read_position, read_quaternion, read_linear, read_angular = backend.read_root_state(
        None, ARTICULATION
    )
    np.testing.assert_allclose(read_position[0], direct.xpos[root_body], atol=1e-12)
    np.testing.assert_allclose(read_quaternion[0], direct.xquat[root_body], atol=1e-12)
    np.testing.assert_allclose(read_quaternion[0], quaternion[0], atol=1e-12)
    np.testing.assert_allclose(
        read_linear[0], direct.qvel[dof_address : dof_address + 3], atol=1e-12
    )
    expected_world = (
        direct.xmat[root_body].reshape(3, 3) @ direct.qvel[dof_address + 3 : dof_address + 6]
    )
    np.testing.assert_allclose(read_angular[0], expected_world, atol=1e-12)
    # Non-vacuous: the 90-degree root orientation makes world and body-frame
    # angular velocity differ, so this is not comparing a value with itself.
    assert not np.allclose(body_angular, read_angular[0], atol=1e-6)
    assert np.linalg.norm(read_quaternion[0]) == pytest.approx(1.0)


def test_fixed_root_reports_none_and_zero_velocity(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(FIXED_ROOT_XML)
    scene = _scene_from_xml(FIXED_ROOT_XML, tmp_path, root="fixed")
    backend = MujocoBackend(scene)
    try:
        articulation = backend.articulations[ARTICULATION]
        assert articulation.root_body is None
        position, quaternion, linear, angular = backend.read_root_state(None, ARTICULATION)
        root_body = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), ROOT_BODY)
        np.testing.assert_allclose(position[0], model.body_pos[root_body])
        np.testing.assert_array_equal(linear, np.zeros((1, 3)))
        np.testing.assert_array_equal(angular, np.zeros((1, 3)))
        assert np.linalg.norm(quaternion[0]) == pytest.approx(1.0)
        with pytest.raises(InvalidBackendRequest):
            backend.write_root_state(
                None,
                ARTICULATION,
                np.zeros((1, 3), dtype=np.float64),
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
                np.zeros((1, 3), dtype=np.float64),
                np.zeros((1, 3), dtype=np.float64),
            )
    finally:
        backend.close()


def test_actuator_activation_dynamics_are_rejected(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(ACTIVE_ACTUATOR_XML)
    assert int(model.na) == 1
    with pytest.raises(BackendInvariantError) as rejected:
        _scene_from_xml(ACTIVE_ACTUATOR_XML, tmp_path, root="fixed")
    message = str(rejected.value)
    assert "stateless" in message
    assert "activation" in message


def test_torque_only_model_rejects_absent_native_kinds(tmp_path: Path) -> None:
    scene = _scene_from_xml(FIXED_ROOT_XML, tmp_path, root="fixed")
    backend = MujocoBackend(scene)
    try:
        capabilities = backend.capabilities
        assert capabilities.native_torque_control is True
        assert capabilities.native_position_control is False
        assert capabilities.native_velocity_control is False
        assert capabilities.soft_torque_control is True
        zeros = np.zeros((1, 1), dtype=np.float64)
        with pytest.raises(CapabilityNotSupported):
            backend.write_native_joint_position_target(None, ARTICULATION, ("hinge",), zeros)
        with pytest.raises(CapabilityNotSupported):
            backend.write_native_joint_velocity_target(None, ARTICULATION, ("hinge",), zeros)
    finally:
        backend.close()


def test_model_without_actuators_supports_only_soft_torque(tmp_path: Path) -> None:
    model = mujoco.MjModel.from_xml_string(SOFT_ONLY_XML)
    scene = _scene_from_xml(SOFT_ONLY_XML, tmp_path, root="fixed")
    backend = MujocoBackend(scene)
    try:
        articulation = backend.articulations[ARTICULATION]
        assert articulation.native_actuators is None
        capabilities = backend.capabilities
        assert capabilities.native_position_control is False
        assert capabilities.native_velocity_control is False
        assert capabilities.native_torque_control is False
        assert capabilities.soft_torque_control is True

        hinge = _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), "hinge")
        dof = int(model.jnt_dofadr[hinge])
        torque = np.array([[0.5]], dtype=np.float64)
        backend.write_soft_joint_torque(None, ARTICULATION, ("hinge",), torque)
        np.testing.assert_array_equal(backend._require_datas()[0].qfrc_applied[dof], torque[0])

        zeros = np.zeros((1, 1), dtype=np.float64)
        for write in (
            backend.write_native_joint_position_target,
            backend.write_native_joint_velocity_target,
            backend.write_native_joint_torque_target,
        ):
            with pytest.raises(CapabilityNotSupported):
                write(None, ARTICULATION, ("hinge",), zeros)
    finally:
        backend.close()


def test_non_shortcut_affine_actuator_is_rejected(tmp_path: Path) -> None:
    xml = """
        <mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body name="base">
              <joint name="hinge" type="hinge" axis="0 0 1"/>
              <geom name="base_geom" type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
          <actuator>
            <general name="mismatched" joint="hinge" gainprm="2"
                     biastype="affine" biasprm="0 -5 0"/>
          </actuator>
        </mujoco>
        """
    model = mujoco.MjModel.from_xml_string(xml)
    assert int(model.actuator_gaintype[0]) == int(mujoco.mjtGain.mjGAIN_FIXED)
    assert int(model.actuator_biastype[0]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
    assert float(model.actuator_gainprm[0, 0]) == 2.0
    assert float(model.actuator_biasprm[0, 1]) == -5.0
    assert float(model.actuator_gainprm[0, 0]) != -float(model.actuator_biasprm[0, 1])
    with pytest.raises(BackendInvariantError) as rejected:
        _scene_from_xml(xml, tmp_path, root="fixed")
    message = str(rejected.value)
    assert "actuator id 0" in message
    assert "native position" in message


def test_duplicate_native_joint_kind_is_rejected(tmp_path: Path) -> None:
    xml = """
        <mujoco>
          <worldbody>
            <body name="base">
              <joint name="hinge" type="hinge"/>
              <geom size="0.1" mass="1"/>
            </body>
          </worldbody>
          <actuator>
            <motor name="a" joint="hinge"/>
            <motor name="b" joint="hinge"/>
          </actuator>
        </mujoco>
        """
    with pytest.raises(BackendInvariantError) as rejected:
        _scene_from_xml(xml, tmp_path, root="fixed")
    assert "ambiguous" in str(rejected.value)


def test_step_zero_is_noop_and_bad_counts_are_rejected(
    backend: MujocoBackend,
) -> None:
    before, _ = backend.read_articulation_joint_state(None, ARTICULATION)
    backend.step(0)
    after, _ = backend.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(after, before)
    for bad in (-1, True, False, 1.0, "1"):
        with pytest.raises(InvalidBackendRequest):
            backend.step(bad)


def test_bad_ids_names_and_write_values_are_rejected(
    backend: MujocoBackend,
) -> None:
    with pytest.raises(InvalidBackendRequest):
        backend.read_articulation_joint_state(np.array([1], dtype=np.int64), ARTICULATION)
    with pytest.raises(InvalidBackendRequest):
        backend.read_articulation_joint_state(np.array([0.0]), ARTICULATION)
    with pytest.raises(UnknownEntityError):
        backend.read_articulation_joint_state(None, "missing")
    with pytest.raises(UnknownEntityError):
        backend.read_body_pose(None, ARTICULATION, "missing")
    with pytest.raises(UnknownEntityError):
        backend.read_articulation_joint_state(None, ARTICULATION, ("missing",))

    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None, ARTICULATION, ("shoulder",), np.zeros((1, 2), dtype=np.float64)
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION,
            ("shoulder", "shoulder"),
            np.zeros((1, 2), dtype=np.float64),
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION,
            ("shoulder", "prism", "roll"),
            np.zeros((1, 3), dtype=np.float32),
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION,
            JOINT_NAMES,
            np.zeros((1, 6), dtype=np.float64)[:, ::2],
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION,
            JOINT_NAMES,
            np.full((1, 3), np.nan, dtype=np.float64),
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION,
            ("shoulder",),
            np.zeros((1, 1), dtype=np.float64),
            np.zeros((1, 2), dtype=np.float64),
        )

    with pytest.raises(UnknownEntityError):
        backend.write_soft_joint_torque(
            None, ARTICULATION, ("missing",), np.zeros((1, 1), dtype=np.float64)
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_native_joint_position_target(
            None, ARTICULATION, ("prism",), np.zeros((1, 1), dtype=np.float64)
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_native_joint_velocity_target(
            None, ARTICULATION, ("shoulder",), np.zeros((1, 1), dtype=np.float64)
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_native_joint_torque_target(
            None, ARTICULATION, ("shoulder", "prism"), np.zeros((1, 2), dtype=np.float64)
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_soft_joint_torque(
            None,
            ARTICULATION,
            ("shoulder", "shoulder"),
            np.zeros((1, 2), dtype=np.float64),
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_soft_joint_torque(
            None, ARTICULATION, ("shoulder",), np.zeros((1, 2), dtype=np.float64)
        )


def test_capability_matrix_exposes_b2c3_reads_and_keeps_the_rest_gated(
    backend: MujocoBackend,
) -> None:
    capabilities = backend.capabilities
    assert capabilities.state_write is True
    assert capabilities.native_position_control is True
    assert capabilities.native_velocity_control is True
    assert capabilities.native_torque_control is True
    assert capabilities.soft_torque_control is True
    assert capabilities.multi_env is True
    assert capabilities.jacobian_read is True
    assert capabilities.geometry_read is True
    assert capabilities.props is False
    for name in (
        "camera_read",
        "contact_read",
        "model_edit",
        "native_handle",
    ):
        assert getattr(capabilities, name) is False

    with pytest.raises(CapabilityNotSupported) as camera:
        backend.read_camera_frame(None, "side")
    assert isinstance(camera.value, NotImplementedError)
    assert "camera_read" in str(camera.value)

    with pytest.raises(CapabilityNotSupported):
        backend.read_contact_manifold(None, "group")
    assert backend.read_jacobian(None, ARTICULATION, "arm").shape == (
        1,
        6,
        len(JOINT_NAMES),
    )
    assert backend.read_geometry_aabb(None, "base_geom").shape == (1, 6)
    assert backend.read_geometry_distance(None, "base_geom", "arm_geom").shape == (1,)
    with pytest.raises(InvalidBackendRequest):
        backend.write_model_parameter(ARTICULATION, {"damping": True})
    with pytest.raises(CapabilityNotSupported):
        backend.write_model_parameter(ARTICULATION, {"damping": 0.5})


def test_close_is_idempotent_and_verbs_raise_after_close(scene: MujocoScene) -> None:
    backend = MujocoBackend(scene)
    backend.close()
    backend.close()

    zero3 = np.zeros((1, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    closed_verbs = (
        lambda: backend.read_articulation_joint_state(None, ARTICULATION),
        lambda: backend.read_root_state(None, ARTICULATION),
        lambda: backend.read_body_pose(None, ARTICULATION, "arm"),
        lambda: backend.read_site_pose(None, ARTICULATION, "probe"),
        lambda: backend.read_com_state(None, ARTICULATION),
        lambda: backend.read_camera_frame(None, "side"),
        lambda: backend.read_contact_manifold(None, "group"),
        lambda: backend.read_jacobian(None, ARTICULATION, "arm"),
        lambda: backend.read_geometry_aabb(None, "base_geom"),
        lambda: backend.read_geometry_distance(None, "base_geom", "arm_geom"),
        lambda: backend.write_articulation_joint_state(
            None,
            ARTICULATION,
            ("shoulder",),
            np.zeros((1, 1), dtype=np.float64),
        ),
        lambda: backend.write_root_state(None, ARTICULATION, zero3, identity, zero3, zero3),
        lambda: backend.write_native_joint_position_target(
            None, ARTICULATION, ("shoulder",), np.zeros((1, 1), dtype=np.float64)
        ),
        lambda: backend.write_native_joint_velocity_target(
            None, ARTICULATION, ("prism",), np.zeros((1, 1), dtype=np.float64)
        ),
        lambda: backend.write_native_joint_torque_target(
            None, ARTICULATION, ("roll",), np.zeros((1, 1), dtype=np.float64)
        ),
        lambda: backend.write_soft_joint_torque(
            None, ARTICULATION, ("shoulder",), np.zeros((1, 1), dtype=np.float64)
        ),
        lambda: backend.write_model_parameter(ARTICULATION, {"damping": 0.5}),
        lambda: backend.step(1),
        lambda: backend.on_reset(np.array([0], dtype=np.int64)),
    )
    for verb in closed_verbs:
        with pytest.raises(BackendClosedError):
            verb()

    assert backend.settings.name == "mujoco_next"
    assert backend.scene.describes().name == "mujoco_next"


def test_context_manager_closes_on_exit(scene: MujocoScene) -> None:
    with MujocoBackend(scene) as backend:
        assert backend.settings.num_envs == 1
    with pytest.raises(BackendClosedError):
        backend.read_articulation_joint_state(None, ARTICULATION)
