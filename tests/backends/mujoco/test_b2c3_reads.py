"""B2c-3 read families for the real ``mujoco_next`` backend.

These backend-lane tests prove site pose, subtree COM, geometry AABB/distance and
joint-only body Jacobians against a real ``MjModel``/``MjData``, including N=2
parity with two N=1 backends, request order, empty selection, negative cases and
cross-env isolation.  Conformance stays simulator-free.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import InvalidBackendRequest, UnknownEntityError
from unigym.backends.mujoco_next import MujocoBackend, MujocoScene
from unigym.props.base import PropConfig
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_backend.xml"
ARTICULATION = "base"
JOINT_NAMES = ("shoulder", "prism", "roll")
BODIES = ("base", "arm", "slider", "wrist")
SITE = "probe"
OWNED_GEOMS = ("base_geom", "arm_geom", "slider_geom", "wrist_geom")
ALL_GEOMS = ("floor", *OWNED_GEOMS)
PAIR = "pair"

FIXED_ROOT_XML = """
<mujoco model="fixed_b2c3">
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

DISTANCE_XML = """
<mujoco model="distance_pair">
  <compiler angle="radian"/>
  <option timestep="0.001"/>
  <worldbody>
    <body name="pair" pos="0 0 0">
      <joint name="pair_root" type="slide" axis="1 0 0" range="-2 2"/>
      <geom name="anchor_box" type="box" size="0.1 0.1 0.1" mass="1"/>
      <body name="mover" pos="0.5 0 0">
        <joint name="mover_slide" type="slide" axis="1 0 0" range="-2 2"/>
        <geom name="mover_box" type="box" size="0.1 0.1 0.1" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

PEDESTAL_XML = """
<mujoco model="pedestal">
  <compiler angle="radian"/>
  <worldbody>
    <body name="pedestal" pos="0.2 0 0.1">
      <joint name="pedestal_hinge" type="hinge" axis="0 0 1" range="-1 1"/>
      <geom name="pedestal_geom" type="box" size="0.05 0.05 0.05" mass="1"/>
      <site name="pedestal_site" pos="0.01 0.02 0.03"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _free_scene(tmp_path: Path) -> MujocoScene:
    path = _write(tmp_path, "tiny.xml", FIXTURE.read_text(encoding="utf-8"))
    articulation = ArticulationConfig(
        name=ARTICULATION,
        model=AssetRef(mjcf=str(path)),
        root="free",
    )
    return MujocoScene.from_descriptions(Scene(name="b2c3"), [articulation])


def _fixed_scene(tmp_path: Path, name: str, xml: str, articulation: str) -> MujocoScene:
    path = _write(tmp_path, f"{name}.xml", xml)
    config = ArticulationConfig(
        name=articulation,
        model=AssetRef(mjcf=str(path)),
        root="fixed",
    )
    return MujocoScene.from_descriptions(Scene(name=name), [config])


def _prop_scene(tmp_path: Path) -> MujocoScene:
    robot = _write(tmp_path, "tiny.xml", FIXTURE.read_text(encoding="utf-8"))
    pedestal = _write(tmp_path, "pedestal.xml", PEDESTAL_XML)
    articulation = ArticulationConfig(
        name=ARTICULATION,
        model=AssetRef(mjcf=str(robot)),
        root="free",
    )
    prop = PropConfig(
        name="pedestal",
        type="articulation",
        asset=str(pedestal),
        joints={"pedestal_hinge": {"mode": "passive"}},
    )
    return MujocoScene.from_descriptions(Scene(name="prop_b2c3"), [articulation], props=[prop])


def _object_id(model: mujoco.MjModel, objtype: int, name: str) -> int:
    return int(mujoco.mj_name2id(model, objtype, name))


def _fresh(model: mujoco.MjModel, data: mujoco.MjData) -> mujoco.MjData:
    direct = mujoco.MjData(model)
    direct.qpos[:] = data.qpos
    direct.qvel[:] = data.qvel
    mujoco.mj_forward(model, direct)
    return direct


def _expected_aabb(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> np.ndarray:
    rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
    center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64)
    center = center + rotation @ model.geom_aabb[geom_id, 0:3]
    half = np.abs(rotation) @ model.geom_aabb[geom_id, 3:6]
    return np.concatenate((center - half, center + half))


def _expected_jacobian(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_id: int,
    dofs: np.ndarray,
) -> np.ndarray:
    jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
    mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
    return np.concatenate((jacp[:, dofs], jacr[:, dofs]), axis=0)


def _expected_subtree_com(model: mujoco.MjModel, data: mujoco.MjData, root_body_id: int):
    jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    mujoco.mj_jacSubtreeCom(model, data, jacp, root_body_id)
    return np.asarray(data.subtree_com[root_body_id]), jacp @ data.qvel


@pytest.fixture
def scene(tmp_path: Path) -> MujocoScene:
    return _free_scene(tmp_path)


@pytest.fixture
def backend(scene: MujocoScene) -> Iterator[MujocoBackend]:
    instance = MujocoBackend(scene)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def multi(scene: MujocoScene) -> Iterator[MujocoBackend]:
    instance = MujocoBackend(scene, num_envs=2)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def pair(scene: MujocoScene) -> Iterator[tuple[MujocoBackend, MujocoBackend]]:
    first = MujocoBackend(scene)
    second = MujocoBackend(scene)
    try:
        yield first, second
    finally:
        first.close()
        second.close()


def test_site_pose_matches_direct_mjdata(backend: MujocoBackend, scene: MujocoScene) -> None:
    """A site pose equals ``site_xpos`` and ``mju_mat2Quat(site_xmat)``."""
    model = scene.model
    direct = _fresh(model, backend._require_datas()[0])
    site_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_SITE), SITE)
    position, quaternion = backend.read_site_pose(None, ARTICULATION, SITE)
    assert position.shape == (1, 3)
    assert quaternion.shape == (1, 4)
    for array in (position, quaternion):
        assert array.dtype == np.dtype(np.float64)
        assert array.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(position[0], direct.site_xpos[site_id], atol=1e-12)
    expected = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(expected, np.ascontiguousarray(direct.site_xmat[site_id]))
    np.testing.assert_allclose(quaternion[0], expected, atol=1e-12)


def test_site_pose_resolves_a_prop_owner(tmp_path: Path) -> None:
    """Site resolution accepts a prop owner, not only an articulation."""
    scene = _prop_scene(tmp_path)
    backend = MujocoBackend(scene)
    try:
        model = scene.model
        direct = _fresh(model, backend._require_datas()[0])
        site_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_SITE), "pedestal_site")
        position, _ = backend.read_site_pose(None, "pedestal", "pedestal_site")
        np.testing.assert_allclose(position[0], direct.site_xpos[site_id], atol=1e-12)
    finally:
        backend.close()


def test_site_pose_unknown_site_lists_available(backend: MujocoBackend) -> None:
    """An unknown site raises ``UnknownEntityError`` with the owner's sites."""
    with pytest.raises(UnknownEntityError) as rejected:
        backend.read_site_pose(None, ARTICULATION, "missing")
    assert rejected.value.entity_kind == "site"
    assert rejected.value.name == "missing"
    assert rejected.value.available == (SITE,)


def test_site_pose_selection_order_and_empty(multi: MujocoBackend) -> None:
    """An explicit ``[1, 0]`` selection follows request order; ``[]`` is empty."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    quaternions = np.array(
        [[1.0, 0.0, 0.0, 0.0], [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]],
        dtype=np.float64,
    )
    zeros = np.zeros((2, 3), dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, quaternions, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    ascending_position, ascending_quaternion = multi.read_site_pose(None, ARTICULATION, SITE)
    reversed_position, reversed_quaternion = multi.read_site_pose(
        np.array([1, 0], dtype=np.int64), ARTICULATION, SITE
    )
    np.testing.assert_array_equal(reversed_position[0], ascending_position[1])
    np.testing.assert_array_equal(reversed_position[1], ascending_position[0])
    np.testing.assert_array_equal(reversed_quaternion[0], ascending_quaternion[1])
    np.testing.assert_array_equal(reversed_quaternion[1], ascending_quaternion[0])

    empty = np.empty(0, dtype=np.int64)
    empty_position, empty_quaternion = multi.read_site_pose(empty, ARTICULATION, SITE)
    assert empty_position.shape == (0, 3)
    assert empty_quaternion.shape == (0, 4)


def test_site_pose_does_not_cross_envs(multi: MujocoBackend) -> None:
    """Each row equals its own env's ``site_xpos`` after distinct writes."""
    positions = np.array([[0.2, -0.1, 0.6], [0.4, 0.2, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    site_id = _object_id(multi.scene.model, int(mujoco.mjtObj.mjOBJ_SITE), SITE)
    position, _ = multi.read_site_pose(None, ARTICULATION, SITE)
    for env, data in enumerate(multi._require_datas()):
        np.testing.assert_allclose(position[env], data.site_xpos[site_id], atol=1e-12)
    assert not np.allclose(position[0], position[1], atol=1e-12)


def test_com_matches_direct_mjdata(backend: MujocoBackend, scene: MujocoScene) -> None:
    """COM position and linear velocity equal the direct subtree-com oracle."""
    model = scene.model
    root_body_id = backend.articulations[ARTICULATION].root_body_id
    backend.write_articulation_joint_state(
        None,
        ARTICULATION,
        JOINT_NAMES,
        np.array([[0.2, -0.05, 0.3]], dtype=np.float64),
        np.array([[0.4, 0.1, -0.2]], dtype=np.float64),
    )
    backend.write_root_state(
        None,
        ARTICULATION,
        np.array([[0.3, -0.2, 0.6]], dtype=np.float64),
        np.array([[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]], dtype=np.float64),
        np.array([[0.2, -0.1, 0.05]], dtype=np.float64),
        np.array([[0.1, 0.2, -0.3]], dtype=np.float64),
    )
    backend.on_reset(np.array([0], dtype=np.int64))

    direct = _fresh(model, backend._require_datas()[0])
    expected_position, expected_velocity = _expected_subtree_com(model, direct, root_body_id)
    position, velocity = backend.read_com_state(None, ARTICULATION)
    assert position.shape == (1, 3)
    assert velocity.shape == (1, 3)
    for array in (position, velocity):
        assert array.dtype == np.dtype(np.float64)
        assert array.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(position[0], expected_position, atol=1e-12)
    np.testing.assert_allclose(velocity[0], expected_velocity, atol=1e-12)


def test_com_post_step_matches_forward(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Post-step COM matches a fresh ``mj_forward`` at the same state."""
    model = scene.model
    root_body_id = backend.articulations[ARTICULATION].root_body_id
    backend.write_soft_joint_torque(
        None,
        ARTICULATION,
        JOINT_NAMES,
        np.array([[0.5, -0.3, 0.2]], dtype=np.float64),
    )
    backend.step(3)
    direct = _fresh(model, backend._require_datas()[0])
    expected_position, expected_velocity = _expected_subtree_com(model, direct, root_body_id)
    position, velocity = backend.read_com_state(None, ARTICULATION)
    np.testing.assert_allclose(position[0], expected_position, atol=1e-12)
    np.testing.assert_allclose(velocity[0], expected_velocity, atol=1e-12)


def test_com_fixed_root_at_rest(tmp_path: Path) -> None:
    """A fixed-root entity has a nonzero COM and zero linear velocity at rest."""
    scene = _fixed_scene(tmp_path, "fixed_com", FIXED_ROOT_XML, ARTICULATION)
    backend = MujocoBackend(scene)
    try:
        model = scene.model
        root_body_id = backend.articulations[ARTICULATION].root_body_id
        direct = _fresh(model, backend._require_datas()[0])
        position, velocity = backend.read_com_state(None, ARTICULATION)
        np.testing.assert_allclose(position[0], direct.subtree_com[root_body_id], atol=1e-12)
        np.testing.assert_array_equal(velocity, np.zeros((1, 3), dtype=np.float64))
        assert np.linalg.norm(position[0]) > 0.0
    finally:
        backend.close()


def test_com_unknown_owner_lists_entities(backend: MujocoBackend) -> None:
    """An unknown COM owner names the articulation-or-prop union."""
    with pytest.raises(UnknownEntityError) as rejected:
        backend.read_com_state(None, "missing")
    assert rejected.value.entity_kind == "articulation or prop"
    assert rejected.value.name == "missing"


def test_com_selection_order_and_empty(multi: MujocoBackend) -> None:
    """COM rows follow request order; ``[]`` returns empty arrays."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    ascending_position, ascending_velocity = multi.read_com_state(None, ARTICULATION)
    reversed_position, reversed_velocity = multi.read_com_state(
        np.array([1, 0], dtype=np.int64), ARTICULATION
    )
    np.testing.assert_array_equal(reversed_position[0], ascending_position[1])
    np.testing.assert_array_equal(reversed_position[1], ascending_position[0])
    np.testing.assert_array_equal(reversed_velocity[0], ascending_velocity[1])
    np.testing.assert_array_equal(reversed_velocity[1], ascending_velocity[0])

    empty = np.empty(0, dtype=np.int64)
    empty_position, empty_velocity = multi.read_com_state(empty, ARTICULATION)
    assert empty_position.shape == (0, 3)
    assert empty_velocity.shape == (0, 3)


def test_com_no_cross_env_contamination(multi: MujocoBackend) -> None:
    """Distinct per-env root states produce distinct, correctly owned COM rows."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    model = multi.scene.model
    root_body_id = multi.articulations[ARTICULATION].root_body_id
    position, velocity = multi.read_com_state(None, ARTICULATION)
    for env, data in enumerate(multi._require_datas()):
        expected_position, expected_velocity = _expected_subtree_com(model, data, root_body_id)
        np.testing.assert_allclose(position[env], expected_position, atol=1e-12)
        np.testing.assert_allclose(velocity[env], expected_velocity, atol=1e-12)
    assert not np.allclose(position[0], position[1], atol=1e-12)


def test_aabb_matches_direct_geometry(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Each world AABB equals the rotated ``geom_aabb`` local box."""
    model = scene.model
    direct = _fresh(model, backend._require_datas()[0])
    for geom in ALL_GEOMS:
        geom_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), geom)
        aabb = backend.read_geometry_aabb(None, geom)
        assert aabb.shape == (1, 6)
        assert aabb.dtype == np.dtype(np.float64)
        assert aabb.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(aabb[0], _expected_aabb(model, direct, geom_id), atol=1e-12)
        assert np.all(aabb[0, 0:3] <= aabb[0, 3:6])


def test_aabb_rotated_geom_uses_world_axes(backend: MujocoBackend, scene: MujocoScene) -> None:
    """A rotated box is bounded by ``|R| @ half``, not by its local half extents."""
    model = scene.model
    backend.write_root_state(
        None,
        ARTICULATION,
        np.array([[0.0, 0.0, 0.5]], dtype=np.float64),
        np.array(
            [[np.cos(np.pi / 8), 0.0, 0.0, np.sin(np.pi / 8)]],
            dtype=np.float64,
        ),
        np.zeros((1, 3), dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
    )
    backend.on_reset(np.array([0], dtype=np.int64))
    direct = _fresh(model, backend._require_datas()[0])
    geom_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "base_geom")
    aabb = backend.read_geometry_aabb(None, "base_geom")
    expected = _expected_aabb(model, direct, geom_id)
    np.testing.assert_allclose(aabb[0], expected, atol=1e-12)
    world_half = (aabb[0, 3:6] - aabb[0, 0:3]) / 2.0
    local_half = np.asarray(model.geom_aabb[geom_id, 3:6], dtype=np.float64)
    assert not np.allclose(world_half, local_half, atol=1e-6)
    np.testing.assert_allclose(
        world_half,
        np.abs(direct.geom_xmat[geom_id].reshape(3, 3)) @ local_half,
        atol=1e-12,
    )


def test_aabb_static_world_geom(backend: MujocoBackend, scene: MujocoScene) -> None:
    """A static ``floor`` geom resolves through the scene's geom-name map."""
    model = scene.model
    direct = _fresh(model, backend._require_datas()[0])
    geom_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "floor")
    aabb = backend.read_geometry_aabb(None, "floor")
    np.testing.assert_allclose(aabb[0], _expected_aabb(model, direct, geom_id), atol=1e-12)


def test_aabb_unknown_geom_lists_available(backend: MujocoBackend) -> None:
    """An unknown geom raises ``UnknownEntityError`` with every scene geom."""
    with pytest.raises(UnknownEntityError) as rejected:
        backend.read_geometry_aabb(None, "missing")
    assert rejected.value.entity_kind == "geom"
    assert rejected.value.available == ALL_GEOMS


def test_aabb_selection_order_and_empty(multi: MujocoBackend) -> None:
    """AABB rows follow request order; ``[]`` returns ``(0, 6)``."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    ascending = multi.read_geometry_aabb(None, "base_geom")
    reversed_order = multi.read_geometry_aabb(np.array([1, 0], dtype=np.int64), "base_geom")
    np.testing.assert_array_equal(reversed_order[0], ascending[1])
    np.testing.assert_array_equal(reversed_order[1], ascending[0])
    assert multi.read_geometry_aabb(np.empty(0, dtype=np.int64), "base_geom").shape == (0, 6)


def test_aabb_no_cross_env_contamination(multi: MujocoBackend) -> None:
    """Distinct env poses produce boxes that match their own env only."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    model = multi.scene.model
    geom_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "base_geom")
    aabb = multi.read_geometry_aabb(None, "base_geom")
    for env, data in enumerate(multi._require_datas()):
        np.testing.assert_allclose(aabb[env], _expected_aabb(model, data, geom_id), atol=1e-12)
    assert not np.allclose(aabb[0], aabb[1], atol=1e-12)


def test_distance_matches_direct_mj_geom_distance(tmp_path: Path) -> None:
    """Distance equals a direct non-truncated ``mj_geomDistance`` call."""
    scene = _fixed_scene(tmp_path, "distance", DISTANCE_XML, PAIR)
    backend = MujocoBackend(scene)
    try:
        model = scene.model
        direct = _fresh(model, backend._require_datas()[0])
        first = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "anchor_box")
        second = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "mover_box")
        fromto = np.zeros(6, dtype=np.float64)
        expected = max(
            0.0,
            float(mujoco.mj_geomDistance(model, direct, first, second, np.inf, fromto)),
        )
        distance = backend.read_geometry_distance(None, "anchor_box", "mover_box")
        assert distance.shape == (1,)
        assert distance.dtype == np.dtype(np.float64)
        assert distance.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(distance[0], expected, atol=1e-12)
        assert distance[0] > 0.0
    finally:
        backend.close()


def test_distance_is_symmetric_in_pair_order(backend: MujocoBackend) -> None:
    """``(a, b)`` and ``(b, a)`` return identical non-axis-aligned distances."""
    backend.write_root_state(
        None,
        ARTICULATION,
        np.array([[0.0, 0.0, 0.5]], dtype=np.float64),
        np.array([[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]], dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
        np.zeros((1, 3), dtype=np.float64),
    )
    backend.on_reset(np.array([0], dtype=np.int64))
    forward = backend.read_geometry_distance(None, "base_geom", "arm_geom")
    reverse = backend.read_geometry_distance(None, "arm_geom", "base_geom")
    np.testing.assert_array_equal(forward, reverse)


def test_distance_touch_and_overlap_are_clamped_to_zero(tmp_path: Path) -> None:
    """A touching pair and a penetrating pair both report ``0.0``."""
    scene = _fixed_scene(tmp_path, "distance_clamp", DISTANCE_XML, PAIR)
    backend = MujocoBackend(scene)
    try:
        backend.write_articulation_joint_state(
            None, PAIR, ("mover_slide",), np.array([[-0.3]], dtype=np.float64)
        )
        backend.on_reset(np.array([0], dtype=np.int64))
        np.testing.assert_array_equal(
            backend.read_geometry_distance(None, "anchor_box", "mover_box"),
            np.zeros(1, dtype=np.float64),
        )
        backend.write_articulation_joint_state(
            None, PAIR, ("mover_slide",), np.array([[-0.35]], dtype=np.float64)
        )
        backend.on_reset(np.array([0], dtype=np.int64))
        np.testing.assert_array_equal(
            backend.read_geometry_distance(None, "anchor_box", "mover_box"),
            np.zeros(1, dtype=np.float64),
        )
    finally:
        backend.close()


def test_distance_same_geom_is_rejected(backend: MujocoBackend) -> None:
    """A self-pair is rejected before touching the engine."""
    with pytest.raises(InvalidBackendRequest) as rejected:
        backend.read_geometry_distance(None, "base_geom", "base_geom")
    assert rejected.value.field == "other"
    assert rejected.value.actual == repr("base_geom")


def test_distance_unknown_geom_lists_available(backend: MujocoBackend) -> None:
    """An unknown distance geom names every scene geom."""
    with pytest.raises(UnknownEntityError) as rejected:
        backend.read_geometry_distance(None, "base_geom", "missing")
    assert rejected.value.entity_kind == "geom"
    assert rejected.value.available == ALL_GEOMS


def test_distance_duplicate_and_out_of_range_env_ids(multi: MujocoBackend) -> None:
    """Duplicate and out-of-range ids fail before any geometry read."""
    for ids in ([0, 0], [2], [-1]):
        with pytest.raises(InvalidBackendRequest):
            multi.read_geometry_distance(np.array(ids, dtype=np.int64), "base_geom", "arm_geom")


def test_distance_selection_order_and_empty(multi: MujocoBackend) -> None:
    """Distance rows follow request order; ``[]`` returns ``(0,)``."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    ascending = multi.read_geometry_distance(None, "base_geom", "floor")
    reversed_order = multi.read_geometry_distance(
        np.array([1, 0], dtype=np.int64), "base_geom", "floor"
    )
    np.testing.assert_array_equal(reversed_order[0], ascending[1])
    np.testing.assert_array_equal(reversed_order[1], ascending[0])
    assert multi.read_geometry_distance(
        np.empty(0, dtype=np.int64), "base_geom", "floor"
    ).shape == (0,)


def test_distance_no_cross_env_contamination(multi: MujocoBackend) -> None:
    """Only the moved env's distance row changes."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    model = multi.scene.model
    first = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "base_geom")
    second = _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), "floor")
    distance = multi.read_geometry_distance(None, "base_geom", "floor")
    fromto = np.zeros(6, dtype=np.float64)
    for env, data in enumerate(multi._require_datas()):
        expected = max(
            0.0,
            float(mujoco.mj_geomDistance(model, data, first, second, np.inf, fromto)),
        )
        np.testing.assert_allclose(distance[env], expected, atol=1e-12)
    assert not np.allclose(distance[0], distance[1], atol=1e-12)


def test_jacobian_matches_direct_mj_jac_body(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Every body Jacobian equals direct ``mj_jacBody`` sliced by joint dofs."""
    model = scene.model
    descriptor = backend.articulations[ARTICULATION]
    direct = _fresh(model, backend._require_datas()[0])
    dofs = descriptor.joint_dof_addr
    for body in BODIES:
        body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), body)
        jacobian = backend.read_jacobian(None, ARTICULATION, body)
        assert jacobian.shape == (1, 6, len(JOINT_NAMES))
        assert jacobian.dtype == np.dtype(np.float64)
        assert jacobian.flags["C_CONTIGUOUS"]
        expected = _expected_jacobian(model, direct, body_id, dofs)
        np.testing.assert_allclose(jacobian[0, 0:3, :], expected[0:3], atol=1e-12)
        np.testing.assert_allclose(jacobian[0, 3:6, :], expected[3:6], atol=1e-12)


def test_jacobian_shape_is_declared_joints(backend: MujocoBackend, scene: MujocoScene) -> None:
    """A free-root Jacobian is joint-only, ``J = len(joint_names)``, not ``nv``."""
    descriptor = backend.articulations[ARTICULATION]
    jacobian = backend.read_jacobian(None, ARTICULATION, "arm")
    assert jacobian.shape == (1, 6, len(descriptor.joint_names))
    assert jacobian.shape[2] != int(scene.model.nv)


def test_jacobian_joint_only_excludes_free_base(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Joint columns address ``joint_dof_addr``; the six base dofs are absent."""
    model = scene.model
    descriptor = backend.articulations[ARTICULATION]
    backend.write_articulation_joint_state(
        None,
        ARTICULATION,
        JOINT_NAMES,
        np.array([[0.2, -0.05, 0.3]], dtype=np.float64),
        np.array([[0.4, 0.1, -0.2]], dtype=np.float64),
    )
    backend.write_root_state(
        None,
        ARTICULATION,
        np.array([[0.3, -0.2, 0.6]], dtype=np.float64),
        np.array([[np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]], dtype=np.float64),
        np.array([[0.2, -0.1, 0.05]], dtype=np.float64),
        np.array([[0.1, 0.2, -0.3]], dtype=np.float64),
    )
    backend.on_reset(np.array([0], dtype=np.int64))
    direct = _fresh(model, backend._require_datas()[0])
    body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), "arm")
    dofs = descriptor.joint_dof_addr
    jacobian = backend.read_jacobian(None, ARTICULATION, "arm")
    expected = _expected_jacobian(model, direct, body_id, dofs)
    np.testing.assert_allclose(jacobian[0], expected, atol=1e-12)

    joint_qvel = direct.qvel[dofs]
    jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
    mujoco.mj_jacBody(model, direct, jacp, jacr, body_id)
    full = np.concatenate((jacp, jacr), axis=0)
    assert not np.allclose(jacobian[0] @ joint_qvel, full @ direct.qvel, atol=1e-9)


def test_jacobian_dof_order_follows_descriptor(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Each column equals the raw ``mj_jacBody`` column at its joint dof address."""
    model = scene.model
    descriptor = backend.articulations[ARTICULATION]
    direct = _fresh(model, backend._require_datas()[0])
    body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), "arm")
    jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
    mujoco.mj_jacBody(model, direct, jacp, jacr, body_id)
    jacobian = backend.read_jacobian(None, ARTICULATION, "arm")
    for column, dof in enumerate(descriptor.joint_dof_addr.tolist()):
        np.testing.assert_allclose(jacobian[0, 0:3, column], jacp[:, dof], atol=1e-12)
        np.testing.assert_allclose(jacobian[0, 3:6, column], jacr[:, dof], atol=1e-12)


def test_jacobian_reference_is_body_origin(backend: MujocoBackend, scene: MujocoScene) -> None:
    """The target is ``mj_jacBody`` (body origin), not ``mj_jacBodyCom``."""
    model = scene.model
    descriptor = backend.articulations[ARTICULATION]
    direct = _fresh(model, backend._require_datas()[0])
    body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), "wrist")
    dofs = descriptor.joint_dof_addr
    jacobian = backend.read_jacobian(None, ARTICULATION, "wrist")
    np.testing.assert_allclose(
        jacobian[0], _expected_jacobian(model, direct, body_id, dofs), atol=1e-12
    )

    com_p = np.zeros((3, int(model.nv)), dtype=np.float64)
    com_r = np.zeros((3, int(model.nv)), dtype=np.float64)
    mujoco.mj_jacBodyCom(model, direct, com_p, com_r, body_id)
    assert not np.allclose(jacobian[0, 0:3, :], com_p[:, dofs], atol=1e-6)
    np.testing.assert_allclose(jacobian[0, 3:6, :], com_r[:, dofs], atol=1e-12)


def test_jacobian_post_step_matches_forward(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Post-step Jacobians match a fresh ``mj_forward`` after the ``mj_comPos`` refresh."""
    model = scene.model
    descriptor = backend.articulations[ARTICULATION]
    backend.write_soft_joint_torque(
        None,
        ARTICULATION,
        JOINT_NAMES,
        np.array([[0.5, -0.3, 0.2]], dtype=np.float64),
    )
    backend.step(2)
    direct = _fresh(model, backend._require_datas()[0])
    body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), "arm")
    expected = _expected_jacobian(model, direct, body_id, descriptor.joint_dof_addr)
    jacobian = backend.read_jacobian(None, ARTICULATION, "arm")
    np.testing.assert_allclose(jacobian[0], expected, atol=1e-12)


def test_jacobian_fixed_root_columns_are_joint_dofs(tmp_path: Path) -> None:
    """A fixed-root Jacobian has no base block and equals the joint-dof slice."""
    scene = _fixed_scene(tmp_path, "fixed_jacobian", FIXED_ROOT_XML, ARTICULATION)
    backend = MujocoBackend(scene)
    try:
        model = scene.model
        descriptor = backend.articulations[ARTICULATION]
        direct = _fresh(model, backend._require_datas()[0])
        body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), ARTICULATION)
        jacobian = backend.read_jacobian(None, ARTICULATION, ARTICULATION)
        assert jacobian.shape == (1, 6, len(descriptor.joint_names))
        np.testing.assert_allclose(
            jacobian[0],
            _expected_jacobian(model, direct, body_id, descriptor.joint_dof_addr),
            atol=1e-12,
        )
    finally:
        backend.close()


def test_jacobian_prop_is_rejected(tmp_path: Path) -> None:
    """Passing a prop name as ``articulation`` raises the articulation-kind error."""
    scene = _prop_scene(tmp_path)
    backend = MujocoBackend(scene)
    try:
        with pytest.raises(UnknownEntityError) as rejected:
            backend.read_jacobian(None, "pedestal", "pedestal")
        assert rejected.value.entity_kind == "articulation"
        assert rejected.value.available == (ARTICULATION,)
    finally:
        backend.close()


def test_jacobian_unknown_body_lists_available(backend: MujocoBackend) -> None:
    """An unknown body raises ``UnknownEntityError`` with descriptor body names."""
    with pytest.raises(UnknownEntityError) as rejected:
        backend.read_jacobian(None, ARTICULATION, "missing")
    assert rejected.value.entity_kind == "body"
    assert rejected.value.available == BODIES


def test_jacobian_selection_order_and_empty(multi: MujocoBackend) -> None:
    """Jacobian blocks follow request order; an empty or unknown-name selection is exact."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    ascending = multi.read_jacobian(None, ARTICULATION, "arm")
    reversed_order = multi.read_jacobian(np.array([1, 0], dtype=np.int64), ARTICULATION, "arm")
    np.testing.assert_array_equal(reversed_order[0], ascending[1])
    np.testing.assert_array_equal(reversed_order[1], ascending[0])
    empty = np.empty(0, dtype=np.int64)
    assert multi.read_jacobian(empty, ARTICULATION, "arm").shape == (
        0,
        6,
        len(JOINT_NAMES),
    )
    with pytest.raises(UnknownEntityError):
        multi.read_jacobian(empty, ARTICULATION, "missing")


def test_jacobian_no_cross_env_contamination(multi: MujocoBackend) -> None:
    """Each Jacobian block equals its own env's direct ``mj_jacBody`` slice."""
    positions = np.array([[0.1, -0.2, 0.6], [0.3, 0.4, 0.7]], dtype=np.float64)
    joint_positions = np.array([[0.2, -0.05, 0.3], [-0.1, 0.05, -0.2]], dtype=np.float64)
    joint_velocities = np.array([[0.4, 0.1, -0.2], [-0.3, 0.2, 0.1]], dtype=np.float64)
    zeros = np.zeros((2, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    multi.write_root_state(None, ARTICULATION, positions, identity, zeros, zeros)
    multi.write_articulation_joint_state(
        None, ARTICULATION, JOINT_NAMES, joint_positions, joint_velocities
    )
    multi.on_reset(np.array([0, 1], dtype=np.int64))

    model = multi.scene.model
    descriptor = multi.articulations[ARTICULATION]
    body_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), "wrist")
    jacobian = multi.read_jacobian(None, ARTICULATION, "wrist")
    for env, data in enumerate(multi._require_datas()):
        np.testing.assert_allclose(
            jacobian[env],
            _expected_jacobian(model, data, body_id, descriptor.joint_dof_addr),
            atol=1e-12,
        )
    assert not np.allclose(jacobian[0], jacobian[1], atol=1e-12)


def test_b2c3_n2_parity_after_step(
    multi: MujocoBackend, pair: tuple[MujocoBackend, MujocoBackend]
) -> None:
    """N=2 site/COM/Jacobian/AABB/distance equal two N=1 backends after step."""
    positions = np.array([[0.10, -0.02, 0.30], [0.15, 0.01, -0.20]], dtype=np.float64)
    velocities = np.array([[0.5, 0.1, -0.2], [-0.3, 0.2, 0.4]], dtype=np.float64)
    root_positions = np.array([[0.2, -0.1, 0.6], [0.4, 0.2, 0.7]], dtype=np.float64)
    root_quaternions = np.array(
        [[1.0, 0.0, 0.0, 0.0], [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]],
        dtype=np.float64,
    )
    root_linear = np.array([[0.3, -0.2, 0.1], [-0.1, 0.2, 0.05]], dtype=np.float64)
    root_angular = np.array([[0.4, 0.0, -0.8], [0.1, 0.3, 0.2]], dtype=np.float64)
    torque = np.array([[0.1, -0.2, 0.3], [0.4, 0.1, -0.5]], dtype=np.float64)

    multi.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, positions, velocities)
    multi.write_root_state(
        None,
        ARTICULATION,
        root_positions,
        root_quaternions,
        root_linear,
        root_angular,
    )
    multi.write_soft_joint_torque(None, ARTICULATION, JOINT_NAMES, torque)
    for env, single in enumerate(pair):
        single.write_articulation_joint_state(
            None,
            ARTICULATION,
            JOINT_NAMES,
            positions[env : env + 1],
            velocities[env : env + 1],
        )
        single.write_root_state(
            None,
            ARTICULATION,
            root_positions[env : env + 1],
            root_quaternions[env : env + 1],
            root_linear[env : env + 1],
            root_angular[env : env + 1],
        )
        single.write_soft_joint_torque(None, ARTICULATION, JOINT_NAMES, torque[env : env + 1])

    multi.on_reset(np.array([0, 1], dtype=np.int64))
    for single in pair:
        single.on_reset(np.array([0], dtype=np.int64))
    multi.step(2)
    for single in pair:
        single.step(2)

    multi_site = multi.read_site_pose(None, ARTICULATION, SITE)
    multi_com = multi.read_com_state(None, ARTICULATION)
    multi_jacobian = multi.read_jacobian(None, ARTICULATION, "arm")
    multi_aabb = multi.read_geometry_aabb(None, "base_geom")
    multi_distance = multi.read_geometry_distance(None, "base_geom", "floor")
    for env, single in enumerate(pair):
        single_site = single.read_site_pose(None, ARTICULATION, SITE)
        single_com = single.read_com_state(None, ARTICULATION)
        single_jacobian = single.read_jacobian(None, ARTICULATION, "arm")
        single_aabb = single.read_geometry_aabb(None, "base_geom")
        single_distance = single.read_geometry_distance(None, "base_geom", "floor")
        np.testing.assert_allclose(multi_site[0][env], single_site[0][0], atol=1e-12)
        np.testing.assert_allclose(multi_site[1][env], single_site[1][0], atol=1e-12)
        for multi_array, single_array in zip(multi_com, single_com, strict=True):
            np.testing.assert_allclose(multi_array[env], single_array[0], atol=1e-12)
        np.testing.assert_allclose(multi_jacobian[env], single_jacobian[0], atol=1e-12)
        np.testing.assert_allclose(multi_aabb[env], single_aabb[0], atol=1e-12)
        np.testing.assert_allclose(multi_distance[env], single_distance[0], atol=1e-12)
