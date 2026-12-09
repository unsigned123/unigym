"""Raw L0/L1 contact reads for the real ``mujoco`` backend.

Every test runs against a real ``MjModel``/``MjData`` and compares the backend
records with a direct ``data.contact`` + ``mj_contactForce`` scan on the same
post-step buffer.  The lane covers field equality, force signs, body filtering,
detail honesty, capability gating, snapshot ids, staleness, multi-env parity,
empty reads and ``max_points`` truncation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import mujoco
import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import (
    BackendInvariantError,
    CapabilityNotSupported,
    UnknownEntityError,
)
from unigym.backends.mujoco import MujocoBackend, MujocoScene
from unigym.backends.compose import BuiltBackend, build_backend
from unigym.contact_contract import BackendContactConfig
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import AssetInstance, Pose, Scene

FIXTURES = Path(__file__).parent / "fixtures"
PAIR_XML = FIXTURES / "contact_pair.xml"
UNNAMED_XML = FIXTURES / "contact_pair_unnamed.xml"
PAD_XML = FIXTURES / "contact_pad.xml"
BALL = "ball"
PAD = "pad"
SETTLE_STEPS = 20


def _scene(
    *,
    ball_xml: Path = PAIR_XML,
    pad_xyz: tuple[float, float, float] | None = None,
) -> MujocoScene:
    articulation = ArticulationConfig(
        name=BALL,
        model=AssetRef(mjcf=str(ball_xml)),
        root="free",
    )
    assets: tuple[AssetInstance, ...] = ()
    if pad_xyz is not None:
        assets = (
            AssetInstance(
                id=PAD,
                asset=AssetRef(mjcf=str(PAD_XML)),
                pose=Pose(xyz=pad_xyz),
                source="test:contact_pad",
                kind="static_rigid",
            ),
        )
    return MujocoScene.from_descriptions(
        Scene(name="contacts", asset_instances=assets),
        [articulation],
    )


def _backend(scene: MujocoScene, **config: bool | int | tuple[str, ...] | str) -> MujocoBackend:
    return MujocoBackend(scene, contact=BackendContactConfig(**config))


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    name = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), body_id)
    assert name is not None
    return name


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str | None:
    return mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), geom_id)


def _frame(data: mujoco.MjData, index: int) -> np.ndarray:
    return np.asarray(data.contact.frame[index], dtype=np.float64).reshape(3, 3)


def _local_force(model: mujoco.MjModel, data: mujoco.MjData, index: int) -> np.ndarray:
    local = np.zeros(6, dtype=np.float64)
    mujoco.mj_contactForce(model, data, index, local)
    return local


def _expected_l0(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bodies: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    columns = {name: column for column, name in enumerate(bodies)}
    active = np.zeros(len(bodies), dtype=np.bool_)
    force = np.zeros((len(bodies), 3), dtype=np.float64)
    for index in range(int(data.ncon)):
        geom_a = int(data.contact.geom[index, 0])
        geom_b = int(data.contact.geom[index, 1])
        body_a = _body_name(model, int(model.geom_bodyid[geom_a]))
        body_b = _body_name(model, int(model.geom_bodyid[geom_b]))
        world_force = _frame(data, index).T @ _local_force(model, data, index)[:3]
        if body_b in columns:
            active[columns[body_b]] = True
            force[columns[body_b]] += world_force
        if body_a in columns:
            active[columns[body_a]] = True
            force[columns[body_a]] -= world_force
    return active, force


@pytest.fixture
def scene(tmp_path: Path) -> MujocoScene:
    return _scene()


@pytest.fixture
def backend(scene: MujocoScene) -> Iterator[MujocoBackend]:
    instance = _backend(
        scene,
        body_info=True,
        point_info=True,
        point_detail=True,
    )
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def backend_factory(scene: MujocoScene) -> Iterator[Callable[..., MujocoBackend]]:
    created: list[MujocoBackend] = []

    def make(**config: bool | int | tuple[str, ...] | str) -> MujocoBackend:
        instance = _backend(scene, **config)
        created.append(instance)
        return instance

    yield make
    for instance in created:
        instance.close()


def test_l1_and_l0_match_direct_mjdata(backend: MujocoBackend, scene: MujocoScene) -> None:
    """Every L0/L1 field equals a direct same-buffer MuJoCo scan at 1e-12."""
    model = scene.model
    backend.step(SETTLE_STEPS)
    data = backend._require_datas()[0]
    body_info = backend.read_contact_body(None)
    points = backend.read_contact_points(None)
    assert points.snapshot_id == SETTLE_STEPS
    assert body_info.snapshot_id == SETTLE_STEPS
    assert points.physics_dt == pytest.approx(float(model.opt.timestep))
    assert int(points.counts[0]) == int(data.ncon)
    expected_ids = np.arange(int(data.ncon), dtype=np.int64)
    np.testing.assert_array_equal(points.point_id, expected_ids)
    for index in range(int(data.ncon)):
        geom_a = int(data.contact.geom[index, 0])
        geom_b = int(data.contact.geom[index, 1])
        local = _local_force(model, data, index)
        frame = _frame(data, index)
        np.testing.assert_allclose(
            points.position[index],
            np.asarray(data.contact.pos[index], dtype=np.float64),
            atol=1e-12,
        )
        np.testing.assert_allclose(points.normal_a_to_b[index], frame[0], atol=1e-12)
        np.testing.assert_allclose(
            points.force_on_b[index],
            frame.T @ local[:3],
            atol=1e-12,
        )
        tangent = np.array([0.0, local[1], local[2]], dtype=np.float64)
        np.testing.assert_allclose(points.friction[index], frame.T @ tangent, atol=1e-12)
        np.testing.assert_allclose(
            points.separation[index],
            np.asarray(data.contact.dist[index], dtype=np.float64),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            points.impulse_on_b[index],
            points.force_on_b[index] * points.physics_dt,
            atol=1e-12,
        )
        assert points.body_a[index] == _body_name(model, int(model.geom_bodyid[geom_a]))
        assert points.body_b[index] == _body_name(model, int(model.geom_bodyid[geom_b]))
        assert points.collider_a[index] == _geom_name(model, geom_a)
        assert points.collider_b[index] == _geom_name(model, geom_b)
    expected_active, expected_force = _expected_l0(model, data, body_info.bodies)
    np.testing.assert_array_equal(body_info.active[0], expected_active)
    np.testing.assert_allclose(body_info.force[0], expected_force, atol=1e-12)
    assert body_info.net_moment is None
    assert backend.capabilities.contact_moment_read is False


def test_floor_force_sign_and_l0_world_exclusion(backend: MujocoBackend) -> None:
    """The ball receives upward floor force; ``world`` is never an L0 column."""
    backend.step(SETTLE_STEPS)
    points = backend.read_contact_points(None)
    body_info = backend.read_contact_body(None)
    assert points.counts.tolist() == [1]
    assert points.body_a == ("world",)
    assert points.body_b == (BALL,)
    assert float(points.force_on_b[0, 2]) == pytest.approx(9.81, abs=0.3)
    ball_column = body_info.bodies.index(BALL)
    assert body_info.active[0, ball_column]
    np.testing.assert_allclose(
        body_info.force[0, ball_column],
        points.force_on_b[0],
        atol=1e-12,
    )
    assert "world" not in body_info.bodies
    assert BALL in body_info.bodies


def test_body_filter_any_both_and_l0_world_exclusion() -> None:
    """Any matches one side; both needs two scene bodies; L0 ignores the filter."""
    side_scene = _scene(pad_xyz=(0.2, 0.0, 0.1))
    any_backend = _backend(
        side_scene,
        body_info=True,
        point_info=True,
        bodies=(BALL, PAD),
    )
    both_backend = _backend(
        side_scene,
        body_info=True,
        point_info=True,
        bodies=(BALL, PAD),
        body_match="both",
    )
    ball_sides_backend = _backend(
        side_scene,
        point_info=True,
        bodies=(BALL,),
        body_match="both",
    )
    try:
        for instance in (any_backend, both_backend, ball_sides_backend):
            instance.step(1)
        any_points = any_backend.read_contact_points(None)
        both_points = both_backend.read_contact_points(None)
        ball_sides_points = ball_sides_backend.read_contact_points(None)
        assert any_points.counts.tolist() == [2]
        assert set(zip(any_points.body_a, any_points.body_b, strict=True)) == {
            ("world", BALL),
            (BALL, PAD),
        }
        assert both_points.counts.tolist() == [1]
        assert both_points.body_a == (BALL,)
        assert both_points.body_b == (PAD,)
        assert ball_sides_points.counts.tolist() == [0]
        any_body = any_backend.read_contact_body(None)
        both_body = both_backend.read_contact_body(None)
        np.testing.assert_array_equal(any_body.active, both_body.active)
        np.testing.assert_allclose(any_body.force, both_body.force, atol=1e-12)
        assert "world" not in both_body.bodies
        assert both_body.bodies == (BALL, PAD)
    finally:
        any_backend.close()
        both_backend.close()
        ball_sides_backend.close()


def test_body_filter_rejects_world_and_unknown_names() -> None:
    """An explicit ``world`` or unknown L0 name fails at build time."""
    scene = _scene()
    with pytest.raises(UnknownEntityError):
        _backend(scene, body_info=True, bodies=("world",))
    with pytest.raises(UnknownEntityError):
        _backend(scene, body_info=True, bodies=("missing",))


def test_detail_honesty_and_unnamed_colliders() -> None:
    """Detail off is all ``None``; an unnamed geom is a ``None`` entry."""
    scene = _scene()
    plain = _backend(scene, point_info=True)
    detailed = _backend(scene, point_info=True, point_detail=True)
    unnamed_scene = _scene(ball_xml=UNNAMED_XML)
    unnamed = _backend(unnamed_scene, point_info=True, point_detail=True)
    try:
        for instance in (plain, detailed, unnamed):
            instance.step(SETTLE_STEPS)
        plain_points = plain.read_contact_points(None)
        assert plain_points.separation is None
        assert plain_points.friction is None
        assert plain_points.collider_a is None
        assert plain_points.collider_b is None
        detailed_points = detailed.read_contact_points(None)
        assert detailed_points.separation is not None
        assert detailed_points.friction is not None
        assert detailed_points.collider_a == ("floor",)
        assert detailed_points.collider_b == ("ball_geom",)
        unnamed_points = unnamed.read_contact_points(None)
        assert unnamed_points.collider_a == (None,)
        assert unnamed_points.collider_b == ("ball_geom",)
    finally:
        plain.close()
        detailed.close()
        unnamed.close()


def test_capability_gates_and_default_config(backend_factory: Callable[..., MujocoBackend]) -> None:
    """Each contact bool is derived from its own build request."""
    default = backend_factory()
    assert default._contacts is None
    assert default.capabilities.contact_body_read is False
    assert default.capabilities.contact_read is False
    assert default.capabilities.contact_detail_read is False
    assert default.capabilities.contact_moment_read is False
    assert default.capabilities.contact_constraint_read is False
    assert default.capabilities.contact_wrench_read is False
    default.step(1)
    with pytest.raises(CapabilityNotSupported):
        default.read_contact_body(None)
    with pytest.raises(CapabilityNotSupported):
        default.read_contact_points(None)

    body_only = backend_factory(body_info=True)
    assert body_only.capabilities.contact_body_read is True
    assert body_only.capabilities.contact_read is False
    body_only.step(1)
    assert body_only.read_contact_body(None).bodies
    with pytest.raises(CapabilityNotSupported):
        body_only.read_contact_points(None)

    points_only = backend_factory(point_info=True)
    assert points_only.capabilities.contact_body_read is False
    assert points_only.capabilities.contact_read is True
    assert points_only.capabilities.contact_detail_read is False
    points_only.step(1)
    assert points_only.read_contact_points(None).counts.tolist() == [1]
    with pytest.raises(CapabilityNotSupported):
        points_only.read_contact_body(None)

    detailed = backend_factory(point_info=True, point_detail=True)
    assert detailed.capabilities.contact_read is True
    assert detailed.capabilities.contact_detail_read is True
    assert detailed.capabilities.contact_body_read is False


def test_snapshot_ids_and_filtered_engine_point_ids() -> None:
    """``snapshot_id`` tracks mj_step; a filtered read keeps engine indices."""
    scene = _scene(pad_xyz=(0.2, 0.0, 0.1))
    backend = _backend(scene, point_info=True, bodies=(PAD,))
    try:
        backend.step(3)
        points = backend.read_contact_points(None)
        assert points.snapshot_id == 3
        backend.step(1)
        points = backend.read_contact_points(None)
        assert points.snapshot_id == 4
        assert points.counts.tolist() == [1]
        assert points.point_id.tolist() == [1]
        assert points.body_a == (BALL,)
        assert points.body_b == (PAD,)
    finally:
        backend.close()


def test_state_write_and_reset_staleness() -> None:
    """A state write makes only its env stale; reset and step refresh it."""
    scene = _scene()
    backend = MujocoBackend(
        scene,
        num_envs=2,
        contact=BackendContactConfig(point_info=True),
    )
    try:
        backend.step(1)
        backend.write_root_state(
            np.array([0], dtype=np.int64),
            BALL,
            np.array([[0.0, 0.0, 0.5]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        with pytest.raises(BackendInvariantError):
            backend.read_contact_points(np.array([0], dtype=np.int64))
        assert backend.read_contact_points(np.array([1], dtype=np.int64)).counts.tolist() == [1]
        backend.on_reset(np.array([0], dtype=np.int64))
        refreshed = backend.read_contact_points(np.array([0], dtype=np.int64))
        assert refreshed.snapshot_id == 1
        data = backend._require_datas()[0]
        assert refreshed.counts.tolist() == [int(data.ncon)]
        if int(data.ncon):
            geom_a = int(data.contact.geom[0, 0])
            assert refreshed.body_a[0] == _body_name(
                scene.model,
                int(scene.model.geom_bodyid[geom_a]),
            )
        backend.write_root_state(
            np.array([1], dtype=np.int64),
            BALL,
            np.array([[0.0, 0.0, 0.5]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        backend.step(1)
        both = backend.read_contact_points(None)
        assert both.snapshot_id == 2
        assert both.counts.tolist() == [0, 0]
    finally:
        backend.close()


def test_multi_env_selection_and_n1_parity() -> None:
    """N=2 selection follows request order and equals two N=1 backends."""
    scene = _scene(pad_xyz=(0.2, 0.0, 0.1))
    config = BackendContactConfig(body_info=True, point_info=True, point_detail=True)
    two = MujocoBackend(scene, num_envs=2, contact=config)
    first = MujocoBackend(scene, contact=config)
    second = MujocoBackend(scene, contact=config)
    try:
        two.write_root_state(
            np.array([1], dtype=np.int64),
            BALL,
            np.array([[-0.6, 0.0, 0.1]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        second.write_root_state(
            None,
            BALL,
            np.array([[-0.6, 0.0, 0.1]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        for instance in (two, first, second):
            instance.step(1)
        selected = two.read_contact_points(np.array([1, 0], dtype=np.int64))
        assert selected.env_ids.tolist() == [1, 0]
        assert selected.counts.tolist() == [1, 2]
        second_points = second.read_contact_points(None)
        first_points = first.read_contact_points(None)
        np.testing.assert_array_equal(
            selected.point_id,
            np.concatenate((second_points.point_id, first_points.point_id)),
        )
        np.testing.assert_allclose(
            selected.force_on_b,
            np.concatenate((second_points.force_on_b, first_points.force_on_b)),
            atol=1e-12,
        )
        selected_body = two.read_contact_body(np.array([1, 0], dtype=np.int64))
        first_body = first.read_contact_body(None)
        second_body = second.read_contact_body(None)
        np.testing.assert_array_equal(
            selected_body.active,
            np.concatenate((second_body.active, first_body.active)),
        )
        np.testing.assert_allclose(
            selected_body.force,
            np.concatenate((second_body.force, first_body.force)),
            atol=1e-12,
        )
        assert selected.snapshot_id == first_points.snapshot_id == second_points.snapshot_id
    finally:
        two.close()
        first.close()
        second.close()


def test_empty_selection_and_no_contacts() -> None:
    """No contacts and an empty selection both return valid empty records."""
    scene = _scene()
    backend = _backend(scene, body_info=True, point_info=True, point_detail=True)
    try:
        backend.write_root_state(
            None,
            BALL,
            np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        backend.step(1)
        points = backend.read_contact_points(None)
        assert points.counts.tolist() == [0]
        assert points.point_id.shape == (0,)
        assert points.body_a == ()
        assert points.position.shape == (0, 3)
        assert points.normal_a_to_b.shape == (0, 3)
        assert points.force_on_b.shape == (0, 3)
        assert points.impulse_on_b.shape == (0, 3)
        assert points.separation is not None and points.separation.shape == (0,)
        assert points.truncated is False
        body = backend.read_contact_body(None)
        assert not body.active.any()
        np.testing.assert_array_equal(body.force, np.zeros_like(body.force))
        empty_points = backend.read_contact_points(np.array([], dtype=np.int64))
        assert empty_points.env_ids.shape == (0,)
        assert empty_points.counts.shape == (0,)
        assert empty_points.body_a == ()
        empty_body = backend.read_contact_body(np.array([], dtype=np.int64))
        assert empty_body.env_ids.shape == (0,)
        assert empty_body.bodies == body.bodies
    finally:
        backend.close()


def test_max_points_truncation_marks_truncated_and_keeps_l0() -> None:
    """A capped L1 read is a sample; L0 still aggregates every contact."""
    scene = _scene(pad_xyz=(0.2, 0.0, 0.1))
    capped = _backend(scene, body_info=True, point_info=True, max_points=1)
    full = _backend(scene, body_info=True, point_info=True)
    try:
        capped.step(1)
        full.step(1)
        capped_points = capped.read_contact_points(None)
        full_points = full.read_contact_points(None)
        assert full_points.counts.tolist() == [2]
        assert capped_points.counts.tolist() == [1]
        assert capped_points.truncated is True
        assert full_points.truncated is False
        assert capped_points.point_id.tolist() == [0]
        capped_body = capped.read_contact_body(None)
        full_body = full.read_contact_body(None)
        np.testing.assert_array_equal(capped_body.active, full_body.active)
        np.testing.assert_allclose(capped_body.force, full_body.force, atol=1e-12)
    finally:
        capped.close()
        full.close()


def _build_with_contact(**config: bool | int | tuple[str, ...] | str) -> BuiltBackend:
    scene = Scene(name="contacts")
    articulation = ArticulationConfig(
        name=BALL,
        model=AssetRef(mjcf=str(PAIR_XML)),
        root="free",
    )
    return build_backend(
        scene=scene,
        articulations=[articulation],
        profiles={},
        sim_dt=0.002,
        num_envs=1,
        contact=BackendContactConfig(**config),
    )


def test_build_backend_threads_the_contact_request_into_capabilities() -> None:
    """A build-time contact request is visible on the constructed backend."""
    built = _build_with_contact(body_info=True)
    try:
        capabilities = built.backend.capabilities
        assert capabilities.contact_body_read is True
        assert capabilities.contact_read is False
        assert capabilities.contact_detail_read is False
    finally:
        built.backend.close()


def test_build_backend_without_a_contact_request_captures_nothing() -> None:
    """A default build exposes no contact capability."""
    scene = Scene(name="contacts")
    articulation = ArticulationConfig(
        name=BALL,
        model=AssetRef(mjcf=str(PAIR_XML)),
        root="free",
    )
    built = build_backend(
        scene=scene,
        articulations=[articulation],
        profiles={},
        sim_dt=0.002,
        num_envs=1,
    )
    try:
        capabilities = built.backend.capabilities
        assert capabilities.contact_body_read is False
        assert capabilities.contact_read is False
        assert capabilities.contact_detail_read is False
    finally:
        built.backend.close()


def test_build_backend_rejects_a_requested_body_absent_from_the_scene() -> None:
    """An unknown requested contact body fails at backend construction."""
    with pytest.raises(UnknownEntityError, match="missing"):
        _build_with_contact(body_info=True, bodies=("missing",))
