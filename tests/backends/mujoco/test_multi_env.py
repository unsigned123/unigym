"""Multi-environment behaviour of the real ``mujoco_next`` backend.

The neutral contract's multi-env semantics are proved cross-backend in
``tests/conformance/test_backend_contract_fake.py``.  This module proves that
``MujocoBackend`` honours them with independent ``MjData`` objects: env-major
reads, selected writes and ``on_reset``, step-all, N=2 parity against two N=1
backends, and gated-read selection validation.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import (
    BackendClosedError,
    BackendInvariantError,
    CapabilityNotSupported,
    InvalidBackendRequest,
)
from unigym.backends.mujoco_next import MujocoBackend, MujocoScene
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_backend.xml"
ARTICULATION = "base"
JOINT_NAMES = ("shoulder", "prism", "roll")
BODIES = ("base", "arm", "slider", "wrist")


def _scene(tmp_path: Path) -> MujocoScene:
    path = tmp_path / "model.xml"
    path.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    articulation = ArticulationConfig(
        name=ARTICULATION,
        model=AssetRef(mjcf=str(path)),
        root="free",
    )
    return MujocoScene.from_descriptions(Scene(name="mujoco_next"), [articulation])


@pytest.fixture
def scene(tmp_path: Path) -> MujocoScene:
    return _scene(tmp_path)


@pytest.fixture
def multi(scene: MujocoScene) -> Iterator[MujocoBackend]:
    backend = MujocoBackend(scene, num_envs=2)
    try:
        yield backend
    finally:
        backend.close()


@pytest.fixture
def pair(scene: MujocoScene) -> Iterator[tuple[MujocoBackend, MujocoBackend]]:
    first = MujocoBackend(scene)
    second = MujocoBackend(scene)
    try:
        yield first, second
    finally:
        first.close()
        second.close()


def _assert_parity(
    multi: MujocoBackend,
    pair: tuple[MujocoBackend, MujocoBackend],
    atol: float = 1e-12,
) -> None:
    multi_joint = multi.read_articulation_joint_state(None, ARTICULATION)
    multi_root = multi.read_root_state(None, ARTICULATION)
    for env in (0, 1):
        single = pair[env]
        single_joint = single.read_articulation_joint_state(None, ARTICULATION)
        np.testing.assert_allclose(multi_joint[0][env], single_joint[0][0], atol=atol)
        np.testing.assert_allclose(multi_joint[1][env], single_joint[1][0], atol=atol)
        single_root = single.read_root_state(None, ARTICULATION)
        for multi_array, single_array in zip(multi_root, single_root, strict=True):
            np.testing.assert_allclose(multi_array[env], single_array[0], atol=atol)
        for body in BODIES:
            multi_pose = multi.read_body_pose(None, ARTICULATION, body)
            single_pose = single.read_body_pose(None, ARTICULATION, body)
            np.testing.assert_allclose(multi_pose[0][env], single_pose[0][0], atol=atol)
            np.testing.assert_allclose(multi_pose[1][env], single_pose[1][0], atol=atol)


def test_two_env_rows_match_two_single_env_backends(
    multi: MujocoBackend, pair: tuple[MujocoBackend, MujocoBackend]
) -> None:
    """N=2 reads equal two N=1 backends after identical writes and reset."""
    positions = np.array([[0.10, -0.02, 0.30], [0.15, 0.01, -0.20]], dtype=np.float64)
    velocities = np.array([[0.5, 0.1, -0.2], [-0.3, 0.2, 0.4]], dtype=np.float64)
    root_positions = np.array([[0.2, -0.1, 0.6], [0.4, 0.2, 0.7]], dtype=np.float64)
    root_quaternions = np.array(
        [[1.0, 0.0, 0.0, 0.0], [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]],
        dtype=np.float64,
    )
    root_linear = np.array([[0.3, -0.2, 0.1], [-0.1, 0.2, 0.05]], dtype=np.float64)
    root_angular = np.array([[0.4, 0.0, -0.8], [0.1, 0.3, 0.2]], dtype=np.float64)

    multi.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, positions, velocities)
    multi.write_root_state(
        None,
        ARTICULATION,
        root_positions,
        root_quaternions,
        root_linear,
        root_angular,
    )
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

    multi.on_reset(np.array([0, 1], dtype=np.int64))
    for single in pair:
        single.on_reset(np.array([0], dtype=np.int64))

    _assert_parity(multi, pair)


def test_two_env_step_matches_two_single_env_backends(
    multi: MujocoBackend, pair: tuple[MujocoBackend, MujocoBackend]
) -> None:
    """Different per-env controls step identically to two N=1 backends."""
    positions = np.array([[0.10, -0.02, 0.30], [0.15, 0.01, -0.20]], dtype=np.float64)
    multi.write_articulation_joint_state(
        None, ARTICULATION, JOINT_NAMES, positions, np.zeros_like(positions)
    )
    for env, single in enumerate(pair):
        single.write_articulation_joint_state(
            None,
            ARTICULATION,
            JOINT_NAMES,
            positions[env : env + 1],
            np.zeros((1, len(JOINT_NAMES)), dtype=np.float64),
        )

    native = np.array([[1.0], [2.0]], dtype=np.float64)
    soft = np.array([[0.1, -0.2, 0.3], [0.4, 0.1, -0.5]], dtype=np.float64)
    multi.write_native_joint_torque_target(None, ARTICULATION, ("roll",), native)
    multi.write_soft_joint_torque(None, ARTICULATION, JOINT_NAMES, soft)
    for env, single in enumerate(pair):
        single.write_native_joint_torque_target(
            None, ARTICULATION, ("roll",), native[env : env + 1]
        )
        single.write_soft_joint_torque(
            None,
            ARTICULATION,
            JOINT_NAMES,
            soft[env : env + 1],
        )

    multi.step(5)
    for single in pair:
        single.step(5)

    _assert_parity(multi, pair)


def test_selected_write_changes_only_the_target_env(multi: MujocoBackend) -> None:
    """Writing env 1 leaves env 0 at its initial state."""
    before, _ = multi.read_articulation_joint_state(None, ARTICULATION)
    written = np.array([[0.11, 0.02, -0.33]], dtype=np.float64)
    multi.write_articulation_joint_state(
        np.array([1], dtype=np.int64), ARTICULATION, JOINT_NAMES, written
    )
    after, _ = multi.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1], written[0])


def test_selected_read_preserves_request_order(multi: MujocoBackend) -> None:
    """An explicit ``[1, 0]`` selection returns rows in request order."""
    positions = np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float64)
    multi.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, positions)
    position, _ = multi.read_articulation_joint_state(
        np.array([1, 0], dtype=np.int64), ARTICULATION
    )
    np.testing.assert_array_equal(position[0], positions[1])
    np.testing.assert_array_equal(position[1], positions[0])


def test_duplicate_env_ids_are_rejected(multi: MujocoBackend) -> None:
    """Duplicates are rejected on reads, writes and ``on_reset``."""
    zeros = np.zeros((2, len(JOINT_NAMES)), dtype=np.float64)
    for ids in ([0, 0], [1, 1]):
        selection = np.array(ids, dtype=np.int64)
        with pytest.raises(InvalidBackendRequest, match="duplicate-free env ids"):
            multi.read_articulation_joint_state(selection, ARTICULATION)
        with pytest.raises(InvalidBackendRequest, match="duplicate-free env ids"):
            multi.read_root_state(selection, ARTICULATION)
        with pytest.raises(InvalidBackendRequest, match="duplicate-free env ids"):
            multi.write_articulation_joint_state(selection, ARTICULATION, JOINT_NAMES, zeros)
        with pytest.raises(InvalidBackendRequest, match="duplicate-free env ids"):
            multi.on_reset(selection)


def test_out_of_range_env_ids_are_rejected(multi: MujocoBackend) -> None:
    """Out-of-range ids are rejected on every verb."""
    zeros = np.zeros((1, len(JOINT_NAMES)), dtype=np.float64)
    for ids in ([2], [-1]):
        selection = np.array(ids, dtype=np.int64)
        with pytest.raises(InvalidBackendRequest):
            multi.read_articulation_joint_state(selection, ARTICULATION)
        with pytest.raises(InvalidBackendRequest):
            multi.read_root_state(selection, ARTICULATION)
        with pytest.raises(InvalidBackendRequest):
            multi.write_articulation_joint_state(selection, ARTICULATION, JOINT_NAMES, zeros)
        with pytest.raises(InvalidBackendRequest):
            multi.on_reset(selection)


def test_empty_selection_is_a_noop(
    multi: MujocoBackend, pair: tuple[MujocoBackend, MujocoBackend]
) -> None:
    """An empty selection returns zero rows and touches nothing, for N=2 and N=1."""
    empty_ids = np.empty(0, dtype=np.int64)
    column = len(JOINT_NAMES)
    joint_position = np.empty((0, column), dtype=np.float64)
    joint_velocity = np.empty((0, column), dtype=np.float64)
    root_vector = np.empty((0, 3), dtype=np.float64)
    root_quaternion = np.empty((0, 4), dtype=np.float64)
    control = np.empty((0, 1), dtype=np.float64)

    for backend in (multi, pair[0]):
        before = backend.read_articulation_joint_state(None, ARTICULATION)
        before_root = backend.read_root_state(None, ARTICULATION)

        assert backend.read_articulation_joint_state(empty_ids, ARTICULATION)[0].shape == (
            0,
            column,
        )
        assert backend.read_root_state(empty_ids, ARTICULATION)[0].shape == (0, 3)

        backend.write_articulation_joint_state(
            empty_ids, ARTICULATION, JOINT_NAMES, joint_position, joint_velocity
        )
        backend.write_root_state(
            empty_ids,
            ARTICULATION,
            root_vector,
            root_quaternion,
            root_vector,
            root_vector,
        )
        backend.write_native_joint_torque_target(empty_ids, ARTICULATION, ("roll",), control)
        backend.write_soft_joint_torque(empty_ids, ARTICULATION, JOINT_NAMES, joint_position)
        backend.on_reset(empty_ids)

        np.testing.assert_array_equal(
            backend.read_articulation_joint_state(None, ARTICULATION)[0], before[0]
        )
        after_root = backend.read_root_state(None, ARTICULATION)
        for after_array, before_array in zip(after_root, before_root, strict=True):
            np.testing.assert_array_equal(after_array, before_array)


def test_on_reset_clears_only_selected_env_transients(multi: MujocoBackend) -> None:
    """Selected transients clear, unselected transients survive, qpos/qvel stay."""
    positions = np.array([[0.10, -0.02, 0.30], [0.10, -0.02, 0.30]], dtype=np.float64)
    multi.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, positions)
    before, _ = multi.read_articulation_joint_state(None, ARTICULATION)

    datas = multi._require_datas()
    for data in datas:
        data.ctrl[:] = 1.0
        data.qfrc_applied[:] = 2.0
        data.xfrc_applied[:] = 3.0
        data.qacc_warmstart[:] = 4.0

    multi.on_reset(np.array([0], dtype=np.int64))

    np.testing.assert_array_equal(datas[0].ctrl, np.zeros_like(datas[0].ctrl))
    np.testing.assert_array_equal(datas[0].qfrc_applied, np.zeros_like(datas[0].qfrc_applied))
    np.testing.assert_array_equal(datas[0].xfrc_applied, np.zeros_like(datas[0].xfrc_applied))
    np.testing.assert_array_equal(datas[0].qacc_warmstart, np.zeros_like(datas[0].qacc_warmstart))
    np.testing.assert_array_equal(datas[1].ctrl, np.ones_like(datas[1].ctrl))
    np.testing.assert_array_equal(datas[1].qfrc_applied, np.full_like(datas[1].qfrc_applied, 2.0))
    np.testing.assert_array_equal(datas[1].xfrc_applied, np.full_like(datas[1].xfrc_applied, 3.0))
    np.testing.assert_array_equal(
        datas[1].qacc_warmstart, np.full_like(datas[1].qacc_warmstart, 4.0)
    )

    np.testing.assert_array_equal(
        multi.read_articulation_joint_state(None, ARTICULATION)[0], before
    )

    multi.step(1)
    after, _ = multi.read_articulation_joint_state(None, ARTICULATION)
    np.testing.assert_array_equal(datas[0].ctrl, np.zeros_like(datas[0].ctrl))
    np.testing.assert_array_equal(datas[1].ctrl, np.ones_like(datas[1].ctrl))
    assert not np.allclose(after[0], after[1], atol=1e-12)


def test_step_advances_every_env(multi: MujocoBackend) -> None:
    """One step advances both rows; ``step(0)`` advances neither."""
    before, _ = multi.read_articulation_joint_state(None, ARTICULATION)
    multi.step(0)
    np.testing.assert_array_equal(
        multi.read_articulation_joint_state(None, ARTICULATION)[0], before
    )

    multi.write_soft_joint_torque(
        None,
        ARTICULATION,
        JOINT_NAMES,
        np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=np.float64),
    )
    started, _ = multi.read_articulation_joint_state(None, ARTICULATION)
    multi.step(1)
    after, _ = multi.read_articulation_joint_state(None, ARTICULATION)
    assert not np.allclose(after[0], started[0], atol=1e-12)
    assert not np.allclose(after[1], started[1], atol=1e-12)


def test_constructor_validates_num_envs(scene: MujocoScene) -> None:
    """``num_envs`` is validated by settings and creates one data per env."""
    for bad in (0, -1, True, 1.0, "2"):
        with pytest.raises(BackendInvariantError):
            MujocoBackend(scene, num_envs=bad)

    backend = MujocoBackend(scene, num_envs=3)
    try:
        assert backend.settings.num_envs == 3
        assert backend.capabilities.multi_env is True
        assert len(backend._require_datas()) == 3
        assert not hasattr(scene, "num_envs")
    finally:
        backend.close()


def test_gated_and_b2c3_reads_validate_multi_env_selection(multi: MujocoBackend) -> None:
    """Valid N=2 selections reach implemented reads or the gate; bad ids fail first."""
    valid = np.array([1, 0], dtype=np.int64)
    gated = (
        lambda ids: multi.read_camera_frame(ids, "side"),
        lambda ids: multi.read_contact_manifold(ids, "group"),
    )
    for read in gated:
        with pytest.raises(CapabilityNotSupported):
            read(valid)
        with pytest.raises(InvalidBackendRequest):
            read(np.array([0, 0], dtype=np.int64))
        with pytest.raises(InvalidBackendRequest):
            read(np.array([2], dtype=np.int64))

    implemented = (
        lambda ids: multi.read_site_pose(ids, ARTICULATION, "probe"),
        lambda ids: multi.read_com_state(ids, ARTICULATION),
        lambda ids: multi.read_jacobian(ids, ARTICULATION, "arm"),
        lambda ids: multi.read_geometry_aabb(ids, "arm_geom"),
        lambda ids: multi.read_geometry_distance(ids, "arm_geom", "base_geom"),
    )
    for read in implemented:
        result = read(valid)
        arrays = result if isinstance(result, tuple) else (result,)
        for array in arrays:
            assert array.shape[0] == 2
        with pytest.raises(InvalidBackendRequest):
            read(np.array([0, 0], dtype=np.int64))
        with pytest.raises(InvalidBackendRequest):
            read(np.array([2], dtype=np.int64))


def test_close_guards_every_env(scene: MujocoScene) -> None:
    """After close every verb raises and ``close`` stays idempotent."""
    backend = MujocoBackend(scene, num_envs=2)
    backend.close()
    backend.close()

    zeros = np.zeros((1, len(JOINT_NAMES)), dtype=np.float64)
    zero3 = np.zeros((1, 3), dtype=np.float64)
    identity = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    verbs = (
        lambda: backend.read_articulation_joint_state(None, ARTICULATION),
        lambda: backend.read_root_state(None, ARTICULATION),
        lambda: backend.read_body_pose(None, ARTICULATION, "arm"),
        lambda: backend.write_articulation_joint_state(None, ARTICULATION, JOINT_NAMES, zeros),
        lambda: backend.write_root_state(None, ARTICULATION, zero3, identity, zero3, zero3),
        lambda: backend.write_soft_joint_torque(None, ARTICULATION, JOINT_NAMES, zeros),
        lambda: backend.step(1),
        lambda: backend.on_reset(np.array([0], dtype=np.int64)),
    )
    for verb in verbs:
        with pytest.raises(BackendClosedError):
            verb()
