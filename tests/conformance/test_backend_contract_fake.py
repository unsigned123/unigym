"""Conformance of the neutral backend contract against the fake backend.

Runs the same explicit typed read/write cases at ``num_envs == 1`` and
``num_envs == 2`` without any real simulator, tensor or GPU.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from tests._support.fakes.backend_contract import (
    ARTICULATION_NAME,
    JOINTED_PROP_JOINTS,
    JOINTED_PROP_NAME,
    PROP_NAME,
    FakeSceneBackend,
    make_backend,
)
from unigym.backend_contract import (
    Backend,
    BackendCapabilities,
    BackendClosedError,
    BackendInvariantError,
    CapabilityNotSupported,
    InvalidBackendRequest,
    UnknownEntityError,
)


@pytest.fixture(params=(1, 2), ids=("N1", "N2"))
def num_envs(request: pytest.FixtureRequest) -> int:
    return int(request.param)


@pytest.fixture
def backend(num_envs: int) -> Iterator[FakeSceneBackend]:
    instance = make_backend(num_envs)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture
def backend_n2() -> Iterator[FakeSceneBackend]:
    instance = make_backend(2)
    try:
        yield instance
    finally:
        instance.close()


def _write_joint(
    backend: Backend,
    env_ids: np.ndarray | None,
    position: np.ndarray,
    velocity: np.ndarray | None = None,
    *,
    joint_names: tuple[str, ...] = ("shoulder", "elbow"),
) -> None:
    backend.write_articulation_joint_state(
        env_ids,
        ARTICULATION_NAME,
        joint_names,
        np.asarray(position, dtype=np.float64),
        None if velocity is None else np.asarray(velocity, dtype=np.float64),
    )


def _write_native_torque(
    backend: Backend,
    target: np.ndarray,
    env_ids: np.ndarray | None = None,
) -> None:
    backend.write_native_joint_torque_target(
        env_ids,
        ARTICULATION_NAME,
        ("shoulder", "elbow"),
        np.asarray(target, dtype=np.float64),
    )


def _write_soft_torque(
    backend: Backend,
    torque: np.ndarray,
    env_ids: np.ndarray | None = None,
) -> None:
    backend.write_soft_joint_torque(
        env_ids,
        ARTICULATION_NAME,
        ("shoulder", "elbow"),
        np.asarray(torque, dtype=np.float64),
    )


def test_capabilities_settings_and_props_are_stable(backend: FakeSceneBackend) -> None:
    """Capabilities, settings and prop descriptors are stable and immutable."""
    caps = backend.capabilities
    assert caps.multi_env is True
    assert caps.state_write is True
    assert caps.native_position_control is True
    assert caps.native_velocity_control is True
    assert caps.native_torque_control is True
    assert caps.soft_torque_control is True
    assert caps.props is True
    assert caps.camera_read is False
    assert caps.contact_read is False
    assert backend.settings.name == "fake"
    assert backend.settings.num_envs == int(backend.settings.env_ids.shape[0])
    assert set(backend.props) == {PROP_NAME, JOINTED_PROP_NAME}
    assert backend.scene.describes().name == "fake"


def test_reads_return_shapes_dtype_and_row_order(backend: FakeSceneBackend) -> None:
    """Baseline reads return direct float64 C-contiguous arrays in env order."""
    count = backend.settings.num_envs
    position, velocity = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    for array in (position, velocity):
        assert array.shape == (count, 2)
        assert array.dtype == np.dtype(np.float64)
        assert array.flags["C_CONTIGUOUS"]
    root_position, root_quaternion, root_linear, root_angular = backend.read_root_state(
        None, ARTICULATION_NAME
    )
    assert root_position.shape == (count, 3)
    assert root_quaternion.shape == (count, 4)
    assert root_linear.shape == (count, 3)
    assert root_angular.shape == (count, 3)
    body_position, body_quaternion = backend.read_body_pose(None, ARTICULATION_NAME, "tip")
    assert body_position.shape == (count, 3)
    assert body_quaternion.shape == (count, 4)
    site_position, site_quaternion = backend.read_site_pose(None, ARTICULATION_NAME, "ee")
    assert site_position.shape == (count, 3)
    assert site_quaternion.shape == (count, 4)
    com_position, com_velocity = backend.read_com_state(None, ARTICULATION_NAME)
    assert com_position.shape == (count, 3)
    assert com_velocity.shape == (count, 3)


def test_read_articulation_joint_state_can_select_columns(backend: FakeSceneBackend) -> None:
    """Explicit joint names fix the returned columns in request order."""
    count = backend.settings.num_envs
    _write_joint(backend, None, np.tile(np.array([[1.0, 2.0]]), (count, 1)))
    position, velocity = backend.read_articulation_joint_state(None, ARTICULATION_NAME, ("elbow",))
    np.testing.assert_array_equal(position, np.full((count, 1), 2.0))
    np.testing.assert_array_equal(velocity, np.zeros((count, 1)))


def test_read_explicit_ids_preserve_order(backend: FakeSceneBackend) -> None:
    """A duplicate-free explicit id selection keeps its order."""
    count = backend.settings.num_envs
    rows = np.arange(1, count + 1, dtype=np.float64).reshape(count, 1)
    position = rows * np.ones((1, 2), dtype=np.float64)
    _write_joint(backend, None, position)
    ids = np.arange(count - 1, -1, -1, dtype=np.int64)
    result, _ = backend.read_articulation_joint_state(ids, ARTICULATION_NAME)
    np.testing.assert_array_equal(result, position[ids])


def test_duplicate_env_ids_are_rejected(backend: FakeSceneBackend) -> None:
    """Every id-accepting verb rejects a duplicate selection."""
    count = backend.settings.num_envs
    duplicates = np.array([count - 1, count - 1], dtype=np.int64)
    with pytest.raises(InvalidBackendRequest) as excinfo:
        backend.read_articulation_joint_state(duplicates, ARTICULATION_NAME)
    assert "duplicate-free env ids" in str(excinfo.value)
    with pytest.raises(InvalidBackendRequest):
        backend.read_root_state(duplicates, ARTICULATION_NAME)
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            duplicates,
            ARTICULATION_NAME,
            ("shoulder", "elbow"),
            np.zeros((2, 2), dtype=np.float64),
        )
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            duplicates,
            ARTICULATION_NAME,
            np.zeros((2, 3), dtype=np.float64),
            np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (2, 1)),
            np.zeros((2, 3), dtype=np.float64),
            np.zeros((2, 3), dtype=np.float64),
        )
    with pytest.raises(InvalidBackendRequest):
        backend.on_reset(duplicates)


def test_single_env_backend_accepts_only_none_or_zero() -> None:
    """A multi-env-disabled backend accepts ``None``/``[0]`` and nothing else."""
    backend = make_backend(1, BackendCapabilities(multi_env=False))
    try:
        assert backend.read_articulation_joint_state(None, ARTICULATION_NAME)[0].shape == (1, 2)
        assert backend.read_articulation_joint_state([0], ARTICULATION_NAME)[0].shape == (1, 2)
        for bad in ([], [0, 0]):
            with pytest.raises(InvalidBackendRequest):
                backend.read_articulation_joint_state(bad, ARTICULATION_NAME)
    finally:
        backend.close()


def test_joint_state_owner_kind_is_explicit(backend: FakeSceneBackend) -> None:
    """Articulation and prop joint reads never fall back to the other owner."""
    with pytest.raises(UnknownEntityError) as articulation:
        backend.read_articulation_joint_state(None, PROP_NAME)
    assert "articulation" in str(articulation.value)
    with pytest.raises(UnknownEntityError) as prop:
        backend.read_prop_joint_state(None, ARTICULATION_NAME)
    assert "prop" in str(prop.value)


def test_jointed_prop_joint_state_round_trips(backend: FakeSceneBackend) -> None:
    """A jointed prop's scalar joint state writes and reads through the prop owner."""
    count = backend.settings.num_envs
    ids = np.arange(count, dtype=np.int64)
    position = np.linspace(0.1, 0.9, count).reshape(count, 1)
    velocity = position * 0.5
    backend.write_prop_joint_state(
        ids,
        JOINTED_PROP_NAME,
        JOINTED_PROP_JOINTS,
        position,
        velocity,
    )
    read_position, read_velocity = backend.read_prop_joint_state(ids, JOINTED_PROP_NAME)
    np.testing.assert_array_equal(read_position, position)
    np.testing.assert_array_equal(read_velocity, velocity)
    assert backend.has_stale_state(ids) is True


def test_rigid_prop_has_empty_joint_state(backend: FakeSceneBackend) -> None:
    """A rigid prop reads empty joints and rejects an explicit joint name or write."""
    count = backend.settings.num_envs
    position, velocity = backend.read_prop_joint_state(None, PROP_NAME)
    assert position.shape == (count, 0)
    assert velocity.shape == (count, 0)
    with pytest.raises(UnknownEntityError):
        backend.read_prop_joint_state(None, PROP_NAME, ("drawer_slide",))
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(
            None,
            PROP_NAME,
            (),
            np.zeros((count, 0), dtype=np.float64),
        )


def test_write_articulation_joint_state_round_trips_through_read(backend: FakeSceneBackend) -> None:
    """A joint state write reads back for the exact requested ids."""
    count = backend.settings.num_envs
    ids = np.arange(count - 1, -1, -1, dtype=np.int64)
    position = np.linspace(0.1, 1.0, count * 2).reshape(count, 2)
    velocity = position * 0.5
    _write_joint(backend, ids, position, velocity)
    read_position, read_velocity = backend.read_articulation_joint_state(ids, ARTICULATION_NAME)
    np.testing.assert_array_equal(read_position, position)
    np.testing.assert_array_equal(read_velocity, velocity)
    assert backend.has_stale_state(ids) is True


def test_write_root_state_normalizes_quaternion(backend: FakeSceneBackend) -> None:
    """A root write normalizes the quaternion and keeps the position."""
    count = backend.settings.num_envs
    quaternion = np.tile(np.array([[0.0, 3.0, 0.0, 0.0]]), (count, 1))
    position = np.tile(np.array([[1.0, 2.0, 3.0]]), (count, 1))
    backend.write_root_state(
        None,
        ARTICULATION_NAME,
        position,
        quaternion,
        np.zeros((count, 3), dtype=np.float64),
        np.zeros((count, 3), dtype=np.float64),
    )
    read_position, read_quaternion, _, _ = backend.read_root_state(None, ARTICULATION_NAME)
    np.testing.assert_array_equal(
        read_quaternion,
        np.tile(np.array([[0.0, 1.0, 0.0, 0.0]]), (count, 1)),
    )
    np.testing.assert_array_equal(read_position, position)


def test_native_torque_target_step_advances_joints(backend: FakeSceneBackend) -> None:
    """A held native torque target advances joints by torque * physics_dt."""
    count = backend.settings.num_envs
    dt = backend.settings.physics_dt
    _write_native_torque(backend, np.full((count, 2), 0.5))
    before = backend.step_count
    backend.step(0)
    assert backend.step_count == before
    backend.step(1)
    assert backend.step_count == before + 1
    position, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(
        position,
        np.full((count, 2), 0.5 * dt),
        rtol=0.0,
        atol=1e-12,
    )


def test_native_velocity_target_step_advances_joints(backend: FakeSceneBackend) -> None:
    """A held native velocity target advances joints by target * physics_dt."""
    count = backend.settings.num_envs
    dt = backend.settings.physics_dt
    backend.write_native_joint_velocity_target(
        None, ARTICULATION_NAME, ("shoulder", "elbow"), np.full((count, 2), 0.25)
    )
    backend.step(2)
    position, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(position, np.full((count, 2), 0.25 * dt * 2), atol=1e-12)


def test_soft_torque_step_advances_joints(backend: FakeSceneBackend) -> None:
    """A held soft torque advances joints by torque * physics_dt."""
    count = backend.settings.num_envs
    dt = backend.settings.physics_dt
    _write_soft_torque(backend, np.full((count, 2), 0.75))
    backend.step(1)
    position, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(position, np.full((count, 2), 0.75 * dt), atol=1e-12)


def test_step_rejects_negative_and_bool_counts(backend: FakeSceneBackend) -> None:
    """step rejects negative and bool counts."""
    for bad in (-1, True, False):
        with pytest.raises(InvalidBackendRequest):
            backend.step(bad)


def test_multi_env_write_is_isolated_and_step_advances_both(
    backend_n2: Backend,
) -> None:
    """Writing one env leaves the other untouched; step advances both rows."""
    backend = backend_n2
    dt = backend.settings.physics_dt
    _write_joint(backend, np.array([0], dtype=np.int64), np.array([[1.0, 2.0]]))
    position, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_array_equal(position[0], [1.0, 2.0])
    np.testing.assert_array_equal(position[1], [0.0, 0.0])
    _write_native_torque(backend, np.array([[0.5, 0.5], [1.0, 1.0]]))
    backend.step(1)
    after, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(after[0], np.array([1.0, 2.0]) + 0.5 * dt)
    np.testing.assert_allclose(after[1], np.array([0.0, 0.0]) + 1.0 * dt)


def test_stale_state_after_write_until_on_reset(backend: FakeSceneBackend) -> None:
    """Raw reads are immediate; derived state is fresh only after on_reset."""
    count = backend.settings.num_envs
    _write_joint(backend, None, np.ones((count, 2)))
    raw, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_array_equal(raw, np.ones((count, 2)))
    assert backend.has_stale_state() is True
    backend.on_reset(np.arange(count, dtype=np.int64))
    assert backend.has_stale_state() is False


def test_on_reset_clears_transients_without_moving_state(backend: FakeSceneBackend) -> None:
    """on_reset clears transients but leaves q/root state and step time intact."""
    count = backend.settings.num_envs
    _write_joint(backend, None, np.ones((count, 2)))
    _write_native_torque(backend, np.ones((count, 2)))
    backend.step(2)
    assert backend.step_count == 2
    assert backend.contact_cache_epoch == 2
    q_before, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    root_before, _, _, _ = backend.read_root_state(None, ARTICULATION_NAME)
    backend.on_reset(np.arange(count, dtype=np.int64))
    assert backend.step_count == 2
    assert backend.contact_cache_epoch == 0
    np.testing.assert_array_equal(
        backend.read_articulation_joint_state(None, ARTICULATION_NAME)[0], q_before
    )
    np.testing.assert_array_equal(backend.read_root_state(None, ARTICULATION_NAME)[0], root_before)


def test_on_reset_clears_only_the_selected_env(backend_n2: FakeSceneBackend) -> None:
    """on_reset clears transients for the selected rows and leaves the rest."""
    backend = backend_n2
    dt = backend.settings.physics_dt
    _write_native_torque(backend, np.array([[1.0, 1.0], [2.0, 2.0]]))
    backend.step(1)
    before, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    backend.on_reset(np.array([0], dtype=np.int64))
    unchanged, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_array_equal(unchanged, before)
    backend.step(1)
    after, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(after[0], before[0], atol=1e-12)
    np.testing.assert_allclose(after[1], before[1] + 2.0 * dt, atol=1e-12)


def test_on_reset_empty_selection_is_a_noop(backend_n2: FakeSceneBackend) -> None:
    """An empty on_reset selection does not touch transients or the epoch."""
    backend = backend_n2
    backend.step(2)
    assert backend.contact_cache_epoch == 2
    backend.on_reset(np.empty(0, dtype=np.int64))
    assert backend.contact_cache_epoch == 2


def test_capability_gating_rejects_camera_read(backend: FakeSceneBackend) -> None:
    """A disabled camera capability raises CapabilityNotSupported."""
    with pytest.raises(CapabilityNotSupported) as excinfo:
        backend.read_camera_frame(None, "cam")
    assert isinstance(excinfo.value, NotImplementedError)
    message = str(excinfo.value)
    assert "camera_read" in message
    assert "camera_frame" in message


def test_geometry_split_methods_are_gated(backend: FakeSceneBackend) -> None:
    """Both geometry reads stay behind ``geometry_read`` with distinct kinds."""
    assert not hasattr(backend, "read_geometry")
    with pytest.raises(CapabilityNotSupported) as aabb:
        backend.read_geometry_aabb(None, "ball")
    assert "geometry_read" in str(aabb.value)
    assert "geometry_aabb" in str(aabb.value)
    with pytest.raises(CapabilityNotSupported) as distance:
        backend.read_geometry_distance(None, "ball", "arm")
    assert "geometry_read" in str(distance.value)
    assert "geometry_distance" in str(distance.value)


def test_contact_manifold_read_stays_gated(backend: FakeSceneBackend) -> None:
    """The fake never claims contacts; the read is behind ``contact_read``."""
    with pytest.raises(CapabilityNotSupported) as excinfo:
        backend.read_contact_manifold(None, "group")
    assert "contact_read" in str(excinfo.value)
    assert "contact_manifold" in str(excinfo.value)


def test_unknown_entities_raise_with_available_names(backend: FakeSceneBackend) -> None:
    """Unknown articulation/body/root/joint targets list available names."""
    with pytest.raises(UnknownEntityError) as excinfo:
        backend.read_articulation_joint_state(None, "nope")
    assert "nope" in str(excinfo.value)
    assert ARTICULATION_NAME in str(excinfo.value)
    with pytest.raises(UnknownEntityError) as excinfo:
        backend.read_body_pose(None, ARTICULATION_NAME, "nope")
    assert "nope" in str(excinfo.value)
    assert "base" in str(excinfo.value)
    with pytest.raises(UnknownEntityError):
        backend.read_root_state(None, "nope")
    with pytest.raises(UnknownEntityError):
        backend.write_soft_joint_torque(
            None,
            ARTICULATION_NAME,
            ("nope",),
            np.zeros((backend.settings.num_envs, 1), dtype=np.float64),
        )


@pytest.mark.parametrize(
    "bad_ids",
    [
        np.array([0.0]),
        np.array([[0]]),
        np.array([True]),
        np.array([999]),
    ],
)
def test_bad_env_ids_raise_invalid_request(backend: FakeSceneBackend, bad_ids: np.ndarray) -> None:
    """Bad env ids raise InvalidBackendRequest."""
    with pytest.raises(InvalidBackendRequest):
        backend.read_articulation_joint_state(bad_ids, ARTICULATION_NAME)


def test_bad_write_values_raise_invalid_request(backend: FakeSceneBackend) -> None:
    """Wrong shapes, duplicate names, non-finite values and zero quaternions fail."""
    count = backend.settings.num_envs
    with pytest.raises(InvalidBackendRequest):
        _write_joint(backend, None, np.zeros((count, 1)))
    with pytest.raises(InvalidBackendRequest):
        _write_joint(
            backend,
            None,
            np.zeros((count, 2)),
            joint_names=("shoulder", "shoulder"),
        )
    position = np.ones((count, 2), dtype=np.float64)
    position[0, 0] = np.nan
    with pytest.raises(InvalidBackendRequest):
        _write_joint(backend, None, position)
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            None,
            ARTICULATION_NAME,
            np.zeros((count, 3), dtype=np.float64),
            np.zeros((count, 4), dtype=np.float64),
            np.zeros((count, 3), dtype=np.float64),
            np.zeros((count, 3), dtype=np.float64),
        )


def test_bad_model_fields_raise_invalid_request(backend: FakeSceneBackend) -> None:
    """Model parameter fields validate before the model-edit gate."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_model_parameter("arm", {"damping": True})
    with pytest.raises(CapabilityNotSupported):
        backend.write_model_parameter("arm", {"damping": 0.5})


def test_close_is_idempotent_and_verbs_raise_after_close(num_envs: int) -> None:
    """close is idempotent; reads, writes, step and on_reset raise after close."""
    backend = make_backend(num_envs)
    backend.close()
    backend.close()
    with pytest.raises(BackendClosedError):
        backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    with pytest.raises(BackendClosedError):
        _write_joint(backend, None, np.zeros((num_envs, 2)))
    with pytest.raises(BackendClosedError):
        backend.step(1)
    with pytest.raises(BackendClosedError):
        backend.on_reset(np.array([0], dtype=np.int64))
    assert backend.settings.name == "fake"


def test_reentrant_step_raises_invariant_error(num_envs: int) -> None:
    """A step called from inside another step raises BackendInvariantError."""
    holder: list[FakeSceneBackend] = []

    def hook() -> None:
        holder[0].step(1)

    backend = make_backend(num_envs, step_hook=hook)
    holder.append(backend)
    try:
        with pytest.raises(BackendInvariantError):
            backend.step(1)
        assert backend.step_count == 0
        backend.step(0)
    finally:
        backend.close()


def test_context_manager_closes_on_exit(num_envs: int) -> None:
    """Leaving a with block closes the backend."""
    with make_backend(num_envs) as backend:
        assert backend.settings.name == "fake"
    with pytest.raises(BackendClosedError):
        backend.read_articulation_joint_state(None, ARTICULATION_NAME)
