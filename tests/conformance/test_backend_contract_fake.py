"""Conformance of the neutral backend contract against the fake backend.

Runs the same contract cases at ``num_envs == 1`` and ``num_envs == 2`` without
any real simulator, tensor or GPU.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from tests._support.fakes.backend_contract import (
    ARTICULATION_NAME,
    PROP_NAME,
    FakeSceneBackend,
    make_backend,
)
from unigym.backend_contract import (
    ActuatorTargetWrite,
    Backend,
    BackendClosedError,
    BackendInvariantError,
    CapabilityNotSupported,
    InvalidBackendRequest,
    JointStateWrite,
    ReadKind,
    ReadRequest,
    ReadResult,
    RootStateWrite,
    UnknownEntityError,
    WriteKind,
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


def _read(
    backend: Backend,
    kind: ReadKind,
    *,
    env_ids: np.ndarray | None = None,
    target: str | None = ARTICULATION_NAME,
    fields: tuple[str, ...] = (),
) -> ReadResult:
    return backend.read(ReadRequest(kind=kind, env_ids=env_ids, target=target, fields=fields))


def _joint_write(
    env_ids: np.ndarray | None,
    position: np.ndarray,
    velocity: np.ndarray | None = None,
) -> JointStateWrite:
    return JointStateWrite(
        env_ids=env_ids,
        articulation=ARTICULATION_NAME,
        joint_names=("shoulder", "elbow"),
        position=np.asarray(position, dtype=np.float64),
        velocity=None if velocity is None else np.asarray(velocity, dtype=np.float64),
    )


def _actuator_write(target: np.ndarray, env_ids: np.ndarray | None = None):
    return ActuatorTargetWrite(
        env_ids=env_ids,
        articulation=ARTICULATION_NAME,
        actuator_names=("motor",),
        target=np.asarray(target, dtype=np.float64),
    )


def test_capabilities_settings_and_props_are_stable(backend: FakeSceneBackend) -> None:
    """Capabilities, settings and prop descriptors are stable and immutable."""
    caps = backend.capabilities
    assert caps.multi_env is True
    assert caps.state_write is True
    assert caps.props is True
    assert caps.camera_read is False
    assert caps.contact_read is False
    assert backend.settings.name == "fake"
    assert backend.settings.num_envs == int(backend.settings.env_ids.shape[0])
    assert set(backend.props) == {PROP_NAME}
    assert backend.scene.describes().name == "fake"


def test_read_shapes_dtype_and_row_order(backend: FakeSceneBackend) -> None:
    """Baseline reads return float64 C-contiguous arrays in env order."""
    count = backend.settings.num_envs
    expected_ids = np.arange(count, dtype=np.int64)
    joint = backend.read(ReadRequest(kind=ReadKind.JOINT_STATE, target=ARTICULATION_NAME))
    assert joint.env_ids.tolist() == expected_ids.tolist()
    for key in ("position", "velocity"):
        array = joint.values[key]
        assert array.shape == (count, 2)
        assert array.dtype == np.dtype(np.float64)
        assert array.flags["C_CONTIGUOUS"]
    root = _read(backend, ReadKind.ROOT_STATE)
    assert root.values["position"].shape == (count, 3)
    assert root.values["quaternion_wxyz"].shape == (count, 4)
    body = _read(backend, ReadKind.BODY_POSE, fields=("tip",))
    assert body.values["position"].shape == (count, 3)
    site = _read(backend, ReadKind.SITE_POSE, fields=("ee",))
    assert site.values["position"].shape == (count, 3)
    com = _read(backend, ReadKind.COM_STATE)
    assert com.values["position"].shape == (count, 3)


def test_read_explicit_ids_preserve_order_and_duplicates(backend: FakeSceneBackend) -> None:
    """Explicit ids keep order; duplicate ids duplicate rows."""
    count = backend.settings.num_envs
    rows = np.arange(1, count + 1, dtype=np.float64).reshape(count, 1)
    position = rows * np.ones((1, 2), dtype=np.float64)
    backend.write(_joint_write(None, position))
    ids = np.array([count - 1, 0, count - 1], dtype=np.int64)
    result = _read(backend, ReadKind.JOINT_STATE, env_ids=ids)
    assert result.env_ids.tolist() == ids.tolist()
    np.testing.assert_array_equal(result.values["position"], position[ids])


def test_write_joint_state_round_trips_through_read(backend: FakeSceneBackend) -> None:
    """A joint state write reads back for the exact requested ids."""
    count = backend.settings.num_envs
    ids = np.arange(count - 1, -1, -1, dtype=np.int64)
    position = np.linspace(0.1, 1.0, count * 2).reshape(count, 2)
    velocity = position * 0.5
    receipt = backend.write(_joint_write(ids, position, velocity))
    assert receipt.kind is WriteKind.JOINT_STATE
    assert receipt.requires_on_reset is True
    assert receipt.env_ids.tolist() == ids.tolist()
    result = _read(backend, ReadKind.JOINT_STATE, env_ids=ids)
    np.testing.assert_array_equal(result.values["position"], position)
    np.testing.assert_array_equal(result.values["velocity"], velocity)


def test_write_root_state_normalizes_quaternion(backend: FakeSceneBackend) -> None:
    """A root write normalizes the quaternion and keeps the position."""
    count = backend.settings.num_envs
    quaternion = np.tile(np.array([[0.0, 3.0, 0.0, 0.0]]), (count, 1))
    position = np.tile(np.array([[1.0, 2.0, 3.0]]), (count, 1))
    receipt = backend.write(
        RootStateWrite(
            env_ids=None,
            name=ARTICULATION_NAME,
            position=position,
            quaternion_wxyz=quaternion,
            linear_velocity=np.zeros((count, 3), dtype=np.float64),
            angular_velocity=np.zeros((count, 3), dtype=np.float64),
        )
    )
    assert receipt.kind is WriteKind.ROOT_STATE
    result = _read(backend, ReadKind.ROOT_STATE)
    np.testing.assert_array_equal(
        result.values["quaternion_wxyz"],
        np.tile(np.array([[0.0, 1.0, 0.0, 0.0]]), (count, 1)),
    )
    np.testing.assert_array_equal(result.values["position"], position)


def test_actuator_target_step_advances_joints(backend: FakeSceneBackend) -> None:
    """A held actuator target advances joints by target * physics_dt."""
    count = backend.settings.num_envs
    dt = backend.settings.physics_dt
    receipt = backend.write(_actuator_write(np.full((count, 1), 0.5)))
    assert receipt.requires_on_reset is False
    before = backend.step_count
    backend.step(0)
    assert backend.step_count == before
    backend.step(1)
    assert backend.step_count == before + 1
    result = _read(backend, ReadKind.JOINT_STATE)
    np.testing.assert_allclose(
        result.values["position"],
        np.full((count, 2), 0.5 * dt),
        rtol=0.0,
        atol=1e-12,
    )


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
    backend.write(_joint_write(np.array([0], dtype=np.int64), np.array([[1.0, 2.0]])))
    result = _read(backend, ReadKind.JOINT_STATE)
    np.testing.assert_array_equal(result.values["position"][0], [1.0, 2.0])
    np.testing.assert_array_equal(result.values["position"][1], [0.0, 0.0])
    backend.write(_actuator_write(np.array([[0.5], [1.0]])))
    backend.step(1)
    after = _read(backend, ReadKind.JOINT_STATE).values["position"]
    np.testing.assert_allclose(after[0], np.array([1.0, 2.0]) + 0.5 * dt)
    np.testing.assert_allclose(after[1], np.array([0.0, 0.0]) + 1.0 * dt)


def test_stale_flag_after_write_until_on_reset(backend: FakeSceneBackend) -> None:
    """Raw reads are immediate; derived reads go fresh only after on_reset."""
    count = backend.settings.num_envs
    backend.write(_joint_write(None, np.ones((count, 2))))
    raw = _read(backend, ReadKind.JOINT_STATE)
    np.testing.assert_array_equal(raw.values["position"], np.ones((count, 2)))
    assert raw.meta["stale"] is False
    assert _read(backend, ReadKind.BODY_POSE, fields=("tip",)).meta["stale"] is True
    assert _read(backend, ReadKind.COM_STATE).meta["stale"] is True
    backend.on_reset(np.arange(count, dtype=np.int64))
    assert _read(backend, ReadKind.BODY_POSE, fields=("tip",)).meta["stale"] is False


def test_on_reset_clears_transients_without_moving_state(backend: FakeSceneBackend) -> None:
    """on_reset clears transients but leaves q/root state and step time intact."""
    count = backend.settings.num_envs
    backend.write(_joint_write(None, np.ones((count, 2))))
    backend.write(_actuator_write(np.ones((count, 1))))
    backend.step(2)
    assert backend.step_count == 2
    assert backend.contact_cache_epoch == 2
    q_before = _read(backend, ReadKind.JOINT_STATE).values["position"].copy()
    root_before = _read(backend, ReadKind.ROOT_STATE).values["position"].copy()
    backend.on_reset(np.arange(count, dtype=np.int64))
    assert backend.step_count == 2
    assert backend.contact_cache_epoch == 0
    np.testing.assert_array_equal(_read(backend, ReadKind.JOINT_STATE).values["position"], q_before)
    np.testing.assert_array_equal(
        _read(backend, ReadKind.ROOT_STATE).values["position"], root_before
    )


def test_capability_gating_rejects_camera_read(backend: FakeSceneBackend) -> None:
    """A disabled camera capability raises CapabilityNotSupported."""
    with pytest.raises(CapabilityNotSupported) as excinfo:
        _read(backend, ReadKind.CAMERA_FRAME, target="cam")
    assert isinstance(excinfo.value, NotImplementedError)
    message = str(excinfo.value)
    assert "camera_read" in message
    assert "camera_frame" in message


def test_unknown_entities_raise_with_available_names(backend: FakeSceneBackend) -> None:
    """Unknown articulation/body/root targets list the available names."""
    with pytest.raises(UnknownEntityError) as excinfo:
        _read(backend, ReadKind.JOINT_STATE, target="nope")
    assert "nope" in str(excinfo.value)
    assert ARTICULATION_NAME in str(excinfo.value)
    with pytest.raises(UnknownEntityError) as excinfo:
        _read(backend, ReadKind.BODY_POSE, target=ARTICULATION_NAME, fields=("nope",))
    assert "nope" in str(excinfo.value)
    assert "base" in str(excinfo.value)
    with pytest.raises(UnknownEntityError):
        _read(backend, ReadKind.ROOT_STATE, target="nope")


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
        _read(backend, ReadKind.JOINT_STATE, env_ids=bad_ids)


def test_bad_write_shape_and_non_finite_raise_invalid_request(backend: FakeSceneBackend) -> None:
    """A wrong write shape or a non-finite value raises InvalidBackendRequest."""
    count = backend.settings.num_envs
    with pytest.raises(InvalidBackendRequest):
        backend.write(_joint_write(None, np.zeros((count, 1))))
    position = np.ones((count, 2), dtype=np.float64)
    position[0, 0] = np.nan
    with pytest.raises(InvalidBackendRequest):
        backend.write(_joint_write(None, position))


def test_close_is_idempotent_and_verbs_raise_after_close(num_envs: int) -> None:
    """close is idempotent; read/write/step/on_reset raise after close."""
    backend = make_backend(num_envs)
    backend.close()
    backend.close()
    with pytest.raises(BackendClosedError):
        _read(backend, ReadKind.JOINT_STATE)
    with pytest.raises(BackendClosedError):
        backend.write(_joint_write(None, np.zeros((num_envs, 2))))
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
        _read(backend, ReadKind.JOINT_STATE)
