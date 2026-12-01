"""Validation helpers and typed write failure modes for the backend contract.

These lowest-layer tests exercise the production helpers in
``unigym.backend_contract._validation`` and the fake backend's typed write
methods.  They use numpy and the contract fake only; no simulator, tensor or
engine is involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests._support.fakes.backend_contract import (
    ARTICULATION_NAME,
    JOINTED_PROP_JOINTS,
    JOINTED_PROP_NAME,
    PROP_NAME,
    make_backend,
)
from unigym.backend_contract import (
    BackendCapabilities,
    CapabilityNotSupported,
    InvalidBackendRequest,
    UnknownEntityError,
)
from unigym.backend_contract._validation import (
    require_matrix,
    require_model_fields,
    require_name,
    require_names,
    require_optional_names,
    require_quaternion_rows,
)


@pytest.fixture
def backend():
    """A two-env fake backend with the default capabilities."""
    instance = make_backend(2)
    try:
        yield instance
    finally:
        instance.close()


def _zeros(rows: int, columns: int) -> np.ndarray:
    """Return a finite, C-contiguous float64 zero matrix."""
    return np.zeros((rows, columns), dtype=np.float64)


def _unit_quaternions(rows: int) -> np.ndarray:
    """Return ``rows`` identity ``wxyz`` quaternions as a contiguous matrix."""
    return np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (rows, 1))


def test_require_name_accepts_non_empty_str():
    """A non-empty name is returned unchanged."""
    assert require_name("arm", field="articulation") == "arm"


@pytest.mark.parametrize("bad", ["", 1, None, b"arm"])
def test_require_name_rejects_empty_or_non_str(bad):
    """An empty or non-str name raises naming the field."""
    with pytest.raises(InvalidBackendRequest) as excinfo:
        require_name(bad, field="articulation")
    message = str(excinfo.value)
    assert "articulation" in message
    assert "expected" in message


def test_require_names_returns_tuple_in_request_order():
    """Names are returned as a tuple preserving the requested order."""
    assert require_names(["elbow", "shoulder"], field="joint_names") == (
        "elbow",
        "shoulder",
    )


@pytest.mark.parametrize("bad", [(), [], "shoulder", b"shoulder"])
def test_require_names_rejects_empty_or_non_sequence(bad):
    """An empty selection or a bare str/bytes raises."""
    with pytest.raises(InvalidBackendRequest):
        require_names(bad, field="joint_names")


@pytest.mark.parametrize("bad", [("shoulder", "shoulder"), ("shoulder", ""), ("shoulder", 1)])
def test_require_names_rejects_duplicate_or_bad_members(bad):
    """Duplicate, empty or non-str members raise."""
    with pytest.raises(InvalidBackendRequest):
        require_names(bad, field="actuator_names")


def test_require_optional_names_none_means_declared_order():
    """``None`` means the declared full order and passes through."""
    assert require_optional_names(None, field="joint_names") is None


def test_require_optional_names_validates_when_given():
    """Explicit optional names are validated like required names."""
    assert require_optional_names(("elbow",), field="joint_names") == ("elbow",)
    with pytest.raises(InvalidBackendRequest):
        require_optional_names((), field="joint_names")


def test_require_matrix_accepts_finite_c_contiguous_float64():
    """A finite, C-contiguous float64 matrix of the requested shape passes."""
    require_matrix(_zeros(2, 3), field="position", rows=2, columns=3)


def test_require_matrix_rejects_float32():
    """A float32 matrix is rejected naming the dtype."""
    with pytest.raises(InvalidBackendRequest) as excinfo:
        require_matrix(_zeros(2, 3).astype(np.float32), field="position", rows=2, columns=3)
    assert "float64" in str(excinfo.value)


def test_require_matrix_rejects_non_c_contiguous():
    """A float64 view that is not C-contiguous is rejected."""
    view = _zeros(2, 4)[:, ::2]
    assert view.shape == (2, 2)
    assert not view.flags["C_CONTIGUOUS"]
    with pytest.raises(InvalidBackendRequest) as excinfo:
        require_matrix(view, field="position", rows=2, columns=2)
    assert "contiguous" in str(excinfo.value)


def test_require_matrix_rejects_wrong_shape():
    """A matrix whose shape is not ``(rows, columns)`` is rejected."""
    with pytest.raises(InvalidBackendRequest):
        require_matrix(_zeros(2, 2), field="position", rows=2, columns=3)


def test_require_matrix_rejects_non_ndarray():
    """A non-array value is rejected before dtype inspection."""
    with pytest.raises(InvalidBackendRequest):
        require_matrix([[0.0, 0.0]], field="position", rows=1, columns=2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_require_matrix_rejects_non_finite_values(bad):
    """Any NaN or Inf entry is rejected naming finiteness."""
    matrix = _zeros(1, 2)
    matrix[0, 0] = bad
    with pytest.raises(InvalidBackendRequest) as excinfo:
        require_matrix(matrix, field="position", rows=1, columns=2)
    assert "finite" in str(excinfo.value)


def test_require_quaternion_rows_accepts_non_zero_rows():
    """Quaternion rows with a non-zero norm pass."""
    quaternion = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], dtype=np.float64)
    require_quaternion_rows(quaternion, field="quaternion_wxyz")


def test_require_quaternion_rows_rejects_zero_norm_row():
    """A zero-norm quaternion row is rejected."""
    quaternion = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(InvalidBackendRequest) as excinfo:
        require_quaternion_rows(quaternion, field="quaternion_wxyz")
    assert "zero" in str(excinfo.value)


def test_require_model_fields_accepts_scalars_and_float64_arrays():
    """Finite float scalars and float64 arrays are accepted."""
    require_model_fields({"damping": 0.5, "gains": np.ones(3, dtype=np.float64)})


@pytest.mark.parametrize("bad", [{}, {"": 0.5}, {"damping": True}])
def test_require_model_fields_rejects_empty_or_bad_scalars(bad):
    """An empty mapping, blank key or bool value is rejected."""
    with pytest.raises(InvalidBackendRequest):
        require_model_fields(bad)


def test_require_model_fields_rejects_non_float64_array():
    """A non-float64 array field is rejected naming the dtype."""
    with pytest.raises(InvalidBackendRequest) as excinfo:
        require_model_fields({"gains": np.ones(3, dtype=np.float32)})
    assert "float64" in str(excinfo.value)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_require_model_fields_rejects_non_finite_scalar(bad):
    """A non-finite scalar field is rejected."""
    with pytest.raises(InvalidBackendRequest):
        require_model_fields({"damping": bad})


def test_require_model_fields_rejects_non_finite_array():
    """A non-finite array field is rejected."""
    values = np.ones(3, dtype=np.float64)
    values[1] = np.nan
    with pytest.raises(InvalidBackendRequest):
        require_model_fields({"gains": values})


def test_require_model_fields_rejects_non_mapping():
    """A non-mapping field container is rejected."""
    with pytest.raises(InvalidBackendRequest):
        require_model_fields([("damping", 0.5)])


def test_write_articulation_joint_state_rejects_float32(backend):
    """A float32 joint position never reaches the engine buffers."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION_NAME,
            ("shoulder", "elbow"),
            _zeros(2, 2).astype(np.float32),
        )


def test_write_articulation_joint_state_rejects_non_c_contiguous(backend):
    """A non-contiguous joint position is rejected."""
    position = _zeros(2, 4)[:, ::2]
    assert not position.flags["C_CONTIGUOUS"]
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION_NAME,
            ("shoulder", "elbow"),
            position,
        )


def test_write_articulation_joint_state_rejects_empty_joint_names(backend):
    """An empty joint-name selection is rejected."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(None, ARTICULATION_NAME, (), _zeros(2, 0))


def test_write_articulation_joint_state_rejects_duplicate_joint_names(backend):
    """Duplicate joint names are rejected."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION_NAME,
            ("shoulder", "shoulder"),
            _zeros(2, 2),
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_write_articulation_joint_state_rejects_non_finite(backend, bad):
    """A NaN or Inf joint position is rejected before the write."""
    position = _zeros(2, 2)
    position[0, 1] = bad
    with pytest.raises(InvalidBackendRequest):
        backend.write_articulation_joint_state(
            None,
            ARTICULATION_NAME,
            ("shoulder", "elbow"),
            position,
        )


def test_write_prop_joint_state_rejects_float32(backend):
    """A float32 prop joint position never reaches the engine buffers."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(
            None,
            JOINTED_PROP_NAME,
            JOINTED_PROP_JOINTS,
            _zeros(2, 1).astype(np.float32),
        )


def test_write_prop_joint_state_rejects_non_c_contiguous(backend):
    """A non-contiguous prop joint position is rejected."""
    position = _zeros(2, 2)[:, ::2]
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(
            None,
            JOINTED_PROP_NAME,
            JOINTED_PROP_JOINTS,
            position,
        )


def test_write_prop_joint_state_rejects_empty_joint_names(backend):
    """An empty prop joint-name selection is rejected."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(None, JOINTED_PROP_NAME, (), _zeros(2, 0))


def test_write_prop_joint_state_rejects_duplicate_joint_names(backend):
    """Duplicate prop joint names are rejected."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(
            None,
            JOINTED_PROP_NAME,
            ("drawer_slide", "drawer_slide"),
            _zeros(2, 2),
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_write_prop_joint_state_rejects_non_finite(backend, bad):
    """A NaN or Inf prop joint position is rejected before the write."""
    position = _zeros(2, 1)
    position[0, 0] = bad
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(
            None,
            JOINTED_PROP_NAME,
            JOINTED_PROP_JOINTS,
            position,
        )


def test_rigid_prop_write_rejects_joint_names(backend):
    """A rigid prop rejects an empty write and an explicit joint name."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_prop_joint_state(None, PROP_NAME, (), _zeros(2, 0))
    with pytest.raises(UnknownEntityError):
        backend.write_prop_joint_state(None, PROP_NAME, ("drawer_slide",), _zeros(2, 1))


def test_articulation_write_on_prop_name_raises_unknown_entity(backend):
    """The articulation write path never resolves a prop owner."""
    with pytest.raises(UnknownEntityError):
        backend.write_articulation_joint_state(
            None,
            JOINTED_PROP_NAME,
            JOINTED_PROP_JOINTS,
            _zeros(2, 1),
        )


def test_write_root_state_rejects_zero_quaternion(backend):
    """A zero-norm root quaternion is rejected."""
    with pytest.raises(InvalidBackendRequest) as excinfo:
        backend.write_root_state(
            None,
            ARTICULATION_NAME,
            _zeros(2, 3),
            _zeros(2, 4),
            _zeros(2, 3),
            _zeros(2, 3),
        )
    assert "quaternion_wxyz" in str(excinfo.value)


def test_write_root_state_rejects_float32_position(backend):
    """A float32 root position is rejected."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            None,
            ARTICULATION_NAME,
            _zeros(2, 3).astype(np.float32),
            _unit_quaternions(2),
            _zeros(2, 3),
            _zeros(2, 3),
        )


def test_write_root_state_rejects_non_c_contiguous_quaternion(backend):
    """A non-contiguous root quaternion is rejected."""
    quaternion = _unit_quaternions(2)[:, ::-1]
    assert not quaternion.flags["C_CONTIGUOUS"]
    with pytest.raises(InvalidBackendRequest):
        backend.write_root_state(
            None,
            ARTICULATION_NAME,
            _zeros(2, 3),
            quaternion,
            _zeros(2, 3),
            _zeros(2, 3),
        )


_CONTROL_WRITES = (
    "write_native_joint_position_target",
    "write_native_joint_velocity_target",
    "write_native_joint_torque_target",
    "write_soft_joint_torque",
)


@pytest.mark.parametrize("method", _CONTROL_WRITES)
def test_control_write_rejects_empty_names(backend, method):
    """An empty joint-name selection is rejected by every control write."""
    with pytest.raises(InvalidBackendRequest):
        getattr(backend, method)(None, ARTICULATION_NAME, (), _zeros(2, 0))


@pytest.mark.parametrize("method", _CONTROL_WRITES)
def test_control_write_rejects_duplicate_names(backend, method):
    """Duplicate joint names are rejected by every control write."""
    with pytest.raises(InvalidBackendRequest):
        getattr(backend, method)(
            None,
            ARTICULATION_NAME,
            ("shoulder", "shoulder"),
            _zeros(2, 2),
        )


@pytest.mark.parametrize("method", _CONTROL_WRITES)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_control_write_rejects_non_finite(backend, method, bad):
    """A NaN or Inf control target is rejected by every control write."""
    target = _zeros(2, 1)
    target[1, 0] = bad
    with pytest.raises(InvalidBackendRequest):
        getattr(backend, method)(
            None,
            ARTICULATION_NAME,
            ("shoulder",),
            target,
        )


@pytest.mark.parametrize("method", _CONTROL_WRITES)
def test_control_write_rejects_float32(backend, method):
    """A float32 control target is rejected by every control write."""
    with pytest.raises(InvalidBackendRequest):
        getattr(backend, method)(
            None,
            ARTICULATION_NAME,
            ("shoulder",),
            _zeros(2, 1).astype(np.float32),
        )


_CONTROL_CAPABILITIES = {
    "write_native_joint_position_target": "native_position_control",
    "write_native_joint_velocity_target": "native_velocity_control",
    "write_native_joint_torque_target": "native_torque_control",
    "write_soft_joint_torque": "soft_torque_control",
}


@pytest.mark.parametrize("method", _CONTROL_WRITES)
def test_control_write_requires_its_capability(method):
    """A control write whose capability is off raises CapabilityNotSupported."""
    instance = make_backend(2, BackendCapabilities(multi_env=True))
    try:
        with pytest.raises(CapabilityNotSupported) as excinfo:
            getattr(instance, method)(None, ARTICULATION_NAME, ("shoulder",), _zeros(2, 1))
    finally:
        instance.close()
    message = str(excinfo.value)
    assert _CONTROL_CAPABILITIES[method] in message
    assert isinstance(excinfo.value, NotImplementedError)


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"damping": np.nan},
        {"damping": np.inf},
        {"gains": np.ones(2, dtype=np.float32)},
        {"gains": np.array([1.0, np.inf], dtype=np.float64)},
    ],
)
def test_write_model_parameter_rejects_invalid_fields(backend, fields):
    """Empty, non-finite and non-float64 model fields are rejected."""
    with pytest.raises(InvalidBackendRequest):
        backend.write_model_parameter(ARTICULATION_NAME, fields)


def test_write_articulation_joint_state_requires_state_write_capability():
    """With ``state_write=False`` a valid joint write raises capability error."""
    instance = make_backend(2, BackendCapabilities(multi_env=True, state_write=False))
    try:
        with pytest.raises(CapabilityNotSupported) as excinfo:
            instance.write_articulation_joint_state(
                None,
                ARTICULATION_NAME,
                ("shoulder", "elbow"),
                _zeros(2, 2),
            )
    finally:
        instance.close()
    assert isinstance(excinfo.value, NotImplementedError)
    message = str(excinfo.value)
    assert "state_write" in message
    assert "joint_state" in message


def test_write_root_state_requires_state_write_capability():
    """With ``state_write=False`` a valid root write raises capability error."""
    instance = make_backend(2, BackendCapabilities(multi_env=True, state_write=False))
    try:
        with pytest.raises(CapabilityNotSupported) as excinfo:
            instance.write_root_state(
                None,
                ARTICULATION_NAME,
                _zeros(2, 3),
                _unit_quaternions(2),
                _zeros(2, 3),
                _zeros(2, 3),
            )
    finally:
        instance.close()
    assert isinstance(excinfo.value, NotImplementedError)
    message = str(excinfo.value)
    assert "state_write" in message
    assert "root_state" in message
