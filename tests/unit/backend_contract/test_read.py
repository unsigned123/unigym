"""Read selectors, frozen results and the pure result validator."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from unigym.backend_contract import (
    READ_REQUIRED_KEYS,
    BackendInvariantError,
    ReadKind,
    ReadRequest,
    ReadResult,
    validate_read_result,
)


def _ids(count: int) -> np.ndarray:
    return np.arange(count, dtype=np.int64)


def _zeros(count: int, *shape: int) -> np.ndarray:
    return np.zeros((count, *shape), dtype=np.float64)


def _result(kind: ReadKind, values: dict[str, np.ndarray], count: int = 2) -> ReadResult:
    return ReadResult(
        kind=kind,
        env_ids=_ids(count),
        values=values,
        meta={"stale": False},
    )


def _joint(count: int = 2) -> ReadResult:
    return _result(
        ReadKind.JOINT_STATE,
        {"position": _zeros(count, 2), "velocity": _zeros(count, 2)},
        count,
    )


def test_read_required_keys_cover_every_kind():
    """Every ReadKind has a declared required-key tuple."""
    assert set(READ_REQUIRED_KEYS) == set(ReadKind)


def test_read_required_keys_match_the_frozen_baseline():
    """The baseline kinds require the frozen key names."""
    assert READ_REQUIRED_KEYS[ReadKind.JOINT_STATE] == ("position", "velocity")
    assert READ_REQUIRED_KEYS[ReadKind.ROOT_STATE] == (
        "position",
        "quaternion_wxyz",
        "linear_velocity",
        "angular_velocity",
    )
    assert READ_REQUIRED_KEYS[ReadKind.COM_STATE] == (
        "position",
        "linear_velocity",
    )


def test_read_request_is_frozen_and_keeps_fields_and_ids():
    """A read request is immutable and stores its selector verbatim."""
    ids = _ids(2)
    request = ReadRequest(
        kind=ReadKind.JOINT_STATE,
        env_ids=ids,
        target="arm",
        fields=("elbow", "shoulder"),
    )
    assert request.kind is ReadKind.JOINT_STATE
    assert request.target == "arm"
    assert request.fields == ("elbow", "shoulder")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.target = "other"


def test_read_result_freezes_its_mappings():
    """A read result copies and freezes its value/meta mappings."""
    values = {"position": _zeros(2, 2), "velocity": _zeros(2, 2)}
    meta = {"stale": False}
    result = ReadResult(
        kind=ReadKind.JOINT_STATE,
        env_ids=_ids(2),
        values=values,
        meta=meta,
    )
    values["extra"] = _zeros(2, 1)
    meta["extra"] = True
    assert "extra" not in result.values
    assert "extra" not in result.meta
    with pytest.raises(TypeError):
        result.values["x"] = _zeros(2, 1)
    with pytest.raises(TypeError):
        result.meta["x"] = 1


def test_validate_read_result_accepts_the_baseline_kinds():
    """The validator accepts valid joint/root/body/site/COM results."""
    root = _result(
        ReadKind.ROOT_STATE,
        {
            "position": _zeros(2, 3),
            "quaternion_wxyz": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (2, 1)),
            "linear_velocity": _zeros(2, 3),
            "angular_velocity": _zeros(2, 3),
        },
    )
    body = _result(
        ReadKind.BODY_POSE,
        {
            "position": _zeros(2, 3),
            "quaternion_wxyz": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (2, 1)),
        },
    )
    site = _result(
        ReadKind.SITE_POSE,
        {
            "position": _zeros(2, 3),
            "quaternion_wxyz": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (2, 1)),
        },
    )
    com = _result(
        ReadKind.COM_STATE,
        {"position": _zeros(2, 3), "linear_velocity": _zeros(2, 3)},
    )
    for result in (_joint(), root, body, site, com):
        validate_read_result(result)


def test_validate_read_result_rejects_missing_required_key():
    """A missing required key fails fast naming kind and key."""
    result = _result(ReadKind.JOINT_STATE, {"position": _zeros(2, 2)})
    with pytest.raises(BackendInvariantError) as excinfo:
        validate_read_result(result)
    message = str(excinfo.value)
    assert "velocity" in message
    assert "joint_state" in message


def test_validate_read_result_rejects_wrong_shape():
    """A wrong leading dimension fails fast."""
    result = _joint()
    broken = ReadResult(
        kind=result.kind,
        env_ids=result.env_ids,
        values={"position": _zeros(3, 2), "velocity": _zeros(2, 2)},
        meta={},
    )
    with pytest.raises(BackendInvariantError) as excinfo:
        validate_read_result(broken)
    assert "position" in str(excinfo.value)


def test_validate_read_result_rejects_wrong_dtype():
    """A non-float64 array fails fast naming kind and key."""
    result = _result(
        ReadKind.JOINT_STATE,
        {
            "position": np.zeros((2, 2), dtype=np.float32),
            "velocity": _zeros(2, 2),
        },
    )
    with pytest.raises(BackendInvariantError) as excinfo:
        validate_read_result(result)
    assert "position" in str(excinfo.value)


def test_validate_read_result_rejects_non_finite_values():
    """A NaN or Inf array fails fast."""
    position = _zeros(2, 2)
    position[0, 0] = np.nan
    result = _result(
        ReadKind.JOINT_STATE,
        {"position": position, "velocity": _zeros(2, 2)},
    )
    with pytest.raises(BackendInvariantError) as excinfo:
        validate_read_result(result)
    assert "position" in str(excinfo.value)


def test_validate_read_result_rejects_non_contiguous_arrays():
    """A non-C-contiguous array fails fast."""
    position = np.zeros((2, 4), dtype=np.float64)[:, ::2]
    result = _result(
        ReadKind.JOINT_STATE,
        {"position": position, "velocity": _zeros(2, 2)},
    )
    with pytest.raises(BackendInvariantError) as excinfo:
        validate_read_result(result)
    assert "position" in str(excinfo.value)


def test_validate_read_result_rejects_env_row_mismatch():
    """Result ids must match the requested ids exactly and in order."""
    result = _joint()
    with pytest.raises(BackendInvariantError) as excinfo:
        validate_read_result(result, expected_env_ids=np.array([1, 0], dtype=np.int64))
    assert "env_ids" in str(excinfo.value)
