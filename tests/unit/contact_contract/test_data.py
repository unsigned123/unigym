"""Neutral contact records: shapes, ragged slicing, optional honesty and errors."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from unigym.contact_contract import (
    ContactBodyInfo,
    ContactContractError,
    ContactPointInfo,
)


def _ids(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def _rows(count: int, *, value: float = 0.0) -> np.ndarray:
    return np.full((count, 3), value, dtype=np.float64)


def _body_info(
    *,
    snapshot_id: int = 4,
    env_ids: np.ndarray | None = None,
    bodies: tuple[str, ...] = ("palm", "floor"),
    active: np.ndarray | None = None,
    force: np.ndarray | None = None,
    net_moment: np.ndarray | None = None,
) -> ContactBodyInfo:
    env_ids = _ids(0) if env_ids is None else env_ids
    rows = len(env_ids)
    columns = len(bodies)
    if active is None:
        active = np.ones((rows, columns), dtype=np.bool_)
    if force is None:
        force = np.zeros((rows, columns, 3), dtype=np.float64)
    return ContactBodyInfo(
        snapshot_id=snapshot_id,
        env_ids=env_ids,
        bodies=bodies,
        active=active,
        force=force,
        net_moment=net_moment,
    )


def _point_info(
    *,
    snapshot_id: int = 7,
    env_ids: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    point_id: np.ndarray | None = None,
    body_a: tuple[str, ...] | None = None,
    body_b: tuple[str, ...] | None = None,
    position: np.ndarray | None = None,
    normal_a_to_b: np.ndarray | None = None,
    force_on_b: np.ndarray | None = None,
    impulse_on_b: np.ndarray | None = None,
    physics_dt: float = 0.002,
    truncated: bool = False,
    separation: np.ndarray | None = None,
    friction: np.ndarray | None = None,
    collider_a: tuple[str | None, ...] | None = None,
    collider_b: tuple[str | None, ...] | None = None,
) -> ContactPointInfo:
    env_ids = _ids(0) if env_ids is None else env_ids
    counts = _ids(2) if counts is None else counts
    total = max(int(counts.sum()), 0)
    if point_id is None:
        point_id = np.arange(total, dtype=np.int64)
    if body_a is None:
        body_a = tuple(f"a{index}" for index in range(total))
    if body_b is None:
        body_b = tuple(f"b{index}" for index in range(total))
    if position is None:
        position = _rows(total)
    if normal_a_to_b is None:
        normal_a_to_b = _rows(total)
    if force_on_b is None:
        force_on_b = _rows(total)
    if impulse_on_b is None:
        valid_dt = (
            not isinstance(physics_dt, bool)
            and isinstance(physics_dt, (int, float))
            and np.isfinite(physics_dt)
            and physics_dt > 0
        )
        impulse_on_b = force_on_b * float(physics_dt) if valid_dt else np.zeros_like(force_on_b)
    return ContactPointInfo(
        snapshot_id=snapshot_id,
        env_ids=env_ids,
        counts=counts,
        point_id=point_id,
        body_a=body_a,
        body_b=body_b,
        position=position,
        normal_a_to_b=normal_a_to_b,
        force_on_b=force_on_b,
        impulse_on_b=impulse_on_b,
        physics_dt=physics_dt,
        truncated=truncated,
        separation=separation,
        friction=friction,
        collider_a=collider_a,
        collider_b=collider_b,
    )


def test_body_info_single_env_shapes() -> None:
    """One env and two bodies produce the declared row/column shapes."""
    info = _body_info()
    assert info.snapshot_id == 4
    assert info.env_ids.shape == (1,)
    assert info.bodies == ("palm", "floor")
    assert info.active.shape == (1, 2)
    assert info.force.shape == (1, 2, 3)
    assert info.net_moment is None
    np.testing.assert_array_equal(info.active[0], np.array([True, True]))


def test_body_info_two_envs_slice_by_env_and_body() -> None:
    """Rows follow ``env_ids`` and columns follow ``bodies`` without sorting."""
    force = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    info = _body_info(
        env_ids=_ids(3, 1),
        bodies=("floor", "palm"),
        force=force,
    )
    np.testing.assert_array_equal(info.force[0, 0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(info.force[1, 1], [9.0, 10.0, 11.0])
    assert info.env_ids.tolist() == [3, 1]
    assert info.bodies == ("floor", "palm")


def test_body_info_empty_selection_keeps_declared_bodies() -> None:
    """An empty selection has zero rows but may still declare reporting columns."""
    info = _body_info(
        env_ids=_ids(),
        active=np.empty((0, 2), dtype=np.bool_),
        force=np.empty((0, 2, 3), dtype=np.float64),
        net_moment=np.empty((0, 2, 3), dtype=np.float64),
    )
    assert info.env_ids.shape == (0,)
    assert info.bodies == ("palm", "floor")
    assert info.active.shape == (0, 2)
    assert info.force.shape == (0, 2, 3)
    assert info.net_moment is not None
    assert info.net_moment.shape == (0, 2, 3)


@pytest.mark.parametrize(
    "arguments",
    [
        {"snapshot_id": -1},
        {"snapshot_id": True},
        {"env_ids": _ids(0, 0), "bodies": ("palm",)},
        {"bodies": ("palm", "palm")},
        {"bodies": ("palm", "")},
        {"active": np.ones((1, 2), dtype=np.uint8)},
        {"force": np.zeros((1, 2, 2), dtype=np.float64)},
        {"net_moment": np.zeros((1, 2, 2), dtype=np.float64)},
        {"force": np.full((1, 2, 3), np.nan, dtype=np.float64)},
    ],
)
def test_body_info_rejects_bad_payload(arguments: dict[str, object]) -> None:
    """Duplicate ids/labels, wrong dtype/shape, and non-finite values fail."""
    with pytest.raises(ContactContractError):
        _body_info(**arguments)


def test_point_info_two_env_ragged_blocks() -> None:
    """``counts=[1, 2]`` slices concatenated rows in env order."""
    info = _point_info(
        env_ids=_ids(4, 2),
        counts=_ids(1, 2),
        point_id=_ids(0, 0, 1),
        body_a=("a", "b", "c"),
        body_b=("x", "y", "z"),
    )
    first = slice(0, int(info.counts[:1].sum()))
    second = slice(int(info.counts[:1].sum()), int(info.counts[:2].sum()))
    assert info.body_a[first] == ("a",)
    assert info.body_a[second] == ("b", "c")
    assert info.point_id[first].tolist() == [0]
    assert info.point_id[second].tolist() == [0, 1]


def test_point_info_empty_selection() -> None:
    """An empty point selection uses zero-length arrays and empty labels."""
    info = _point_info(
        env_ids=_ids(),
        counts=_ids(),
        point_id=_ids(),
        body_a=(),
        body_b=(),
        position=np.empty((0, 3), dtype=np.float64),
        normal_a_to_b=np.empty((0, 3), dtype=np.float64),
        force_on_b=np.empty((0, 3), dtype=np.float64),
        impulse_on_b=np.empty((0, 3), dtype=np.float64),
        separation=np.empty((0,), dtype=np.float64),
        friction=np.empty((0, 3), dtype=np.float64),
        collider_a=(),
        collider_b=(),
    )
    assert info.env_ids.shape == (0,)
    assert info.counts.shape == (0,)
    assert info.point_id.shape == (0,)
    assert info.position.shape == (0, 3)
    assert info.impulse_on_b.shape == (0, 3)
    assert info.truncated is False
    assert info.separation is not None
    assert info.separation.shape == (0,)


@pytest.mark.parametrize(
    "arguments",
    [
        {"snapshot_id": -1},
        {"snapshot_id": 1.5},
        {"counts": _ids(1, 1)},
        {"counts": _ids(-1)},
        {"body_a": ("only",)},
        {"body_b": ("only",)},
        {"collider_a": ("only",)},
        {"collider_b": ("only",)},
        {"normal_a_to_b": np.zeros((2, 2), dtype=np.float64)},
        {"force_on_b": np.zeros((2, 2), dtype=np.float64)},
        {"impulse_on_b": np.zeros((2, 2), dtype=np.float64)},
        {"friction": np.zeros((2, 2), dtype=np.float64)},
        {"separation": np.zeros((1,), dtype=np.float64)},
        {"point_id": np.array([0, 1], dtype=np.int32)},
        {"point_id": _ids(0, 0)},
        {"position": np.full((2, 3), np.inf, dtype=np.float64)},
        {"truncated": 1},
    ],
)
def test_point_info_rejects_bad_payload(arguments: dict[str, object]) -> None:
    """Bad counts, labels, optional shapes, point ids, and values fail."""
    with pytest.raises(ContactContractError):
        _point_info(**arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"physics_dt": 0},
        {"physics_dt": -0.002},
        {"physics_dt": float("nan")},
        {"physics_dt": float("inf")},
        {"physics_dt": -float("inf")},
        {"physics_dt": True},
        {"physics_dt": "0.002"},
        {"physics_dt": None},
    ],
)
def test_point_info_rejects_bad_physics_dt(arguments: dict[str, object]) -> None:
    """``physics_dt`` is a finite positive number, never a bool or sentinel."""
    with pytest.raises(ContactContractError) as excinfo:
        _point_info(**arguments)
    assert excinfo.value.field == "physics_dt"


def test_point_info_accepts_positive_physics_dt() -> None:
    """A positive int or float is a valid one-substep physics period."""
    for value in (1, 0.002):
        info = _point_info(physics_dt=value)
        assert float(info.physics_dt) == pytest.approx(float(value))
        assert info.impulse_on_b.shape == (2, 3)


def test_point_info_stores_normal_and_force_without_rewriting() -> None:
    """Normal/force arrays are stored exactly; no normalization or sign flip."""
    normal = np.array([[0.0, 0.0, 2.0], [0.0, -3.0, 0.0]], dtype=np.float64)
    force = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0]], dtype=np.float64)
    info = _point_info(normal_a_to_b=normal, force_on_b=force)
    np.testing.assert_array_equal(info.normal_a_to_b, normal)
    np.testing.assert_array_equal(info.force_on_b, force)
    np.testing.assert_array_equal(info.impulse_on_b, force * 0.002)


def test_point_info_truncated_is_data() -> None:
    """``truncated`` is an explicit bool, not inferred from counts."""
    assert _point_info(truncated=True).truncated is True
    assert _point_info().truncated is False


def test_point_info_optional_fields_are_honest() -> None:
    """Missing optional detail is ``None``; an explicit zero array is data."""
    without_detail = _point_info()
    assert without_detail.separation is None
    assert without_detail.friction is None
    assert without_detail.collider_a is None
    assert without_detail.collider_b is None
    zero = np.zeros((2,), dtype=np.float64)
    with_zero = _point_info(separation=zero)
    assert with_zero.separation is zero


@pytest.mark.parametrize("record", [_body_info(), _point_info()])
def test_records_are_frozen_and_slotted(record: object) -> None:
    """A record cannot rebind an attribute and has no instance ``__dict__``."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(record, "snapshot_id", 1)
    with pytest.raises(AttributeError):
        getattr(record, "__dict__")
