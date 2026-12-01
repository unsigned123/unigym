"""ContactManifold env-axis shape and payload invariants."""

from __future__ import annotations

import numpy as np
import pytest

from unigym.backend_contract import BackendInvariantError, ContactManifold


def _rows(count: int, *, value: float = 0.0) -> np.ndarray:
    return np.full((count, 3), value, dtype=np.float64)


def _manifold(
    *,
    env_ids: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    position: np.ndarray | None = None,
    normal: np.ndarray | None = None,
    force: np.ndarray | None = None,
    body_a: tuple[str, ...] = (),
    body_b: tuple[str, ...] = (),
) -> ContactManifold:
    env_ids = np.array([0], dtype=np.int64) if env_ids is None else env_ids
    counts = np.array([2], dtype=np.int64) if counts is None else counts
    total = int(counts.sum())
    position = _rows(total) if position is None else position
    normal = _rows(total) if normal is None else normal
    force = _rows(total) if force is None else force
    if not body_a:
        body_a = tuple(f"a{index}" for index in range(total))
    if not body_b:
        body_b = tuple(f"b{index}" for index in range(total))
    return ContactManifold(
        env_ids=env_ids,
        counts=counts,
        position=position,
        normal=normal,
        force=force,
        body_a=body_a,
        body_b=body_b,
    )


def test_single_env_manifold_holds_one_block():
    """One env with two contact points owns both rows."""
    manifold = _manifold()
    assert manifold.env_ids.shape == (1,)
    np.testing.assert_array_equal(manifold.counts, np.array([2], dtype=np.int64))
    assert manifold.position.shape == (2, 3)
    assert manifold.body_a == ("a0", "a1")


def test_empty_manifold_is_valid():
    """An empty selection has zero counts, ``(0, 3)`` arrays and no labels."""
    manifold = _manifold(
        env_ids=np.empty(0, dtype=np.int64),
        counts=np.empty(0, dtype=np.int64),
    )
    assert manifold.position.shape == (0, 3)
    assert manifold.body_a == ()
    assert manifold.body_b == ()


def test_manifold_blocks_slice_in_env_order():
    """``counts`` slices concatenated rows into per-env blocks."""
    manifold = _manifold(
        env_ids=np.array([2, 0], dtype=np.int64),
        counts=np.array([1, 2], dtype=np.int64),
        position=np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        normal=np.ones((3, 3), dtype=np.float64),
        force=np.ones((3, 3), dtype=np.float64),
        body_a=("a", "b", "c"),
        body_b=("x", "y", "z"),
    )
    first = slice(0, int(manifold.counts[:1].sum()))
    second = slice(int(manifold.counts[:1].sum()), int(manifold.counts[:2].sum()))
    np.testing.assert_array_equal(manifold.position[first], [[1.0, 0.0, 0.0]])
    np.testing.assert_array_equal(
        manifold.position[second],
        [[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
    )
    assert manifold.body_a[second] == ("b", "c")


def test_manifold_rejects_duplicate_env_ids():
    """Duplicate env ids are rejected as already-rejected upstream."""
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(
            env_ids=np.array([0, 0], dtype=np.int64),
            counts=np.array([1, 1], dtype=np.int64),
        )
    assert "duplicate-free" in str(excinfo.value)


def test_manifold_rejects_negative_counts():
    """A negative per-env count is rejected."""
    with pytest.raises(BackendInvariantError) as excinfo:
        ContactManifold(
            env_ids=np.array([0], dtype=np.int64),
            counts=np.array([-1], dtype=np.int64),
            position=np.empty((0, 3), dtype=np.float64),
            normal=np.empty((0, 3), dtype=np.float64),
            force=np.empty((0, 3), dtype=np.float64),
            body_a=(),
            body_b=(),
        )
    assert "non-negative" in str(excinfo.value)


@pytest.mark.parametrize(
    "env_ids, counts",
    [
        (np.array([0], dtype=np.int64), np.array([1, 1], dtype=np.int64)),
        (np.array([0, 1], dtype=np.int64), np.array([1], dtype=np.int64)),
    ],
)
def test_manifold_rejects_count_length_mismatch(env_ids: np.ndarray, counts: np.ndarray) -> None:
    """``counts`` must have exactly one entry per env id."""
    with pytest.raises(BackendInvariantError) as excinfo:
        ContactManifold(
            env_ids=env_ids,
            counts=counts,
            position=_rows(int(counts.sum())),
            normal=_rows(int(counts.sum())),
            force=_rows(int(counts.sum())),
            body_a=("a",) * int(counts.sum()),
            body_b=("b",) * int(counts.sum()),
        )
    assert "one entry per env id" in str(excinfo.value)


@pytest.mark.parametrize("field", ["position", "normal", "force"])
def test_manifold_rejects_wrong_array_length(field: str) -> None:
    """Each contact array must have ``counts.sum()`` rows."""
    kwargs = {field: _rows(1)}
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(**kwargs)
    assert field in str(excinfo.value)
    assert "(2, 3)" in str(excinfo.value)


@pytest.mark.parametrize("field", ["body_a", "body_b"])
def test_manifold_rejects_wrong_label_length(field: str) -> None:
    """Each label tuple must have one entry per contact row."""
    kwargs = {field: ("only",)}
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(**kwargs)
    assert field in str(excinfo.value)


def test_manifold_rejects_non_float64_position():
    """Contact arrays must be float64."""
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(position=_rows(2).astype(np.float32))
    assert "float64" in str(excinfo.value)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_manifold_rejects_non_finite_values(bad: float) -> None:
    """A NaN or Inf contact entry is rejected."""
    force = _rows(2)
    force[0, 0] = bad
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(force=force)
    assert "finite" in str(excinfo.value)


def test_manifold_rejects_non_int64_counts():
    """Counts must be int64."""
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(counts=np.array([2], dtype=np.int32))
    assert "int64" in str(excinfo.value)


def test_manifold_rejects_non_contiguous_arrays():
    """Non-contiguous contact arrays are rejected."""
    position = np.zeros((2, 6), dtype=np.float64)[:, ::2]
    assert position.shape == (2, 3)
    assert not position.flags["C_CONTIGUOUS"]
    with pytest.raises(BackendInvariantError) as excinfo:
        _manifold(position=position)
    assert "contiguous" in str(excinfo.value)
