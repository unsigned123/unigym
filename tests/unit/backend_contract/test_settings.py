"""BackendSettings validation, env ids and immutability."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from unigym.backend_contract import (
    BackendInvariantError,
    BackendSettings,
    normalize_env_ids,
)


def test_settings_valid_env_ids_are_ascending_cpu_int64():
    """A valid settings object reports ascending CPU int64 env ids."""
    settings = BackendSettings(name="fake", num_envs=3, physics_dt=0.02)
    ids = settings.env_ids
    assert ids.dtype == np.dtype(np.int64)
    assert ids.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(ids, np.array([0, 1, 2], dtype=np.int64))


def test_settings_coerces_integer_physics_dt_to_float():
    """An integer physics_dt is stored as float without losing value."""
    settings = BackendSettings(name="fake", num_envs=1, physics_dt=1)
    assert isinstance(settings.physics_dt, float)
    assert settings.physics_dt == 1.0


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, "2"])
def test_settings_rejects_bad_num_envs(bad):
    """num_envs below one or of the wrong type fails fast."""
    with pytest.raises(BackendInvariantError) as excinfo:
        BackendSettings(name="fake", num_envs=bad, physics_dt=0.01)
    assert "num_envs" in str(excinfo.value)


@pytest.mark.parametrize("bad", [0.0, -0.5, math.inf, -math.inf, math.nan, True, "0.1"])
def test_settings_rejects_bad_physics_dt(bad):
    """physics_dt zero, negative, non-finite or non-numeric fails fast."""
    with pytest.raises(BackendInvariantError) as excinfo:
        BackendSettings(name="fake", num_envs=1, physics_dt=bad)
    assert "physics_dt" in str(excinfo.value)


@pytest.mark.parametrize("bad", ["", "   ", " fake", "fake "])
def test_settings_rejects_blank_or_padded_name(bad):
    """A blank or whitespace-padded backend name fails fast."""
    with pytest.raises(BackendInvariantError) as excinfo:
        BackendSettings(name=bad, num_envs=1, physics_dt=0.01)
    assert "name" in str(excinfo.value)


def test_settings_is_frozen():
    """A constructed settings object cannot be mutated."""
    settings = BackendSettings(name="fake", num_envs=1, physics_dt=0.01)
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.num_envs = 2


def test_normalize_env_ids_none_selects_all_in_order():
    """None selects every env as ascending int64 when multi-env is enabled."""
    ids = normalize_env_ids(None, 4, multi_env=True)
    np.testing.assert_array_equal(ids, np.array([0, 1, 2, 3], dtype=np.int64))


def test_normalize_env_ids_preserves_order_without_duplicates():
    """A duplicate-free explicit selection keeps its order."""
    ids = normalize_env_ids([2, 0, 1], 3, multi_env=True)
    assert ids.dtype == np.dtype(np.int64)
    assert ids.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(ids, np.array([2, 0, 1], dtype=np.int64))


@pytest.mark.parametrize("duplicates", [[0, 0], [1, 1, 0]])
def test_normalize_env_ids_rejects_duplicates(duplicates):
    """Duplicate ids are rejected in every mode so writes cannot be last-wins."""
    with pytest.raises(ValueError) as excinfo:
        normalize_env_ids(duplicates, 3, multi_env=True)
    message = str(excinfo.value)
    assert "env_ids" in message
    assert "duplicate-free env ids" in message


def test_normalize_env_ids_single_env_accepts_none_and_zero():
    """A single-env backend accepts only ``None`` or ``[0]``."""
    np.testing.assert_array_equal(
        normalize_env_ids(None, 1),
        np.array([0], dtype=np.int64),
    )
    np.testing.assert_array_equal(
        normalize_env_ids([0], 1),
        np.array([0], dtype=np.int64),
    )


def test_normalize_env_ids_single_env_rejects_empty_selection():
    """An empty selection is rejected for a single-env backend."""
    with pytest.raises(ValueError) as excinfo:
        normalize_env_ids([], 1)
    message = str(excinfo.value)
    assert "env_ids" in message
    assert "single-env backend" in message


def test_normalize_env_ids_single_env_rejects_multiple_envs():
    """``multi_env=False`` cannot be combined with more than one env."""
    with pytest.raises(BackendInvariantError) as excinfo:
        normalize_env_ids(None, 2)
    assert "num_envs" in str(excinfo.value)


def test_normalize_env_ids_multi_env_accepts_empty_selection():
    """An empty selection is an explicit no-op when multi-env is enabled."""
    ids = normalize_env_ids([], 2, multi_env=True)
    assert ids.dtype == np.dtype(np.int64)
    assert ids.shape == (0,)


@pytest.mark.parametrize(
    "bad",
    [
        "01",
        b"01",
        [[0, 1]],
        [0.0, 1.0],
        [True, False],
        [0, 3],
        [-1],
    ],
)
def test_normalize_env_ids_rejects_bad_inputs(bad):
    """Strings, 2-D, float, bool and out-of-range ids fail fast."""
    with pytest.raises(ValueError) as excinfo:
        normalize_env_ids(bad, 3, multi_env=True)
    message = str(excinfo.value)
    assert "env_ids" in message
    assert "expected" in message
