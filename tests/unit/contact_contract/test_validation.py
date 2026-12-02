"""Neutral contact contract validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from unigym.contact_contract.validation import (
    ContactContractError,
    require_body_match,
    require_bool,
    require_bool_mask,
    require_counts,
    require_env_ids,
    require_float64_matrix,
    require_float64_vector,
    require_name,
    require_name_rows,
    require_names,
    require_non_negative_int,
    require_optional_float64_matrix,
    require_optional_float64_vector,
    require_optional_name_rows,
    require_optional_positive_int,
    require_point_ids,
    require_positive_float,
    require_positive_int,
)


def _ids(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.int64)


def _vector(rows: int) -> np.ndarray:
    return np.zeros((rows,), dtype=np.float64)


def _matrix(rows: int, columns: int) -> np.ndarray:
    return np.zeros((rows, columns), dtype=np.float64)


def _assert_error(excinfo: pytest.ExceptionInfo[ContactContractError], field: str) -> str:
    assert excinfo.value.field == field
    message = str(excinfo.value)
    assert field in message
    assert "expected" in message
    return message


def test_require_bool_accepts_only_exact_bool() -> None:
    """Exact ``bool`` values pass through unchanged."""
    assert require_bool(True, field="flag") is True
    assert require_bool(False, field="flag") is False


@pytest.mark.parametrize("bad", [0, 1, np.bool_(True), None, "yes"])
def test_require_bool_rejects_non_bool(bad: object) -> None:
    """Non-bool values fail naming the field and actual type."""
    with pytest.raises(ContactContractError) as excinfo:
        require_bool(bad, field="flag")
    message = _assert_error(excinfo, "flag")
    assert type(bad).__name__ in message


def test_non_negative_int_accepts_zero_and_positive() -> None:
    """Non-negative integers are returned unchanged."""
    assert require_non_negative_int(0, field="step") == 0
    assert require_non_negative_int(3, field="step") == 3


@pytest.mark.parametrize("bad", [True, False, -1, 1.5, "1", None])
def test_non_negative_int_rejects_bool_negative_and_non_int(bad: object) -> None:
    """Bool, negative, and non-int values fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_non_negative_int(bad, field="step")
    _assert_error(excinfo, "step")


def test_positive_int_accepts_only_positive_int() -> None:
    """Positive integers pass; zero, bool and non-int fail."""
    assert require_positive_int(1, field="cap") == 1
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ContactContractError):
            require_positive_int(bad, field="cap")


def test_optional_positive_int_passes_none_and_validates_value() -> None:
    """``None`` passes through; a present value must be a positive int."""
    assert require_optional_positive_int(None, field="cap") is None
    assert require_optional_positive_int(2, field="cap") == 2
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ContactContractError):
            require_optional_positive_int(bad, field="cap")


def test_require_body_match_accepts_exact_strings() -> None:
    """Only the exact literals ``any`` and ``both`` pass."""
    assert require_body_match("any", field="body_match") == "any"
    assert require_body_match("both", field="body_match") == "both"


@pytest.mark.parametrize("bad", ["ANY", "Both", "either", "", 1, None, ["any"]])
def test_require_body_match_rejects_everything_else(bad: object) -> None:
    """Other strings and non-strings fail naming the field."""
    with pytest.raises(ContactContractError) as excinfo:
        require_body_match(bad, field="body_match")
    _assert_error(excinfo, "body_match")


def test_require_positive_float_accepts_positive_finite_numbers() -> None:
    """Positive int/float values are returned as floats."""
    assert require_positive_float(1, field="physics_dt") == 1.0
    assert require_positive_float(0.002, field="physics_dt") == pytest.approx(0.002)


@pytest.mark.parametrize(
    "bad",
    [0, -1, 0.0, -0.002, float("nan"), float("inf"), -float("inf"), True, False, "1", None],
)
def test_require_positive_float_rejects_non_positive_bool_or_non_numeric(
    bad: object,
) -> None:
    """Zero, negative, non-finite, bool and non-numeric values fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_positive_float(bad, field="physics_dt")
    _assert_error(excinfo, "physics_dt")


def test_require_name_accepts_non_empty_trimmed_str() -> None:
    """A non-empty trimmed name is returned unchanged."""
    assert require_name("palm", field="body") == "palm"


@pytest.mark.parametrize("bad", ["", " palm", "palm ", 1, None, b"palm"])
def test_require_name_rejects_non_str_or_untrimmed(bad: object) -> None:
    """Empty, padded, or non-str names fail naming the field."""
    with pytest.raises(ContactContractError) as excinfo:
        require_name(bad, field="body")
    _assert_error(excinfo, "body")


def test_require_names_preserves_order_and_allows_empty_when_requested() -> None:
    """Name tuples preserve request order and empty is optional."""
    assert require_names(("elbow", "shoulder"), field="bodies") == ("elbow", "shoulder")
    assert require_names((), field="bodies", allow_empty=True) == ()
    with pytest.raises(ContactContractError):
        require_names((), field="bodies")


@pytest.mark.parametrize("bad", [("a", "a"), ("a", ""), ("a", 1), ["a"], "a"])
def test_require_names_rejects_duplicates_blanks_or_non_tuple(bad: object) -> None:
    """Duplicate, blank, or non-tuple name collections fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_names(bad, field="bodies")
    _assert_error(excinfo, "bodies")


def test_require_name_rows_requires_exact_row_count() -> None:
    """Row labels must be a tuple with exactly ``rows`` names."""
    assert require_name_rows(("a", "b"), field="body_a", rows=2) == ("a", "b")
    assert require_name_rows((), field="body_a", rows=0) == ()
    for bad in (("a",), ("a", "b", "c"), ["a", "b"]):
        with pytest.raises(ContactContractError):
            require_name_rows(bad, field="body_a", rows=2)


def test_optional_name_rows_accept_none_and_none_entries() -> None:
    """The whole tuple may be ``None`` and individual entries may be ``None``."""
    assert require_optional_name_rows(None, field="collider_a", rows=2) is None
    assert require_optional_name_rows(("geom", None), field="collider_a", rows=2) == (
        "geom",
        None,
    )
    assert require_optional_name_rows((), field="collider_a", rows=0) == ()


@pytest.mark.parametrize("bad", [("geom",), ("geom", 1), ("geom", ""), ["geom", None]])
def test_optional_name_rows_rejects_wrong_rows_or_bad_entries(bad: object) -> None:
    """Wrong row counts and non-str non-None entries fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_optional_name_rows(bad, field="collider_a", rows=2)
    _assert_error(excinfo, "collider_a")


def test_env_ids_accept_empty_and_duplicate_free_int64() -> None:
    """Empty and duplicate-free ``int64`` vectors pass unchanged."""
    empty = _ids()
    assert require_env_ids(empty) is empty
    ids = _ids(2, 0)
    assert require_env_ids(ids, field="env_ids") is ids


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [0, 1],
        np.array([0], dtype=np.int32),
        np.zeros((1, 1), dtype=np.int64),
        np.arange(4, dtype=np.int64)[::2],
        _ids(0, 0),
    ],
)
def test_env_ids_reject_wrong_type_shape_stride_or_duplicates(bad: object) -> None:
    """Non-arrays, wrong dtype/shape, strided views and duplicates fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_env_ids(bad, field="env_ids")
    _assert_error(excinfo, "env_ids")


def test_counts_accept_empty_and_non_negative_length_matched() -> None:
    """Counts must match the env count and be non-negative."""
    empty = _ids()
    assert require_counts(empty, field="counts", env_count=0) is empty
    counts = _ids(0, 2)
    assert require_counts(counts, field="counts", env_count=2) is counts


@pytest.mark.parametrize(
    "bad, env_count",
    [
        (_ids(1), 2),
        (_ids(1, 2, 3), 2),
        (_ids(-1), 1),
        (np.array([1], dtype=np.int32), 1),
        (np.zeros((1, 1), dtype=np.int64), 1),
        (np.arange(4, dtype=np.int64)[::2], 2),
    ],
)
def test_counts_reject_wrong_length_negative_or_bad_array(bad: object, env_count: int) -> None:
    """Wrong length, negative entries, and bad arrays fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_counts(bad, field="counts", env_count=env_count)
    _assert_error(excinfo, "counts")


def test_point_ids_allow_duplicates_across_env_blocks() -> None:
    """Point ids are env-local, so the same id may reappear in another block."""
    point_id = _ids(0, 0)
    assert require_point_ids(point_id, field="point_id", counts=_ids(1, 1)) is point_id


@pytest.mark.parametrize(
    "bad, counts",
    [
        (_ids(0, 0), _ids(2)),
        (_ids(-1), _ids(1)),
        (_ids(0), _ids(2)),
        (np.array([0], dtype=np.int32), _ids(1)),
        (np.zeros((1, 1), dtype=np.int64), _ids(1)),
        (np.arange(4, dtype=np.int64)[::2], _ids(2)),
    ],
)
def test_point_ids_reject_duplicates_within_block_or_bad_array(
    bad: object, counts: np.ndarray
) -> None:
    """Within-block duplicates, negative ids, and bad arrays fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_point_ids(bad, field="point_id", counts=counts)
    _assert_error(excinfo, "point_id")


def test_bool_mask_requires_exact_dtype_shape_and_contiguity() -> None:
    """A C-contiguous ``bool_`` mask of the requested shape passes."""
    mask = np.ones((2, 3), dtype=np.bool_)
    assert require_bool_mask(mask, field="active", rows=2, columns=3) is mask
    for bad in (
        np.ones((2, 3), dtype=np.uint8),
        np.ones((2, 2), dtype=np.bool_),
        np.ones((2, 6), dtype=np.bool_)[:, ::2],
        [[True]],
    ):
        with pytest.raises(ContactContractError):
            require_bool_mask(bad, field="active", rows=2, columns=3)


def test_float64_vector_and_matrix_round_trip() -> None:
    """Finite C-contiguous float64 arrays pass unchanged."""
    vector = _vector(3)
    assert require_float64_vector(vector, field="separation", rows=3) is vector
    matrix = _matrix(2, 3)
    assert require_float64_matrix(matrix, field="force", rows=2, columns=3) is matrix


@pytest.mark.parametrize(
    "bad, rows, columns",
    [
        (_matrix(2, 3).astype(np.float32), 2, 3),
        (_matrix(2, 2), 2, 3),
        (_matrix(2, 6)[:, ::2], 2, 3),
        ([[0.0]], 1, 3),
    ],
)
def test_float64_matrix_rejects_dtype_shape_contiguity_or_type(
    bad: object, rows: int, columns: int
) -> None:
    """Wrong dtype, shape, stride, or non-array values fail."""
    with pytest.raises(ContactContractError) as excinfo:
        require_float64_matrix(bad, field="force", rows=rows, columns=columns)
    _assert_error(excinfo, "force")


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_float64_helpers_reject_non_finite(bad: float) -> None:
    """A non-finite entry is not valid engine data."""
    vector = _vector(1)
    vector[0] = bad
    with pytest.raises(ContactContractError) as excinfo:
        require_float64_vector(vector, field="separation", rows=1)
    assert "finite" in _assert_error(excinfo, "separation")
    matrix = _matrix(1, 3)
    matrix[0, 1] = bad
    with pytest.raises(ContactContractError) as excinfo:
        require_float64_matrix(matrix, field="force", rows=1, columns=3)
    assert "finite" in _assert_error(excinfo, "force")


def test_optional_float64_helpers_pass_none_and_validate_values() -> None:
    """Optional arrays pass ``None`` through and validate a present value."""
    assert require_optional_float64_vector(None, field="separation", rows=0) is None
    assert require_optional_float64_matrix(None, field="friction", rows=0, columns=3) is None
    vector = _vector(2)
    assert require_optional_float64_vector(vector, field="separation", rows=2) is vector
    matrix = _matrix(2, 3)
    assert require_optional_float64_matrix(matrix, field="friction", rows=2, columns=3) is matrix
    with pytest.raises(ContactContractError):
        require_optional_float64_vector(_vector(1), field="separation", rows=2)
    with pytest.raises(ContactContractError):
        require_optional_float64_matrix(_matrix(1, 3), field="friction", rows=2, columns=3)
