"""Neutral contact capture request: defaults and cross-field rules."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from unigym.contact_contract import BackendContactConfig, ContactContractError


def test_default_config_captures_nothing() -> None:
    """Every capture flag is False and the filter/cap are unset."""
    config = BackendContactConfig()
    assert config.body_info is False
    assert config.point_info is False
    assert config.point_detail is False
    assert config.bodies == ()
    assert config.body_match == "any"
    assert config.max_points is None


@pytest.mark.parametrize("field", ["body_info", "point_info", "point_detail"])
@pytest.mark.parametrize("bad", [0, 1, np.bool_(True), None, "yes"])
def test_capture_flags_reject_non_bool(field: str, bad: object) -> None:
    """A capture flag accepts only an exact bool."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(**{field: bad})
    assert excinfo.value.field == field


def test_point_detail_requires_point_info() -> None:
    """Detail cannot be requested without the core point capture."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(point_detail=True)
    message = str(excinfo.value)
    assert "point_detail" in message
    assert "point_info" in message
    assert BackendContactConfig(point_info=True, point_detail=True).point_detail is True


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
def test_max_points_rejects_non_positive_or_non_int(bad: object) -> None:
    """A per-env cap is a positive int when present."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(point_info=True, max_points=bad)
    assert excinfo.value.field == "max_points"


def test_max_points_requires_point_info() -> None:
    """A per-env cap without point capture is an unused request."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(max_points=4)
    message = str(excinfo.value)
    assert "max_points" in message
    assert "point_info" in message
    assert BackendContactConfig(point_info=True, max_points=1).max_points == 1


def test_bodies_preserve_order() -> None:
    """The body filter is kept in request order."""
    config = BackendContactConfig(
        point_info=True,
        bodies=("right_palm", "left_palm"),
    )
    assert config.bodies == ("right_palm", "left_palm")


@pytest.mark.parametrize("bad", [("palm", "palm"), ("palm", ""), ("palm", 1), ["palm"], "palm"])
def test_bodies_reject_duplicates_blanks_or_non_tuple(bad: object) -> None:
    """Duplicate, blank, or non-tuple body filters fail."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(body_info=True, bodies=bad)
    assert excinfo.value.field == "bodies"


@pytest.mark.parametrize("bad", ["ANY", "either", "Both", "", 0, None, ["any"]])
def test_body_match_rejects_anything_but_any_or_both(bad: object) -> None:
    """``body_match`` is the literal string ``"any"`` or ``"both"``."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(point_info=True, body_match=bad)
    assert excinfo.value.field == "body_match"


def test_body_match_both_requires_point_info_and_bodies() -> None:
    """The both-sides filter is only meaningful for an L1 point filter."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(body_info=True, bodies=("palm",), body_match="both")
    assert excinfo.value.field == "body_match"
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(point_info=True, body_match="both")
    assert excinfo.value.field == "body_match"
    config = BackendContactConfig(
        point_info=True,
        bodies=("palm", "box"),
        body_match="both",
    )
    assert config.body_match == "both"


def test_non_empty_bodies_require_a_capture_flag() -> None:
    """A body filter without body or point capture would be unused."""
    with pytest.raises(ContactContractError) as excinfo:
        BackendContactConfig(bodies=("palm",))
    message = str(excinfo.value)
    assert "bodies" in message
    assert "body_info" in message and "point_info" in message
    assert BackendContactConfig(body_info=True, bodies=("palm",)).bodies == ("palm",)


def test_config_is_frozen_and_slotted() -> None:
    """A build-time request cannot be rebound and has no instance ``__dict__``."""
    config = BackendContactConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.body_info = True
    with pytest.raises(AttributeError):
        getattr(config, "__dict__")
