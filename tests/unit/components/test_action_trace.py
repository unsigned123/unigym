"""Bounded action-write trace keeps immutable, monotonic debug stamps."""

from __future__ import annotations

import dataclasses

import pytest

from unigym.components import ActionTrace, ActionWriteStamp


def _record(trace: ActionTrace, *, tick: int = 0, component: str = "action") -> ActionWriteStamp:
    return trace.record(
        component=component,
        tick=tick,
        hook="on_tick",
        phase="before_step",
        method="write_native_joint_position_target",
        articulation="arm",
        joint_names=("shoulder", "elbow"),
        env_ids=(0, 1),
        result="ok",
    )


def test_trace_is_bounded_and_keeps_monotonic_sequences() -> None:
    """Recording past the limit drops the oldest stamp but never reuses a sequence."""
    trace = ActionTrace(limit=2)

    first = _record(trace)
    second = _record(trace)
    third = _record(trace)

    assert trace.limit == 2
    assert [stamp.sequence for stamp in trace.stamps] == [second.sequence, third.sequence]
    assert [first.sequence, second.sequence, third.sequence] == [0, 1, 2]
    assert len(trace) == 2


def test_clear_drops_stamps_without_resetting_the_sequence() -> None:
    """``clear`` is debug-only and keeps monotonic sequence numbering."""
    trace = ActionTrace(limit=4)
    _record(trace)
    _record(trace)

    trace.clear()
    next_stamp = _record(trace)

    assert trace.stamps == (next_stamp,)
    assert next_stamp.sequence == 2


def test_trace_rejects_a_non_positive_limit() -> None:
    """The bound is a positive int, never a bool or zero."""
    for limit in (0, -1, True, 1.0, "2"):
        with pytest.raises(ValueError, match="limit"):
            ActionTrace(limit)


def test_stamp_is_frozen_slots_and_has_no_instance_dict() -> None:
    """A stamp is immutable diagnostic data with a fixed field set."""
    stamp = _record(ActionTrace(limit=1))

    assert [field.name for field in dataclasses.fields(ActionWriteStamp)] == [
        "sequence",
        "component",
        "tick",
        "hook",
        "phase",
        "method",
        "articulation",
        "joint_names",
        "env_ids",
        "result",
    ]
    assert not hasattr(stamp, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(stamp, "component", "other")


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("sequence", -1, "sequence"),
        ("sequence", True, "sequence"),
        ("component", "", "component"),
        ("tick", -1, "tick"),
        ("hook", "before_reset", "hook"),
        ("phase", "reset", "phase"),
        ("method", "write_root_state", "method"),
        ("articulation", "", "articulation"),
        ("joint_names", (), "joint_names"),
        ("joint_names", ("ok", ""), "joint_names"),
        ("env_ids", [0, 1], "env_ids"),
        ("env_ids", (0, 0), "duplicate-free"),
        ("result", "dropped", "result"),
    ],
)
def test_stamp_rejects_invalid_fields(field: str, value: object, match: str) -> None:
    """Each stamp field is validated with a teaching error."""
    fields: dict[str, object] = {
        "sequence": 0,
        "component": "action",
        "tick": 0,
        "hook": "on_tick",
        "phase": "before_step",
        "method": "write_soft_joint_torque",
        "articulation": "arm",
        "joint_names": ("shoulder",),
        "env_ids": None,
        "result": "ok",
    }
    fields[field] = value

    with pytest.raises((TypeError, ValueError), match=match):
        ActionWriteStamp(**fields)
