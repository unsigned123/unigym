"""ComponentStamp validation and the bounded debug-only ComponentTrace."""

from __future__ import annotations

import pytest

from unigym.components import ComponentStamp, ComponentTrace


def test_trace_records_stamps_in_order_with_monotonic_sequences() -> None:
    """Each recorded hook invocation gets the next debug sequence number."""
    trace = ComponentTrace(limit=8)

    first = trace.record(
        component="observe",
        phase="after_step",
        hook="on_tick",
        tick=4,
        result="ok",
    )
    second = trace.record(
        component="observe",
        phase="after_step",
        hook="after_reset",
        tick=4,
        result="ok",
    )

    assert first.sequence == 0
    assert second.sequence == 1
    assert trace.stamps == (first, second)
    assert len(trace) == 2


def test_trace_is_bounded_and_drops_the_oldest_stamp() -> None:
    """The retained window is the most recent ``limit`` stamps."""
    trace = ComponentTrace(limit=3)

    for tick in range(5):
        trace.record(
            component=f"c{tick}",
            phase="before_step",
            hook="on_tick",
            tick=tick,
            result="ok",
        )

    retained = trace.stamps
    assert len(retained) == 3
    assert [stamp.component for stamp in retained] == ["c2", "c3", "c4"]
    assert [stamp.sequence for stamp in retained] == [2, 3, 4]


def test_clear_drops_stamps_but_keeps_sequences_monotonic() -> None:
    """A cleared trace does not reuse debug sequence numbers."""
    trace = ComponentTrace(limit=2)
    trace.record(component="a", phase="before_step", hook="on_tick", tick=0, result="ok")

    trace.clear()
    next_stamp = trace.record(
        component="b", phase="before_step", hook="on_tick", tick=1, result="ok"
    )

    assert trace.stamps == (next_stamp,)
    assert next_stamp.sequence == 1


@pytest.mark.parametrize("limit", [True, 0, -1, 1.5, "1", None])
def test_trace_rejects_an_invalid_limit(limit: object) -> None:
    """The bound is a positive int, never a bool or non-int."""
    with pytest.raises(ValueError, match="limit"):
        ComponentTrace(limit=limit)


@pytest.mark.parametrize("result", ["failed", "", None, True])
def test_stamp_rejects_an_unknown_result(result: object) -> None:
    """Only the declared debug outcomes may be stamped."""
    with pytest.raises(ValueError, match="result"):
        ComponentStamp(
            sequence=0,
            component="c",
            phase="before_step",
            hook="on_tick",
            tick=0,
            result=result,
        )


@pytest.mark.parametrize("sequence", [True, -1, 1.0, "1"])
def test_stamp_rejects_an_invalid_sequence(sequence: object) -> None:
    """A sequence is a non-negative int, never a bool."""
    with pytest.raises(ValueError, match="sequence"):
        ComponentStamp(
            sequence=sequence,
            component="c",
            phase="before_step",
            hook="on_tick",
            tick=0,
            result="ok",
        )


@pytest.mark.parametrize("tick", [True, -1, 1.0, "1"])
def test_stamp_rejects_an_invalid_tick(tick: object) -> None:
    """A stamp tick is a non-negative int."""
    with pytest.raises(ValueError, match="tick"):
        ComponentStamp(
            sequence=0,
            component="c",
            phase="before_step",
            hook="on_tick",
            tick=tick,
            result="ok",
        )


@pytest.mark.parametrize("component", ["", "   ", None, 1])
def test_stamp_rejects_an_invalid_component_name(component: object) -> None:
    """A stamp names a real component."""
    with pytest.raises(ValueError, match="component"):
        ComponentStamp(
            sequence=0,
            component=component,
            phase="before_step",
            hook="on_tick",
            tick=0,
            result="ok",
        )


@pytest.mark.parametrize(
    ("phase", "hook", "match"),
    [
        ("during", "on_tick", "phase"),
        ("before_step", "on_begin", "hook"),
    ],
)
def test_stamp_rejects_unknown_phase_or_hook(phase: object, hook: object, match: str) -> None:
    """A stamp records only a real phase and hook name."""
    with pytest.raises(ValueError, match=match):
        ComponentStamp(
            sequence=0,
            component="c",
            phase=phase,
            hook=hook,
            tick=0,
            result="ok",
        )
