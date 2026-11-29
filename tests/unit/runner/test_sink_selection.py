"""Pure sink stop/metric predicate composition helpers."""

from __future__ import annotations

from unigym.run._build.output import (
    _combine_stop,
    _metrics_source_for,
    _sink_stop_when,
)
from unigym.runner.sinks import FanOutSink
from tests._support.fakes.external_sink import (
    MetricsFeedSink,
    NonCallableMetricsSink,
    RecordingSink,
    StopPollingSink,
)


def test_fanout_stop_when_ors_children_and_ignores_plain_sinks() -> None:
    """Children without the capability contribute nothing to the OR."""
    first = StopPollingSink(False)
    second = StopPollingSink(True)
    fanout = FanOutSink(RecordingSink("plain"), first, second)

    assert fanout.stop_when() is True
    assert first.polls == 1
    assert second.polls == 1


def test_fanout_stop_when_short_circuits_at_the_first_true_child() -> None:
    first = StopPollingSink(True)
    second = StopPollingSink(False)

    assert FanOutSink(first, second).stop_when() is True
    assert second.polls == 0


def test_fanout_stop_when_participates_through_a_nested_fanout() -> None:
    """The composite does not flatten children; nested fan-out recurses itself."""
    inner = FanOutSink(StopPollingSink(True))

    assert FanOutSink(RecordingSink("plain"), inner).stop_when() is True


def test_sink_stop_when_detects_the_optional_capability_only() -> None:
    assert _sink_stop_when(None) is None
    assert _sink_stop_when(RecordingSink("plain")) is None

    stopper = StopPollingSink(False)
    predicate = _sink_stop_when(stopper)

    assert predicate is not None
    assert predicate() is False
    assert stopper.polls == 1


def test_combine_stop_keeps_the_single_predicate_unchanged() -> None:
    predicate = StopPollingSink(False).stop_when

    assert _combine_stop(None, None) is None
    assert _combine_stop(predicate, None) is predicate
    assert _combine_stop(None, predicate) is predicate


def test_combine_stop_ors_in_argument_order_with_short_circuit() -> None:
    calls: list[str] = []

    def first() -> bool:
        calls.append("first")
        return True

    def second() -> bool:
        calls.append("second")
        return False

    combined = _combine_stop(first, second)

    assert combined is not None
    assert combined() is True
    assert calls == ["first"]


def test_combine_stop_evaluates_the_second_predicate_when_needed() -> None:
    calls: list[str] = []

    def first() -> bool:
        calls.append("first")
        return False

    def second() -> bool:
        calls.append("second")
        return True

    combined = _combine_stop(first, second)

    assert combined is not None
    assert combined() is True
    assert calls == ["first", "second"]


def test_metrics_source_requires_callable_feed_members() -> None:
    assert _metrics_source_for(None) is None
    assert _metrics_source_for(RecordingSink("plain")) is None
    assert _metrics_source_for(NonCallableMetricsSink()) is None

    feed = MetricsFeedSink()
    assert _metrics_source_for(feed) is feed
