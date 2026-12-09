"""Typed ValueEnvelope/ValueMetadata boundaries and event tick semantics."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
import torch

from unigym.values import (
    StepValues,
    ValueEnvelope,
    ValueMetadata,
    ValueSnapshot,
    ValueStore,
)


def _store(num_envs: int = 2) -> ValueStore:
    return ValueStore(num_envs=num_envs, device="cpu")


def _metadata(
    *,
    owner: str = "alice",
    kind: str = "level",
    tick: int = 0,
    sequence: int = 0,
    env_ids: tuple[int, ...] | None = None,
    content: str = "json",
) -> ValueMetadata:
    return ValueMetadata(
        owner=owner,
        kind=kind,
        tick=tick,
        sequence=sequence,
        env_ids=env_ids,
        content=content,
    )


def _envelope(payload):
    kind = "tensor" if isinstance(payload, torch.Tensor) else "json"
    return ValueEnvelope(
        name="v",
        payload=payload,
        metadata=_metadata(content=kind),
    )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("owner", "", "owner"),
        ("owner", 3, "owner"),
        ("kind", "bogus", "kind"),
        ("tick", -1, "tick"),
        ("tick", True, "tick"),
        ("tick", 1.5, "tick"),
        ("sequence", -1, "sequence"),
        ("env_ids", [0], "env_ids"),
        ("env_ids", (True,), "non-int"),
        ("env_ids", (-1,), "negative"),
        ("env_ids", (1, 1), "duplicate"),
        ("content", "bogus", "content"),
    ],
)
def test_metadata_rejects_invalid_fields(field, value, match):
    """Metadata validates its typed fields at construction."""
    kwargs = {
        "owner": "alice",
        "kind": "level",
        "tick": 0,
        "sequence": 0,
        "env_ids": None,
        "content": "json",
    }
    kwargs[field] = value

    with pytest.raises((TypeError, ValueError), match=match):
        ValueMetadata(**kwargs)


def test_envelope_is_frozen_and_rejects_an_empty_name():
    """An envelope is immutable and its name is non-empty."""
    envelope = _envelope({"a": 1})

    with pytest.raises(FrozenInstanceError):
        envelope.name = "other"

    with pytest.raises(ValueError, match="name"):
        ValueEnvelope(name="", payload={"a": 1}, metadata=_metadata())


def test_envelope_copies_a_tensor_payload_on_construction():
    """Mutating the caller's tensor cannot change the envelope payload."""
    payload = torch.tensor([1.0, 2.0])

    envelope = _envelope(payload)
    payload[0] = 9.0

    stored = envelope.payload
    assert isinstance(stored, torch.Tensor)
    assert torch.equal(stored, torch.tensor([1.0, 2.0]))


def test_envelope_copies_a_json_payload_on_construction():
    """Mutating the caller's JSON tree cannot change the envelope payload."""
    payload = {"a": [1]}

    envelope = _envelope(payload)
    payload["a"].append(2)

    assert envelope.payload == {"a": [1]}


def test_envelope_freezes_a_mutable_json_payload_shape():
    """The stored JSON payload is the normalized private copy, not the input."""
    payload = (1, 2)

    envelope = _envelope(payload)

    assert envelope.payload == [1, 2]


def test_envelope_rejects_metadata_content_that_disagrees_with_payload():
    """A tensor payload cannot claim JSON content and vice versa."""
    with pytest.raises(ValueError, match="metadata.content"):
        ValueEnvelope(
            name="v",
            payload=torch.zeros(2),
            metadata=_metadata(content="json"),
        )

    with pytest.raises(ValueError, match="metadata.content"):
        ValueEnvelope(
            name="v",
            payload={"a": 1},
            metadata=_metadata(content="tensor"),
        )


def test_envelope_refuses_an_arbitrary_object_payload():
    """Payloads are exactly a tensor or a JSON-safe tree, never an object."""
    with pytest.raises(TypeError, match="JSON-safe"):
        ValueEnvelope(name="v", payload=object(), metadata=_metadata())


@pytest.mark.parametrize("payload", [float("nan"), float("inf"), float("-inf")])
def test_envelope_refuses_non_finite_float_payloads(payload):
    """Non-finite floats are not JSON-safe envelope payloads."""
    with pytest.raises(ValueError, match="finite"):
        ValueEnvelope(name="v", payload=payload, metadata=_metadata())


def test_envelope_refuses_a_sparse_tensor_payload():
    """Only dense (strided) tensors are transported in envelopes."""
    with pytest.raises(ValueError, match="dense"):
        ValueEnvelope(
            name="v",
            payload=torch.zeros(2, 3).to_sparse(),
            metadata=_metadata(content="tensor"),
        )


def test_publish_derives_deterministic_metadata():
    """Publish stamps owner, kind, tick, sequence and content by itself."""
    store = _store()

    store.publish("alice", "x", torch.ones(2))
    store.publish("alice", "y", {"a": 1})

    tensor_envelope = store.latest("x")
    json_envelope = store.latest("y")
    assert tensor_envelope is not None
    assert json_envelope is not None

    assert tensor_envelope.metadata == _metadata(
        owner="alice", kind="level", tick=0, sequence=0, content="tensor"
    )
    assert json_envelope.metadata == _metadata(
        owner="alice", kind="level", tick=0, sequence=1, content="json"
    )


def test_latest_returns_an_isolated_envelope_or_none():
    """latest returns a per-read copy and a missing name is absent."""
    store = _store()
    store.publish("alice", "x", torch.tensor([1.0, 2.0]))

    envelope = store.latest("x")
    assert isinstance(envelope, ValueEnvelope)
    payload = envelope.payload
    assert isinstance(payload, torch.Tensor)
    payload[0] = 9.0

    assert store.latest("missing") is None
    assert torch.equal(store.get("x"), torch.tensor([1.0, 2.0]))


def test_sequence_increments_on_every_publication():
    """Consecutive publications get consecutive deterministic sequences."""
    store = _store()

    store.publish("alice", "a", torch.ones(2))
    store.emit("alice", "e", {"a": 1})
    store.publish("alice", "b", torch.zeros(2))

    sequences = [
        store.latest("a").metadata.sequence,
        store.latest("e").metadata.sequence,
        store.latest("b").metadata.sequence,
    ]
    assert sequences == [0, 1, 2]


def test_clear_notifications_advance_the_sequence():
    """A clear that removes a value consumes one sequence number."""
    store = _store()

    store.publish("alice", "a", torch.ones(2))
    store.clear("alice", "a")
    store.clear("alice", "absent")
    store.publish("alice", "b", torch.zeros(2))

    envelope = store.latest("b")
    assert envelope is not None
    assert envelope.metadata.sequence == 2


def test_bound_publisher_emit_creates_an_event_envelope():
    """The concrete bound publisher exposes emit as a kind='event' shorthand."""
    store = _store()

    store.publisher("alice").emit("e", {"a": 1})

    envelope = store.latest("e")
    assert envelope is not None
    assert envelope.metadata.kind == "event"
    assert [event.name for event in store.events()] == ["e"]


def test_level_values_persist_across_ticks_while_events_do_not():
    """A level survives begin/end tick; an event only lives in its tick."""
    store = _store()

    store.begin_tick(3)
    store.publish("alice", "level", torch.ones(2))
    store.emit("alice", "event", {"a": 1})
    assert [envelope.name for envelope in store.events()] == ["event"]

    store.end_tick()

    assert store.latest("level") is not None
    assert store.latest("event") is None
    assert store.events() == ()

    store.begin_tick(4)
    assert store.latest("level") is not None
    assert store.events() == ()
    store.end_tick()


def test_begin_tick_evicts_previous_events_silently():
    """Starting a tick drops the previous tick's events without notification."""
    store = _store()
    seen = []
    store.subscribe_envelopes(lambda name, envelope: seen.append(name))

    store.emit("alice", "event", {"a": 1})
    seen.clear()

    store.begin_tick(1)
    store.end_tick()

    assert store.latest("event") is None
    assert seen == []


def test_events_are_ordered_by_sequence_not_publication_name():
    """Event enumeration follows deterministic publish sequence."""
    store = _store()
    store.begin_tick(0)

    store.emit("alice", "z", {"a": 1})
    store.emit("alice", "a", {"a": 2})

    assert [envelope.name for envelope in store.events()] == ["z", "a"]

    store.end_tick()


@pytest.mark.parametrize("tick", [True, -1, 1.5, "2", None])
def test_begin_tick_rejects_an_invalid_tick(tick):
    """A tick is a non-negative int, never a bool or non-int."""
    with pytest.raises(ValueError, match="tick"):
        _store().begin_tick(tick)


def test_tick_lifecycle_rejects_nested_begin_and_unmatched_end():
    """begin_tick and end_tick are a non-reentrant explicit pair."""
    store = _store()
    store.begin_tick(0)

    with pytest.raises(RuntimeError, match="active"):
        store.begin_tick(1)

    store.end_tick()
    with pytest.raises(RuntimeError, match="begin_tick"):
        store.end_tick()


def test_begin_tick_is_refused_from_a_subscription_callback():
    """A callback cannot start a tick during notification."""
    store = _store()

    def callback(name, envelope):
        store.begin_tick(1)

    store.subscribe_envelopes(callback)

    with pytest.raises(RuntimeError, match="subscription notification"):
        store.publish("alice", "x", torch.ones(2))


def test_publish_stamps_the_current_tick_from_begin_tick():
    """Metadata.tick is the explicit tick, not wall-clock time."""
    store = _store()
    store.begin_tick(7)

    store.publish("alice", "level", torch.ones(2))
    store.emit("alice", "event", {"a": 1})

    level = store.latest("level")
    event = store.latest("event")
    assert level is not None and level.metadata.tick == 7
    assert event is not None and event.metadata.tick == 7

    store.end_tick()
    store.publish("alice", "after", torch.ones(2))
    after = store.latest("after")
    assert after is not None and after.metadata.tick == 7


def test_publish_normalizes_a_duplicate_free_env_selection():
    """env_ids is normalized to a sorted tuple while tensors stay full-vector."""
    store = _store()
    store.publish("alice", "x", torch.ones(2), env_ids=[1, 0])

    envelope = store.latest("x")
    assert envelope is not None
    assert envelope.metadata.env_ids == (0, 1)
    payload = envelope.payload
    assert isinstance(payload, torch.Tensor)
    assert payload.shape == (2,)


@pytest.mark.parametrize(
    ("env_ids", "error", "match"),
    [
        ([2], ValueError, "outside"),
        ([-1], ValueError, "outside"),
        ([0, 0], ValueError, "duplicate-free"),
        ([True], TypeError, "int"),
        (3, TypeError, "sequence"),
        ("01", TypeError, "sequence"),
    ],
)
def test_publish_rejects_invalid_env_ids(env_ids, error, match):
    """A selection is a duplicate-free, in-range int sequence or None."""
    with pytest.raises(error, match=match):
        _store().publish("alice", "x", torch.ones(2), env_ids=env_ids)


def test_publish_rejects_an_unknown_value_kind():
    """Only the level and event kinds are transported."""
    with pytest.raises(ValueError, match="kind"):
        _store().publish("alice", "x", torch.ones(2), kind="bogus")


def test_emit_marks_the_envelope_as_an_event():
    """emit is publish with kind='event'."""
    store = _store()
    store.emit("alice", "e", {"a": 1})

    envelope = store.latest("e")
    assert envelope is not None
    assert envelope.metadata.kind == "event"
    assert store.events()[0].name == "e"


def test_envelope_subscription_receives_isolated_envelopes():
    """Each envelope subscriber gets its own copy, so mutation cannot leak."""
    store = _store()
    seen = []
    store.subscribe_envelopes(lambda name, envelope: seen.append((name, envelope)))

    store.publish("alice", "x", torch.tensor([1.0, 2.0]))

    name, envelope = seen[0]
    assert name == "x"
    assert isinstance(envelope, ValueEnvelope)
    payload = envelope.payload
    assert isinstance(payload, torch.Tensor)
    payload[0] = 9.0
    assert torch.equal(store.get("x"), torch.tensor([1.0, 2.0]))


def test_envelope_subscription_receives_none_on_clear():
    """A clear that removes a value notifies envelope subscribers with None."""
    store = _store()
    seen = []
    store.subscribe_envelopes(lambda name, envelope: seen.append((name, envelope)))
    store.publish("alice", "x", torch.ones(2))
    seen.clear()

    store.clear("alice", "x")

    assert seen == [("x", None)]


def test_snapshot_envelopes_is_immutable_and_isolated():
    """Envelope snapshots expose events/payloads without aliasing store state."""
    store = _store()
    store.begin_tick(0)
    store.publish("alice", "level", torch.tensor([1.0, 2.0]))
    store.emit("alice", "event", {"a": [1]})

    snapshot = store.snapshot_envelopes()
    assert isinstance(snapshot, ValueSnapshot)
    assert set(snapshot) == {"level", "event"}
    assert [envelope.name for envelope in snapshot.events()] == ["event"]

    store.end_tick()
    assert store.latest("event") is None
    assert [envelope.name for envelope in snapshot.events()] == ["event"]

    payloads = snapshot.payloads()
    level_payload = payloads["level"]
    assert isinstance(level_payload, torch.Tensor)
    level_payload[0] = 9.0
    envelope = snapshot["level"]
    stored = envelope.payload
    assert isinstance(stored, torch.Tensor)
    stored[1] = 8.0

    assert torch.equal(store.get("level"), torch.tensor([1.0, 2.0]))


def test_payload_snapshot_still_returns_step_values():
    """The transitional payload snapshot remains a StepValues mapping."""
    store = _store()
    store.publish("alice", "x", torch.ones(2))

    snapshot = store.snapshot()
    assert isinstance(snapshot, StepValues)
    assert "x" in snapshot
    assert torch.equal(snapshot["x"], torch.ones(2))


def test_envelopes_do_not_leak_between_stores():
    """Stores are instance-owned; no module-global envelope state exists."""
    first = _store()
    second = _store()

    first.publish("alice", "x", torch.ones(2))

    assert second.latest("x") is None
    assert "x" not in second
