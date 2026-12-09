"""Run-scoped managed value store and immutable boundary snapshots.

A :class:`ValueStore` carries per-env tensors and JSON values published by user
code, components or output components.  Core owns transport, ownership and boundary
validation only: it never interprets a value name, dtype, trailing shape or
JSON structure.

Every stored value is wrapped in a frozen :class:`ValueEnvelope` with typed
:class:`ValueMetadata` (owner, kind, tick, sequence, env selection and content
kind).  The envelope is the boundary type; consumers that only need the payload
can keep using the transitional payload read methods (:meth:`ValueStore.get`,
:meth:`ValueStore.snapshot`) until they migrate.

Ownership is first-writer-wins.  The first owner that publishes a name claims
it for the life of the store; another owner can never silently take the name
over, even after the value is cleared.  Clearing removes values, not claims.

Values are copied on the way in and on every read.  Tensor values are detached
clones; JSON values are deep copies.  A missing name is absent (``None`` /
``False``), never a silent zero.

A store carries two value kinds:

- ``"level"`` values persist across ticks until overwritten or cleared;
- ``"event"`` values live only for the current tick.  ``begin_tick`` evicts the
  previous tick's events and ``end_tick`` evicts the current tick's events.
  Events are not a queue: there is no history, drain, async delivery or
  wildcard matching, and this is not an event bus.

The store is instance-owned and single-threaded: publish, read and clear all
run on the owning thread (the engine thread in a live run).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import torch

from unigym._typing import JsonValue
from unigym.core.episode_termination import ensure_json_value

__all__ = [
    "Value",
    "ValuePayload",
    "ValueKind",
    "ValueContent",
    "ValueMetadata",
    "ValueEnvelope",
    "ValueView",
    "ValuePublisher",
    "ValueSnapshot",
    "StepValues",
    "ValueStore",
    "ValueOwnershipError",
]

#: A managed payload is either a per-env tensor or a JSON-safe tree.
ValuePayload: TypeAlias = torch.Tensor | JsonValue

#: Transitional alias kept for the existing payload API.
Value: TypeAlias = ValuePayload

#: A value either persists across ticks (``level``) or lives for one tick
#: (``event``).
ValueKind: TypeAlias = Literal["level", "event"]

#: The concrete transport shape of a payload.
ValueContent: TypeAlias = Literal["tensor", "json"]

_KINDS: frozenset[str] = frozenset({"level", "event"})
_CONTENTS: frozenset[str] = frozenset({"tensor", "json"})


class ValueOwnershipError(ValueError):
    """A value name is already claimed by a different owner.

    Claims are never reassigned.  The message names the value and both the
    requesting owner and the claiming owner so the conflict is actionable.
    """

    def __init__(self, name: str, owner: str, claimed_by: str):
        super().__init__(
            f"value {name!r} is already owned by {claimed_by!r}; "
            f"{owner!r} cannot publish or clear it (claims are not reassigned)"
        )
        self.name = name
        self.owner = owner
        self.claimed_by = claimed_by


@dataclass(frozen=True, slots=True)
class ValueMetadata:
    """Transport metadata attached to one :class:`ValueEnvelope`.

    ``tick`` and ``sequence`` are derived by the store, never supplied by a
    publisher, so metadata is deterministic for a given publish order.
    ``env_ids`` scopes an event or records the logical publisher selection;
    tensor payloads remain full-vector for transport.
    """

    owner: str
    kind: ValueKind
    tick: int
    sequence: int
    env_ids: tuple[int, ...] | None
    content: ValueContent

    def __post_init__(self) -> None:
        _require_non_empty_str(self.owner, field="ValueMetadata.owner")
        if self.kind not in _KINDS:
            raise ValueError(
                f"ValueMetadata.kind must be one of {sorted(_KINDS)}, got {self.kind!r}"
            )
        _require_non_negative_int(self.tick, field="ValueMetadata.tick")
        _require_non_negative_int(self.sequence, field="ValueMetadata.sequence")
        if self.env_ids is not None:
            if not isinstance(self.env_ids, tuple):
                raise TypeError(
                    "ValueMetadata.env_ids must be a tuple[int, ...] or None, got "
                    f"{type(self.env_ids).__name__}"
                )
            seen: set[int] = set()
            for env_id in self.env_ids:
                if isinstance(env_id, bool) or not isinstance(env_id, int):
                    raise TypeError(f"ValueMetadata.env_ids contains a non-int id {env_id!r}")
                if env_id < 0:
                    raise ValueError(f"ValueMetadata.env_ids contains a negative id {env_id}")
                if env_id in seen:
                    raise ValueError(
                        "ValueMetadata.env_ids must be duplicate-free, got " f"{self.env_ids!r}"
                    )
                seen.add(env_id)
        if self.content not in _CONTENTS:
            raise ValueError(
                "ValueMetadata.content must be one of " f"{sorted(_CONTENTS)}, got {self.content!r}"
            )


@dataclass(frozen=True, slots=True)
class ValueEnvelope:
    """One named payload plus its derived transport metadata.

    The object is frozen and owns an isolated payload copy.  Constructing an
    envelope validates the payload boundary and that ``metadata.content``
    matches the payload shape; the store validates the per-store leading
    dimension and device before construction.
    """

    name: str
    payload: ValuePayload
    metadata: ValueMetadata

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, field="ValueEnvelope.name")
        if not isinstance(self.metadata, ValueMetadata):
            raise TypeError(
                "ValueEnvelope.metadata must be a ValueMetadata, got "
                f"{type(self.metadata).__name__}"
            )
        payload, content = _validated_payload(self.name, self.payload)
        if content != self.metadata.content:
            raise ValueError(
                f"ValueEnvelope {self.name!r} metadata.content is "
                f"{self.metadata.content!r} but the payload is {content!r}"
            )
        object.__setattr__(self, "payload", payload)


@runtime_checkable
class ValueView(Protocol):
    """Read-only payload view over run-scoped managed values."""

    def get(self, name: str) -> Value | None:
        """Return an isolated copy of *name*'s payload, or ``None``."""
        ...

    def snapshot(self) -> Mapping[str, Value]:
        """Return an isolated mapping of every current payload."""
        ...

    def __contains__(self, name: object) -> bool:
        """Return whether *name* is present."""
        ...


@runtime_checkable
class ValuePublisher(Protocol):
    """Write-only value face bound to one owner."""

    def publish(
        self,
        name: str,
        payload: ValuePayload,
        *,
        kind: ValueKind = "level",
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Store *payload* under *name* for the bound owner."""
        ...

    def clear(self, name: str) -> None:
        """Remove the bound owner's value under *name* (the claim remains)."""
        ...


def _require_non_empty_str(value: object, *, field: str) -> str:
    """Validate a non-empty string field and return it."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty str, got {value!r}")
    return value


def _require_non_negative_int(value: object, *, field: str) -> int:
    """Validate a non-negative int field (bools rejected) and return it."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative int, got {value!r}")
    return value


def _validated_payload(name: str, payload: ValuePayload) -> tuple[ValuePayload, ValueContent]:
    """Validate and return an isolated payload copy plus its content kind."""
    if isinstance(payload, torch.Tensor):
        if payload.layout != torch.strided:
            raise ValueError(f"value {name!r} must be a dense tensor, got layout {payload.layout}")
        return payload.detach().clone(), "tensor"
    return ensure_json_value(payload, where=f"value {name!r}"), "json"


def _copy_payload(payload: ValuePayload) -> ValuePayload:
    """Return a detached/deep private copy of one managed payload."""
    if isinstance(payload, torch.Tensor):
        return payload.detach().clone()
    return copy.deepcopy(payload)


def _copy_envelope(envelope: ValueEnvelope) -> ValueEnvelope:
    """Return an envelope with an isolated payload copy."""
    return ValueEnvelope(
        name=envelope.name,
        payload=envelope.payload,
        metadata=envelope.metadata,
    )


class _Subscription:
    """One synchronous envelope-change subscription."""

    __slots__ = ("callback", "names")

    def __init__(
        self,
        callback: Callable[[str, ValueEnvelope | None], None],
        names: frozenset[str] | None,
    ) -> None:
        self.callback = callback
        self.names = names


class StepValues(Mapping[str, Value]):
    """Immutable payload snapshot of a :class:`ValueStore` at a boundary.

    The mapping has no mutation API.  Constructing it copies the source
    values, and every read (``[]``, ``get``, iteration through the mapping
    mixins, ``snapshot``) hands out a fresh isolated copy, so a retained
    snapshot can be read long after the producing callback returned without
    aliasing live state.
    """

    def __init__(self, values: Mapping[str, Value]):
        self._values: dict[str, Value] = {
            name: _copy_payload(value) for name, value in values.items()
        }

    def __getitem__(self, name: str) -> Value:
        return _copy_payload(self._values[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def snapshot(self) -> Mapping[str, Value]:
        """Return an isolated mapping of this snapshot's values."""
        return {name: _copy_payload(value) for name, value in self._values.items()}


class ValueSnapshot(Mapping[str, ValueEnvelope]):
    """Immutable envelope snapshot of a :class:`ValueStore`.

    Like :class:`StepValues`, every read returns an isolated copy, so a
    retained snapshot never aliases live store state.  ``events()`` exposes the
    snapshot's event envelopes in sequence order and ``payloads()`` exposes the
    transitional payload-only mapping.
    """

    def __init__(self, envelopes: Mapping[str, ValueEnvelope]):
        self._envelopes: dict[str, ValueEnvelope] = {
            name: _copy_envelope(envelope) for name, envelope in envelopes.items()
        }

    def __getitem__(self, name: str) -> ValueEnvelope:
        return _copy_envelope(self._envelopes[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._envelopes)

    def __len__(self) -> int:
        return len(self._envelopes)

    def __contains__(self, name: object) -> bool:
        return name in self._envelopes

    def events(self) -> tuple[ValueEnvelope, ...]:
        """Return this snapshot's event envelopes in sequence order."""
        events = [
            envelope for envelope in self._envelopes.values() if envelope.metadata.kind == "event"
        ]
        events.sort(key=lambda envelope: envelope.metadata.sequence)
        return tuple(_copy_envelope(envelope) for envelope in events)

    def payloads(self) -> Mapping[str, ValuePayload]:
        """Return an isolated payload-only mapping of this snapshot."""
        return {name: _copy_payload(envelope.payload) for name, envelope in self._envelopes.items()}


class _BoundValuePublisher:
    """Write-only publisher bound to one owner of a :class:`ValueStore`."""

    def __init__(self, store: ValueStore, owner: str):
        self._store = store
        self._owner = owner

    def publish(
        self,
        name: str,
        payload: ValuePayload,
        *,
        kind: ValueKind = "level",
        env_ids: Sequence[int] | None = None,
    ) -> None:
        self._store.publish(self._owner, name, payload, kind=kind, env_ids=env_ids)

    def emit(
        self,
        name: str,
        payload: ValuePayload,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        self._store.emit(self._owner, name, payload, env_ids=env_ids)

    def clear(self, name: str) -> None:
        self._store.clear(self._owner, name)


class ValueStore:
    """One run's managed envelopes, shared by publishers and boundary readers.

    Args:
        num_envs: Number of envs; every tensor payload's leading dimension must
            match it.
        device: Tensor device every tensor payload must live on.

    The store is instance-owned and single-threaded.  Level values persist
    until overwritten or cleared; event values live for the current tick;
    ownership claims persist for the store's lifetime.
    """

    name = "values"

    def __init__(self, num_envs: int, device: str | torch.device):
        if isinstance(num_envs, bool) or not isinstance(num_envs, int) or num_envs < 1:
            raise ValueError(f"ValueStore num_envs must be a positive int, got {num_envs!r}")
        self.num_envs = num_envs
        self.device = torch.device(device)
        self._envelopes: dict[str, ValueEnvelope] = {}
        self._writers: dict[str, str] = {}
        self._subscriptions: list[_Subscription] = []
        self._notifying = False
        self._tick = 0
        self._tick_active = False
        self._sequence = 0

    @property
    def tick(self) -> int:
        """Return the tick stamped into newly published metadata."""
        return self._tick

    def begin_tick(self, tick: int) -> None:
        """Start policy tick *tick*, evicting the previous tick's events.

        Event envelopes are not a queue: already-delivered events from earlier
        ticks are silently dropped with no duplicate clear notification.

        Raises:
            RuntimeError: called re-entrantly from a callback, or while a tick
                is already active.
            ValueError: *tick* is not a non-negative int.
        """
        self._require_not_notifying()
        _require_non_negative_int(tick, field="ValueStore tick")
        if self._tick_active:
            raise RuntimeError(
                f"begin_tick({tick}) called while tick {self._tick} is active; "
                "call end_tick() first"
            )
        self._evict_events()
        self._tick = tick
        self._tick_active = True

    def end_tick(self) -> None:
        """End the active tick, evicting the current tick's events.

        Raises:
            RuntimeError: called re-entrantly from a callback, or with no
                active tick.
        """
        self._require_not_notifying()
        if not self._tick_active:
            raise RuntimeError("end_tick() called without begin_tick()")
        self._evict_events()
        self._tick_active = False

    def publisher(self, owner: str) -> ValuePublisher:
        """Return a write-only publisher bound to *owner*."""
        self._require_owner(owner)
        return _BoundValuePublisher(self, owner)

    def subscribe(
        self,
        callback: Callable[[str, Value | None], None],
        *,
        names: frozenset[str] | None = None,
    ) -> Callable[[], None]:
        """Register a synchronous payload-change *callback* for this store.

        The callback runs in registration order immediately after a successful
        :meth:`publish` (``(name, payload)``) and after a :meth:`clear` that
        actually removed a value (``(name, None)``).  It never runs for reads,
        snapshots or refused publishes.  Each callback gets its own isolated
        copy of the payload and must be small and non-throwing: a raising
        callback propagates out of the publish/clear that fired it.

        With ``names=None`` every name is delivered; otherwise only the exact
        listed names are delivered (there is no wildcard or pattern syntax).
        Unsubscribing is idempotent.  Like the rest of the store, subscribing
        and notifying are single-threaded on the owning thread.

        Args:
            callback: Callable taking ``(name, payload_or_none)``.
            names: Optional exact-name filter as a frozenset.

        Returns:
            An idempotent callable that removes this subscription.

        Raises:
            TypeError: *callback* is not callable or *names* is not a
                frozenset.
            ValueError: *names* contains a non-string or empty name.
        """
        if not callable(callback):
            raise TypeError(f"subscription callback must be callable, got {callback!r}")

        def deliver(name: str, envelope: ValueEnvelope | None) -> None:
            callback(name, None if envelope is None else envelope.payload)

        return self._add_subscription(deliver, names)

    def subscribe_envelopes(
        self,
        callback: Callable[[str, ValueEnvelope | None], None],
        *,
        names: frozenset[str] | None = None,
    ) -> Callable[[], None]:
        """Register a synchronous envelope-change *callback* for this store.

        Same delivery, ordering and isolation rules as :meth:`subscribe`, but
        the callback receives the full :class:`ValueEnvelope` (or ``None`` on a
        clear) instead of only the payload.

        Raises:
            TypeError: *callback* is not callable or *names* is not a
                frozenset.
            ValueError: *names* contains a non-string or empty name.
        """
        if not callable(callback):
            raise TypeError(f"subscription callback must be callable, got {callback!r}")
        return self._add_subscription(callback, names)

    def publish(
        self,
        owner: str,
        name: str,
        payload: ValuePayload,
        *,
        kind: ValueKind = "level",
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Store *payload* under *name* on behalf of *owner* (last write wins).

        Metadata is derived by the store: ``tick`` is the current tick,
        ``sequence`` is the next publish sequence, ``content`` is the payload
        shape and ``env_ids`` is the normalized selection.  Subscribers are
        notified after the value is stored.

        Raises:
            RuntimeError: called re-entrantly from a subscription callback.
            ValueOwnershipError: *name* is already claimed by another owner.
            ValueError: *owner*/*name* is not a non-empty string, *kind* is not
                a legal value kind, *env_ids* is invalid or *payload* violates
                the tensor/JSON transport contract.
            TypeError: *payload* is not JSON-safe.
        """
        self._require_not_notifying()
        self._require_owner(owner)
        self._require_name(name)
        if kind not in _KINDS:
            raise ValueError(f"value {name!r} kind must be one of {sorted(_KINDS)}, got {kind!r}")
        writer = self._writers.get(name)
        if writer is not None and writer != owner:
            raise ValueOwnershipError(name, owner, writer)
        stored = self._checked_value(name, payload)
        selected = self._normalize_env_ids(env_ids)
        content: ValueContent = "tensor" if isinstance(stored, torch.Tensor) else "json"
        metadata = ValueMetadata(
            owner=owner,
            kind=kind,
            tick=self._tick,
            sequence=self._sequence,
            env_ids=selected,
            content=content,
        )
        envelope = ValueEnvelope(name=name, payload=stored, metadata=metadata)
        self._writers[name] = owner
        self._envelopes[name] = envelope
        self._sequence += 1
        self._notify(name, envelope)

    def emit(
        self,
        owner: str,
        name: str,
        payload: ValuePayload,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Publish a one-tick event envelope (``kind="event"``)."""
        self.publish(owner, name, payload, kind="event", env_ids=env_ids)

    def latest(self, name: str) -> ValueEnvelope | None:
        """Return an isolated copy of *name*'s latest envelope, or ``None``."""
        envelope = self._envelopes.get(name)
        return None if envelope is None else _copy_envelope(envelope)

    def get(self, name: str) -> Value | None:
        """Return an isolated copy of *name*'s payload, or ``None`` when absent."""
        envelope = self._envelopes.get(name)
        return None if envelope is None else _copy_payload(envelope.payload)

    def __contains__(self, name: object) -> bool:
        return name in self._envelopes

    def snapshot(self) -> StepValues:
        """Return an immutable payload snapshot with isolated copies of all values."""
        return StepValues({name: envelope.payload for name, envelope in self._envelopes.items()})

    def snapshot_envelopes(self) -> ValueSnapshot:
        """Return an immutable envelope snapshot with isolated copies."""
        return ValueSnapshot(self._envelopes)

    def events(self) -> tuple[ValueEnvelope, ...]:
        """Return the current tick's event envelopes in sequence order."""
        events = [
            envelope for envelope in self._envelopes.values() if envelope.metadata.kind == "event"
        ]
        events.sort(key=lambda envelope: envelope.metadata.sequence)
        return tuple(_copy_envelope(envelope) for envelope in events)

    def clear(self, owner: str, name: str | None = None) -> None:
        """Remove *owner*'s values while retaining ownership claims.

        With *name*, remove that one value; with ``None``, remove every value
        currently owned by *owner*.  Claims are never released.  A clear
        notifies subscribers once per value it actually removed, with
        ``None``; clearing an absent name is a silent no-op.  With ``None`` the
        removal completes before notification starts, so a raising callback
        stops the remaining notifications but the values stay removed.

        Raises:
            RuntimeError: called re-entrantly from a subscription callback.
            ValueOwnershipError: *name* is claimed by another owner.
            ValueError: *owner*/*name* is not a non-empty string.
        """
        self._require_not_notifying()
        self._require_owner(owner)
        if name is None:
            owned = [key for key in self._envelopes if self._writers.get(key) == owner]
            for key in owned:
                del self._envelopes[key]
            for key in owned:
                self._sequence += 1
                self._notify(key, None)
            return
        self._require_name(name)
        writer = self._writers.get(name)
        if writer is not None and writer != owner:
            raise ValueOwnershipError(name, owner, writer)
        if name in self._envelopes:
            del self._envelopes[name]
            self._sequence += 1
            self._notify(name, None)

    def _add_subscription(
        self,
        callback: Callable[[str, ValueEnvelope | None], None],
        names: frozenset[str] | None,
    ) -> Callable[[], None]:
        """Validate and register one envelope callback, returning unsubscribe."""
        selected = self._subscription_names(names)
        subscription = _Subscription(callback, selected)
        self._subscriptions.append(subscription)

        def unsubscribe() -> None:
            for index, existing in enumerate(self._subscriptions):
                if existing is subscription:
                    del self._subscriptions[index]
                    return

        return unsubscribe

    def _checked_value(self, name: str, payload: ValuePayload) -> ValuePayload:
        """Validate and return a private copy of one transported payload."""
        if isinstance(payload, torch.Tensor):
            if payload.layout != torch.strided:
                raise ValueError(
                    f"value {name!r} must be a dense tensor, got layout {payload.layout}"
                )
            if payload.ndim < 1 or int(payload.shape[0]) != self.num_envs:
                raise ValueError(
                    f"value {name!r} tensor must have leading dimension "
                    f"num_envs={self.num_envs}, got shape {tuple(payload.shape)}"
                )
            if payload.device != self.device:
                raise ValueError(
                    f"value {name!r} tensor device {payload.device} does not match "
                    f"store device {self.device}"
                )
            return payload.detach().clone()
        return ensure_json_value(payload, where=f"value {name!r}")

    def _normalize_env_ids(self, env_ids: Sequence[int] | None) -> tuple[int, ...] | None:
        """Validate and return a sorted, duplicate-free env id selection."""
        if env_ids is None:
            return None
        if isinstance(env_ids, (str, bytes)) or not isinstance(env_ids, Sequence):
            raise TypeError(
                "value env_ids must be a sequence of ints or None, got " f"{type(env_ids).__name__}"
            )
        normalized: list[int] = []
        seen: set[int] = set()
        for env_id in env_ids:
            if isinstance(env_id, bool) or not isinstance(env_id, int):
                raise TypeError(f"value env id must be an int, got {env_id!r}")
            if env_id < 0 or env_id >= self.num_envs:
                raise ValueError(f"value env id {env_id} is outside [0, num_envs={self.num_envs})")
            if env_id in seen:
                raise ValueError(f"value env ids must be duplicate-free, got {tuple(env_ids)!r}")
            seen.add(env_id)
            normalized.append(env_id)
        return tuple(sorted(normalized))

    def _evict_events(self) -> None:
        """Drop every event envelope, keeping level values."""
        stale = [
            name for name, envelope in self._envelopes.items() if envelope.metadata.kind == "event"
        ]
        for name in stale:
            del self._envelopes[name]

    @staticmethod
    def _subscription_names(names: object) -> frozenset[str] | None:
        """Validate and return the exact-name subscription filter."""
        if names is None:
            return None
        if not isinstance(names, frozenset):
            raise TypeError(
                "subscription names must be a frozenset of non-empty str or "
                f"None, got {type(names).__name__}"
            )
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(f"subscription name must be a non-empty str, got {name!r}")
        return names

    def _notify(self, name: str, envelope: ValueEnvelope | None) -> None:
        """Deliver one change to matching subscribers in registration order."""
        if not self._subscriptions:
            return
        targets = tuple(self._subscriptions)
        self._notifying = True
        try:
            for subscription in targets:
                if subscription.names is not None and name not in subscription.names:
                    continue
                if subscription not in self._subscriptions:
                    continue
                delivered = None if envelope is None else _copy_envelope(envelope)
                subscription.callback(name, delivered)
        finally:
            self._notifying = False

    def _require_not_notifying(self) -> None:
        """Refuse a store mutation that a callback issued re-entrantly."""
        if self._notifying:
            raise RuntimeError(
                "cannot publish or clear a value store during a "
                "subscription notification; callbacks must not mutate the store "
                "(defer the mutation until publish/clear returns)"
            )

    @staticmethod
    def _require_owner(owner: object) -> None:
        if not isinstance(owner, str) or not owner:
            raise ValueError(f"value owner must be a non-empty str, got {owner!r}")

    @staticmethod
    def _require_name(name: object) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"value name must be a non-empty str, got {name!r}")
