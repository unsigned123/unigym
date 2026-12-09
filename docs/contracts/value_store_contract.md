# Value store contract

- Status: active
- Owner module: `unigym/values.py`

A `ValueStore` is the one run-scoped, semantics-free transport for managed
values.  Producers publish tensors or JSON-safe trees; a `CommandSampler`,
components and output components read them through the read-only `ValueView`
protocol.  A producer writes through the write-only `ValuePublisher` face.
Core owns transport, ownership and boundary validation
only: it never interprets a value name, dtype, trailing shape or JSON structure,
and it never maps a value to a command or an adapter observation.

This contract replaces the retired flat signal API.  There is no `SignalBus`,
`SignalView`, `SignalPublisher` or `bind_signals` in core.

## Surface

```python
ValuePayload: TypeAlias = torch.Tensor | JsonValue
ValueKind: TypeAlias = Literal["level", "event"]
ValueContent: TypeAlias = Literal["tensor", "json"]

@dataclass(frozen=True, slots=True)
class ValueMetadata:
    owner: str
    kind: ValueKind
    tick: int
    sequence: int
    env_ids: tuple[int, ...] | None
    content: ValueContent

@dataclass(frozen=True, slots=True)
class ValueEnvelope:
    name: str
    payload: ValuePayload
    metadata: ValueMetadata

class ValueView(Protocol):
    def get(self, name: str) -> ValuePayload | None: ...
    def snapshot(self) -> Mapping[str, ValuePayload]: ...
    def __contains__(self, name: object) -> bool: ...

class ValuePublisher(Protocol):
    def publish(
        self,
        name: str,
        payload: ValuePayload,
        *,
        kind: ValueKind = "level",
        env_ids: Sequence[int] | None = None,
    ) -> None: ...
    def clear(self, name: str) -> None: ...

class StepValues(Mapping[str, ValuePayload]):
    # transitional immutable payload snapshot; every read returns an isolated copy
    def snapshot(self) -> Mapping[str, ValuePayload]: ...

class ValueSnapshot(Mapping[str, ValueEnvelope]):
    # immutable envelope snapshot; every read returns an isolated copy
    def events(self) -> tuple[ValueEnvelope, ...]: ...
    def payloads(self) -> Mapping[str, ValuePayload]: ...

class ValueStore:
    name = "values"

    def __init__(self, num_envs: int, device: str | torch.device): ...
    def begin_tick(self, tick: int) -> None: ...
    def end_tick(self) -> None: ...
    def publisher(self, owner: str) -> ValuePublisher: ...
    def publish(
        self,
        owner: str,
        name: str,
        payload: ValuePayload,
        *,
        kind: ValueKind = "level",
        env_ids: Sequence[int] | None = None,
    ) -> None: ...
    def emit(
        self,
        owner: str,
        name: str,
        payload: ValuePayload,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> None: ...
    def latest(self, name: str) -> ValueEnvelope | None: ...
    def get(self, name: str) -> ValuePayload | None: ...
    def snapshot(self) -> StepValues: ...
    def snapshot_envelopes(self) -> ValueSnapshot: ...
    def events(self) -> tuple[ValueEnvelope, ...]: ...
    def subscribe(
        self,
        callback: Callable[[str, ValuePayload | None], None],
        *,
        names: frozenset[str] | None = None,
    ) -> Callable[[], None]: ...
    def subscribe_envelopes(
        self,
        callback: Callable[[str, ValueEnvelope | None], None],
        *,
        names: frozenset[str] | None = None,
    ) -> Callable[[], None]: ...
    def clear(self, owner: str, name: str | None = None) -> None: ...
```

`ValueView` is read-only.  `ValuePublisher` is write-only and bound to one
owner; it exposes no `get` or `snapshot` method.  The store satisfies
`ValueView`, and `publisher(owner)` returns the bound write-only face.  One
store is behind every publisher, the sampler view and the step snapshot.
The concrete bound publisher returned by `publisher(owner)` also exposes
`emit(name, payload, *, env_ids=None)` as a shorthand for
`publish(..., kind="event")`.  `StepValues` is the transitional immutable
payload snapshot; `ValueSnapshot`
is the immutable envelope snapshot.  Both support mapping reads only and never
alias live store state.  `get`/`snapshot` remain the payload read face while
consumers migrate; `latest`/`snapshot_envelopes`/`events` are the envelope
read face.  The payload surface is transitional and has no alias after the
migration.

## Typed envelopes and the event channel

Every publish creates one frozen `ValueEnvelope` with a frozen
`ValueMetadata`.  Metadata is derived by the store and is not accepted from a
publisher:

- `owner` is the publishing owner;
- `kind` is `"level"` (persists across ticks) or `"event"` (lives for the
  current tick only);
- `tick` is the current `begin_tick` tick (0 before the first tick);
- `sequence` increments by one on every successful publication and every clear
  notification, giving deterministic ordering;
- `env_ids` is `None` (whole vector) or a sorted, duplicate-free, in-range
  `tuple[int, ...]` selection; tensor payloads remain full-vector;
- `content` is `"tensor"` or `"json"` and must match the payload.

An envelope validates its name, metadata fields, `content`/payload match and
the payload boundary (dense tensor or JSON-safe tree) at construction.  The
store additionally validates the tensor's leading `num_envs` dimension and
device.  Envelopes are copied on construction, on store publication and on
every read, so a retained envelope never aliases live state.

`begin_tick(tick)` starts one policy tick and silently evicts the previous
tick's events (already delivered synchronously, so there is no duplicate clear
notification).  `end_tick()` evicts the current tick's events.  Level values
are untouched.  Events are not a queue: there is no history, drain, async
delivery, wildcard matching or event bus, and one current envelope per name
wins (last emit wins).

`ValueOwnershipError` (a `ValueError`) reports an ownership conflict and names
the value, the requesting owner and the claiming owner.

## Transport

A name is any non-empty `str`; there is no registry and no reserved vocabulary.
A value is exactly one of:

- a dense (strided) `torch.Tensor` whose leading dimension is `num_envs` and
  whose device is the store device.  Dtypes and trailing shapes are arbitrary
  (`bool`, integer, float, `(N,)`, `(N, k)`, ...);
- a JSON-safe tree (scalars, lists, string-keyed mappings) validated by the
  shared JSON boundary.  Floats must be finite and tuples normalize to lists.

Arbitrary Python objects, numpy arrays, non-string mapping keys, sparse tensors
and non-finite floats are refused at the boundary with an error naming the
field and the offending value.  Core transports values; it never performs
Python-object pickling or arbitrary object transport.

Values are copied on the way in and on every read.  Tensor values are detached
clones; JSON values are deep copies.  A caller cannot mutate the store through
a published or read value, and a retained `StepValues` cannot observe later
store mutations.

A missing name is absent: `get` returns `None`, `__contains__` is `False` and
`snapshot` omits it.  It is never a silent zero or default value.

The store is instance-owned and single-threaded.  Publish, read, clear and
snapshot all run on the owning thread (the engine thread in a live run).

## Ownership

Writers are first-writer-wins.  The first owner to publish a name claims it for
the life of the store.  A different owner cannot publish or clear that name and
receives `ValueOwnershipError`; a refused publish does not claim the name.
`clear(owner, name)` removes the value but retains the claim, so only the
claiming owner can publish the name again.  `clear(owner)` removes every value
currently owned by that owner and leaves other owners' values and all claims
unchanged.  Clear never releases a claim.  No operation transfers a live claim
to a different owner.

## Subscriptions

`subscribe(callback, *, names=None)` registers one synchronous value-change
callback and returns an idempotent unsubscribe callable.  Subscriptions are
run-scoped and instance-owned: they live on one store and are not module
globals.

- `names=None` delivers every name; otherwise only the exact listed names are
  delivered.  The filter is a `frozenset[str]` of non-empty names with no
  wildcard, pattern or DSL syntax.
- Callbacks run in registration order.  Unsubscribing removes that one
  subscription and is safe to call more than once.
- A successful `publish` notifies matching callbacks with `(name, value)`
  after the value is stored.  A `clear` that actually removes a value notifies
  once per removed value with `(name, None)`; clearing an absent name is
  silent.  `clear(owner)` notifies once for each value it removed.
- There is no notification for a refused publish, a read, a `snapshot` or a
  `clear` that removed nothing.
- Callbacks receive isolated copies with the same semantics as `get` and
  `snapshot`; mutating a delivered value cannot change the store or another
  callback's copy.
- A callback exception propagates out of the `publish`/`clear` that fired it;
  the store mutation has already happened.  For `clear(owner)` every owned value
  is removed before notification starts, so a raising callback stops the
  remaining notifications but leaves the removal complete.  Callbacks must stay
  small and non-throwing.
- A callback must not mutate the store.  A re-entrant `publish` or `clear`
  from a callback raises a teaching `RuntimeError` (store mutation during
  notification) instead of recursing or deadlocking.
- Subscribing and notifying are single-threaded on the owning thread, like
  every other store operation.

`StepValues` stays immutable and is not subscribable; `publisher(owner)` is
write-only and exposes no `subscribe`.  Only the store itself owns
subscriptions.

## One store per run

`build_live` creates exactly one `ValueStore(num_envs, device)` per live run,
before any component and before `_build_bridge_and_wiring`:

- the store is owned by the sync runner as `Run.runner.values`;
- `sampler.bind_values(values)` runs once at the live-instance construction
  seam, before any runner exists;
- the observation component publishes the explicitly selected observations each
  tick through `values.publisher("observation")`;
- output components read the store and never expose it again as a second
  provider.

Direct `ComponentRunner` construction may pass `values=None`; it then creates
its own store for the backend's `num_envs`.  A `Run` constructs exactly one
runner kind, so there is no later runner selection that could rebind the
store.

## Selected observation publication

`observations.values` selects canonical, small state observation keys; camera
and depth keys are rejected when the observation registry is built.  Each tick,
before the collect output component appends its record, the observation
component publishes the selected values under `obs/<key>` with owner
`"observation"`; a selected key that has no current value is cleared.  These
names are ordinary managed values visible to a sampler's `ValueView` and to
output components.  Cameras and depth are never published.

## Publication timing

Per tick the component order is: `before_step` action -> engine substeps ->
`after_step` `action:command` (`sampler.update`) -> observation ->
`condition` -> output components.

A value published after tick `t`'s physics and observation snapshot is first
seen by the sampler's next **polling** read in `update(t+1)`.  The command
returned by that update is published as `action/command` for tick `t+1` and is
first written to the backend by the `before_step` action of `t+2`: the polling
in-episode closed loop has two policy-tick latency from the observed view to
the acting command.  Publishing more than once per tick is allowed; last publish
by the same owner wins.  Producers must namespace names
(`<producer>/<value>`); the transport has no registry.

A **subscription** callback runs synchronously inside that publish, still in
the publisher's hook.  A control consumer can mutate its live command buffer in
place, but `action/command` publishes an isolated copy when it runs; a mutation
after that publish is first carried by the next tick's `update`, while a
publisher ordered before `action:command` is carried by the current tick's
publish.  This holds only when the callback updates the same buffer the runner
holds for tick `t` (the tensor returned by the current `update`, normally
`self.cmd`) and that `update` returns the owned buffer rather than a copy.
Reassigning a fresh tensor in the callback does not propagate to the runner; the
new value then waits for the next `update` return and the polling path's
two-tick latency.

## External component namespace

Components registered by an external pack receive one
`ComponentValueScope` bound to the run's single `ValueStore`.  The scope is the
only sanctioned write face: `publish`, `emit` and `clear` accept a local
slash-separated lowercase snake path and internally prefix it with
`component/<component-name>/`.  Local names may not claim the core `action`,
`obs`, `runtime` or `condition` roots.  The scope exposes no read face; reads
stay on `RunnerContext.value_store`.

Namespacing is a correctness fence against accidental collision for trusted
in-process code, not a security boundary.  `ValueStore` name grammar, ownership
and copy semantics are unchanged.

## Out of scope

- automatic value-to-command or value-to-observation mapping;
- phase/task/event vocabulary beyond `kind`, typed value schemas or value
  registries;
- per-env vectorized triggers;
- an event bus, asynchronous delivery, delivery history, persisted
  subscriptions or wildcard/pattern name matching.
