"""Typed, tick-scoped control requests over the run value store.

Authorized components may request ``terminal``, ``reset`` or ``stop`` through a
:class:`ControlRequestChannel` backed by reserved ``runtime/control/...``
events.  The runner consumes requests only at documented safe points and keeps
the final lifecycle decision.  Requests are not a queue: they are one-tick
events, and one request per kind per component per tick is the contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, TypeAlias, TypedDict, cast, runtime_checkable

from unigym._typing import JsonValue
from unigym.components.base import Component, ComponentRegistry
from unigym.components.errors import ComponentOrderError
from unigym.values import ValueStore

__all__ = [
    "CONTROL_REQUEST_PREFIX",
    "ControlAuthorizationError",
    "ControlRequestChannel",
    "ControlRequestDispatcher",
    "ControlRequestError",
    "ControlRequestKind",
    "BoundControlRequestChannel",
    "ResetRequest",
    "StopRequest",
    "TerminalRequest",
    "control_request_name",
    "request_capabilities",
    "validate_request_output_order",
]

#: The reserved value-name prefix for control request events.
CONTROL_REQUEST_PREFIX = "runtime/control/"

#: The closed set of control request kinds.
ControlRequestKind: TypeAlias = Literal["terminal", "reset", "stop"]

_CONTROL_REQUEST_KINDS: frozenset[str] = frozenset({"terminal", "reset", "stop"})


class ControlRequestError(ValueError):
    """A control request is malformed or issued outside its safe window."""


class ControlAuthorizationError(ControlRequestError):
    """A component requested a control kind it is not authorized to request."""


class TerminalRequest(TypedDict):
    """One terminal outcome request for a non-empty env selection."""

    kind: Literal["terminal"]
    requester: str
    tick: int
    env_ids: list[int]
    reason: str | None


class ResetRequest(TypedDict):
    """One reset-only request for a non-empty env selection."""

    kind: Literal["reset"]
    requester: str
    tick: int
    env_ids: list[int]
    reason: str | None


class StopRequest(TypedDict):
    """One whole-run stop request with no env selection."""

    kind: Literal["stop"]
    requester: str
    tick: int
    reason: str | None


def control_request_name(kind: ControlRequestKind, component: str) -> str:
    """Return the reserved event name for one component's request kind."""
    if kind not in _CONTROL_REQUEST_KINDS:
        raise ControlRequestError(
            f"control request kind must be one of {sorted(_CONTROL_REQUEST_KINDS)}, "
            f"got {kind!r}"
        )
    if not isinstance(component, str) or not component or "/" in component:
        raise ControlRequestError(
            f"control request component must be a non-empty path-free name, got {component!r}"
        )
    return f"{CONTROL_REQUEST_PREFIX}{kind}/{component}"


def request_capabilities(
    *,
    terminal: bool = False,
    reset: bool = False,
    stop: bool = False,
) -> frozenset[ControlRequestKind]:
    """Build a capability set from three explicit booleans."""
    for value, name in ((terminal, "terminal"), (reset, "reset"), (stop, "stop")):
        if not isinstance(value, bool):
            raise TypeError(f"control request capability {name!r} must be a bool, got {value!r}")
    capabilities: set[ControlRequestKind] = set()
    if terminal:
        capabilities.add("terminal")
    if reset:
        capabilities.add("reset")
    if stop:
        capabilities.add("stop")
    return frozenset(capabilities)


def _require_reason(reason: object) -> str | None:
    if reason is None:
        return None
    if not isinstance(reason, str) or not reason:
        raise ControlRequestError(
            f"control request reason must be a non-empty str or None, got {reason!r}"
        )
    return reason


def _normalize_env_ids(env_ids: object, *, num_envs: int) -> tuple[int, ...]:
    if isinstance(env_ids, (str, bytes)) or not isinstance(env_ids, Sequence):
        raise ControlRequestError(
            "control request env_ids must be a non-empty sequence of ints, got "
            f"{type(env_ids).__name__}"
        )
    seen: set[int] = set()
    normalized: list[int] = []
    for env_id in env_ids:
        if isinstance(env_id, bool) or not isinstance(env_id, int):
            raise ControlRequestError(f"control request env id must be an int, got {env_id!r}")
        if env_id < 0 or env_id >= num_envs:
            raise ControlRequestError(
                f"control request env id {env_id} is outside [0, num_envs={num_envs})"
            )
        if env_id in seen:
            raise ControlRequestError(
                f"control request env ids must be duplicate-free, got {tuple(env_ids)!r}"
            )
        seen.add(env_id)
        normalized.append(env_id)
    if not normalized:
        raise ControlRequestError("control request env_ids must name at least one env")
    return tuple(sorted(normalized))


@runtime_checkable
class ControlRequestChannel(Protocol):
    """One component's typed request face; bound consistently at build/runtime."""

    @property
    def component(self) -> str:
        """The component name that owns the requested events."""
        ...

    @property
    def capabilities(self) -> frozenset[ControlRequestKind]:
        """The request kinds this component may issue."""
        ...

    def request_terminal(self, env_ids: Sequence[int], *, reason: str | None = None) -> None:
        """Request a terminal outcome for the selected envs."""
        ...

    def request_reset(self, env_ids: Sequence[int], *, reason: str | None = None) -> None:
        """Request a reset-only episode boundary for the selected envs."""
        ...

    def request_stop(self, *, reason: str | None = None) -> None:
        """Request that the run stop after the current tick."""
        ...


class BoundControlRequestChannel:
    """Concrete channel bound to one store, component name and capability set."""

    def __init__(
        self,
        store: ValueStore,
        component: str,
        capabilities: frozenset[ControlRequestKind],
    ) -> None:
        if not isinstance(store, ValueStore):
            raise TypeError(
                "control request channel store must be a ValueStore, got " f"{type(store).__name__}"
            )
        if not isinstance(component, str) or not component or "/" in component:
            raise ControlRequestError(
                "control request channel component must be a non-empty path-free name, "
                f"got {component!r}"
            )
        for kind in capabilities:
            if kind not in _CONTROL_REQUEST_KINDS:
                raise ControlRequestError(
                    f"control request capability {kind!r} is not one of "
                    f"{sorted(_CONTROL_REQUEST_KINDS)}"
                )
        self._store = store
        self._component = component
        self._capabilities = capabilities

    @property
    def component(self) -> str:
        """The bound component name."""
        return self._component

    @property
    def capabilities(self) -> frozenset[ControlRequestKind]:
        """The bound capability set."""
        return self._capabilities

    def request_terminal(self, env_ids: Sequence[int], *, reason: str | None = None) -> None:
        """Emit one terminal request event for the selected envs."""
        self._request_with_env_ids("terminal", env_ids, reason)

    def request_reset(self, env_ids: Sequence[int], *, reason: str | None = None) -> None:
        """Emit one reset-only request event for the selected envs."""
        self._request_with_env_ids("reset", env_ids, reason)

    def request_stop(self, *, reason: str | None = None) -> None:
        """Emit one whole-run stop request event."""
        if "stop" not in self._capabilities:
            raise ControlAuthorizationError(
                f"component {self._component!r} is not authorized to request 'stop'; "
                f"capabilities are {sorted(self._capabilities)}"
            )
        checked_reason = _require_reason(reason)
        name = control_request_name("stop", self._component)
        payload: JsonValue = {
            "kind": "stop",
            "requester": self._component,
            "tick": int(self._store.tick),
            "reason": checked_reason,
        }
        # The store validates the payload as JSON at its publish boundary.
        self._store.emit(self._component, name, payload, env_ids=None)

    def _request_with_env_ids(
        self,
        kind: Literal["terminal", "reset"],
        env_ids: Sequence[int],
        reason: str | None,
    ) -> None:
        if kind not in self._capabilities:
            raise ControlAuthorizationError(
                f"component {self._component!r} is not authorized to request {kind!r}; "
                f"capabilities are {sorted(self._capabilities)}"
            )
        checked_reason = _require_reason(reason)
        ids = _normalize_env_ids(env_ids, num_envs=self._store.num_envs)
        name = control_request_name(kind, self._component)
        payload = {
            "kind": kind,
            "requester": self._component,
            "tick": int(self._store.tick),
            "env_ids": [env_id for env_id in ids],
            "reason": checked_reason,
        }
        self._store.emit(self._component, name, cast(JsonValue, payload), env_ids=ids)


class ControlRequestDispatcher:
    """Runner-owned facade that delegates to the component bound for one hook.

    Outside ``before_step``/``after_step`` hooks the window is closed and every
    ``request_*`` call fails before publishing.  The runner binds exactly one
    component channel for the duration of a hook and always unbinds it.
    """

    def __init__(self, channels: Mapping[str, ControlRequestChannel]) -> None:
        self._channels = dict(channels)
        self._active: ControlRequestChannel | None = None

    @property
    def component(self) -> str:
        """The currently bound component name, or an empty string when closed."""
        return "" if self._active is None else self._active.component

    @property
    def capabilities(self) -> frozenset[ControlRequestKind]:
        """The currently bound component's capabilities (empty when closed)."""
        return frozenset() if self._active is None else self._active.capabilities

    def bind(self, component: str) -> None:
        """Bind the dispatcher to one component's channel."""
        channel = self._channels.get(component)
        if channel is None:
            raise ControlRequestError(
                f"no control request channel is registered for component {component!r}; "
                f"registered components are {sorted(self._channels)}"
            )
        self._active = channel

    def unbind(self) -> None:
        """Close the request window."""
        self._active = None

    def request_terminal(self, env_ids: Sequence[int], *, reason: str | None = None) -> None:
        """Delegate a terminal request to the bound component channel."""
        self._require_active().request_terminal(env_ids, reason=reason)

    def request_reset(self, env_ids: Sequence[int], *, reason: str | None = None) -> None:
        """Delegate a reset request to the bound component channel."""
        self._require_active().request_reset(env_ids, reason=reason)

    def request_stop(self, *, reason: str | None = None) -> None:
        """Delegate a stop request to the bound component channel."""
        self._require_active().request_stop(reason=reason)

    def _require_active(self) -> ControlRequestChannel:
        if self._active is None:
            raise ControlRequestError(
                "control requests are only valid during before_step or after_step"
            )
        return self._active


def validate_request_output_order(
    components: Sequence[Component],
    outputs: Sequence[Component],
) -> None:
    """Require every after-step requester to precede the first output component."""
    registry = ComponentRegistry(components)
    output_ids = {id(output) for output in outputs}
    seen_output = False
    for component in registry.phase("after_step"):
        if id(component) in output_ids:
            seen_output = True
            continue
        if not seen_output:
            continue
        if bool(getattr(component, "may_request_terminal", False)) or bool(
            getattr(component, "may_request_reset", False)
        ):
            raise ComponentOrderError(
                f"request-capable after-step component {component.name!r} is ordered "
                "after an output component; every terminal/reset requester must run "
                "before the first output in the same phase"
            )
