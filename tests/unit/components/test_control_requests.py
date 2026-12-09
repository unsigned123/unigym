"""Typed control-request channel: names, payloads, authorization and window."""

from __future__ import annotations

import pytest

from unigym.components import (
    BoundControlRequestChannel,
    ControlAuthorizationError,
    ControlRequestDispatcher,
    ControlRequestError,
    ComponentOrderError,
    control_request_name,
    request_capabilities,
    validate_request_output_order,
)
from unigym.values import ValueStore


def _store(num_envs: int = 3) -> ValueStore:
    return ValueStore(num_envs=num_envs, device="cpu")


def test_terminal_request_emits_the_reserved_tick_scoped_event() -> None:
    """A terminal request is one event with normalized ids and matching metadata."""
    store = _store()
    store.begin_tick(5)
    channel = BoundControlRequestChannel(store, "condition", frozenset({"terminal"}))

    channel.request_terminal((2, 0), reason="fell")

    envelope = store.latest("runtime/control/terminal/condition")
    assert envelope is not None
    assert envelope.metadata.owner == "condition"
    assert envelope.metadata.kind == "event"
    assert envelope.metadata.tick == 5
    assert envelope.metadata.env_ids == (0, 2)
    assert envelope.payload == {
        "kind": "terminal",
        "requester": "condition",
        "tick": 5,
        "env_ids": [0, 2],
        "reason": "fell",
    }


def test_reset_and_stop_requests_use_their_kinds_and_selections() -> None:
    """Reset carries env ids; stop carries none and no env_ids key."""
    store = _store()
    store.begin_tick(1)
    channel = BoundControlRequestChannel(store, "pack.reward", frozenset({"reset", "stop"}))

    channel.request_reset((1,))
    channel.request_stop(reason="done")

    reset = store.latest("runtime/control/reset/pack.reward")
    stop = store.latest("runtime/control/stop/pack.reward")
    assert reset is not None and reset.metadata.env_ids == (1,)
    assert reset.payload == {
        "kind": "reset",
        "requester": "pack.reward",
        "tick": 1,
        "env_ids": [1],
        "reason": None,
    }
    assert stop is not None and stop.metadata.env_ids is None
    assert stop.payload == {
        "kind": "stop",
        "requester": "pack.reward",
        "tick": 1,
        "reason": "done",
    }


@pytest.mark.parametrize(
    ("method", "args"),
    [
        ("request_terminal", ((0,),)),
        ("request_reset", ((0,),)),
        ("request_stop", ()),
    ],
)
def test_unauthorized_kind_fails_before_publishing(method: str, args: tuple[object, ...]) -> None:
    """A capability is checked before any event is published."""
    store = _store()
    store.begin_tick(0)
    channel = BoundControlRequestChannel(store, "pack.reward", frozenset())

    with pytest.raises(ControlAuthorizationError, match="pack.reward"):
        getattr(channel, method)(*args)

    assert store.events() == ()


@pytest.mark.parametrize(
    "env_ids",
    [(), (0, 0), (3,), (-1,), (0, True), "0"],
)
def test_terminal_and_reset_reject_invalid_env_selections(env_ids: object) -> None:
    """The selection is non-empty, duplicate-free and in range."""
    store = _store()
    store.begin_tick(0)
    channel = BoundControlRequestChannel(store, "condition", frozenset({"terminal"}))

    with pytest.raises(ControlRequestError, match="env"):
        channel.request_terminal(env_ids)


@pytest.mark.parametrize("reason", ["", 1, True])
def test_a_present_reason_must_be_a_non_empty_string(reason: object) -> None:
    """Reason is optional diagnostic text, never an empty or non-string value."""
    store = _store()
    store.begin_tick(0)
    channel = BoundControlRequestChannel(store, "condition", frozenset({"terminal"}))

    with pytest.raises(ControlRequestError, match="reason"):
        channel.request_terminal((0,), reason=reason)


def test_dispatcher_is_a_closed_window_outside_a_bound_hook() -> None:
    """Before binding and after unbinding every request is a teaching error."""
    store = _store()
    store.begin_tick(0)
    channel = BoundControlRequestChannel(store, "condition", frozenset({"terminal"}))
    dispatcher = ControlRequestDispatcher({"condition": channel})

    with pytest.raises(ControlRequestError, match="before_step or after_step"):
        dispatcher.request_terminal((0,))

    dispatcher.bind("condition")
    dispatcher.request_terminal((0,))
    assert "runtime/control/terminal/condition" in store

    dispatcher.unbind()
    with pytest.raises(ControlRequestError, match="before_step or after_step"):
        dispatcher.request_terminal((0,))


def test_dispatcher_authorization_uses_the_bound_component_channel() -> None:
    """The dispatcher delegates capability checks to the bound channel."""
    store = _store()
    store.begin_tick(0)
    channel = BoundControlRequestChannel(store, "condition", frozenset({"terminal"}))
    dispatcher = ControlRequestDispatcher({"condition": channel})
    dispatcher.bind("condition")

    with pytest.raises(ControlAuthorizationError, match="'reset'"):
        dispatcher.request_reset((0,))


def test_capability_builder_rejects_non_bool_values() -> None:
    """Request capabilities are explicit booleans, not integers."""
    assert request_capabilities(terminal=True, reset=False) == frozenset({"terminal"})
    with pytest.raises(TypeError, match="terminal"):
        request_capabilities(terminal=1)


def test_control_request_name_is_pack_path_free() -> None:
    """Reserved names embed exactly the kind and component name."""
    assert control_request_name("terminal", "condition") == ("runtime/control/terminal/condition")
    with pytest.raises(ControlRequestError, match="component"):
        control_request_name("terminal", "pack/reward")


class _OrderComponent:
    def __init__(self, name: str, priority: int, *, requests: bool = False) -> None:
        self.name = name
        self.phase = "after_step"
        self.priority = priority
        self.requires: tuple[str, ...] = ()
        self.may_request_terminal = requests

    def on_tick(self, ctx):
        return None

    def after_reset(self, ctx):
        return None

    def on_close(self, ctx):
        return None


def test_request_capable_after_step_component_must_precede_outputs() -> None:
    """A requester ordered after the first output is a build-order error."""
    requester = _OrderComponent("late", 0, requests=True)
    output = _OrderComponent("output:collect", 100)

    with pytest.raises(ComponentOrderError, match="late"):
        validate_request_output_order([output, requester], [output])


def test_request_capable_component_before_outputs_is_valid() -> None:
    """The documented requester-before-output order passes validation."""
    requester = _OrderComponent("condition", 500, requests=True)
    output = _OrderComponent("output:collect", 0)

    validate_request_output_order([requester, output], [output])
