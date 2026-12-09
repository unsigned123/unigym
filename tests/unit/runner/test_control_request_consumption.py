"""Runner consumption of typed component control requests at safe points."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from unigym.components import (
    ControlAuthorizationError,
    ControlRequestError,
    RESET_DUE_VALUE,
    RunnerContext,
)
from unigym.components.base import ComponentPhase
from unigym.components.output import TERMINATION_DUE_VALUE
from unigym.components.reset import ResetComponent
from unigym.runner.sync import ComponentRunner

from tests._support.fakes.backend_contract import FakeSceneBackend


class _Requester:
    """A real component that issues one typed request per tick."""

    def __init__(
        self,
        name: str,
        *,
        kind: str,
        env_ids: tuple[int, ...] = (),
        reason: str | None = None,
        phase: ComponentPhase = "after_step",
        priority: int = 0,
    ) -> None:
        self.name = name
        self.phase = phase
        self.priority = priority
        self.requires: tuple[str, ...] = ()
        self._kind = kind
        self._env_ids = env_ids
        self._reason = reason
        self.may_request_terminal = kind == "terminal"
        self.may_request_reset = kind == "reset"
        self.may_request_stop = kind == "stop"

    def on_tick(self, ctx: RunnerContext) -> None:
        if self._kind == "terminal":
            ctx.control_requests.request_terminal(self._env_ids, reason=self._reason)
        elif self._kind == "reset":
            ctx.control_requests.request_reset(self._env_ids, reason=self._reason)
        else:
            ctx.control_requests.request_stop(reason=self._reason)

    def after_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


class _DueRecorder:
    """An after_step observer that records the current due fact payloads."""

    def __init__(self, log: list[tuple[str, object]], *, priority: int = 0) -> None:
        self.name = "output:probe"
        self.phase: ComponentPhase = "after_step"
        self.priority = priority
        self.requires: tuple[str, ...] = ()
        self._log = log

    def on_tick(self, ctx: RunnerContext) -> None:
        for name in (TERMINATION_DUE_VALUE, RESET_DUE_VALUE):
            envelope = ctx.value_store.latest(name)
            self._log.append((name, None if envelope is None else envelope.payload))

    def after_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


class _RawEmitter:
    """A component that bypasses the facade with a raw value-store event."""

    def __init__(
        self,
        name: str,
        *,
        event_name: str,
        payload: object,
        capabilities: tuple[str, ...] = (),
        env_ids: Sequence[int] | None = None,
    ) -> None:
        self.name = name
        self.phase: ComponentPhase = "after_step"
        self.priority = 0
        self.requires: tuple[str, ...] = ()
        self.may_request_terminal = "terminal" in capabilities
        self.may_request_reset = "reset" in capabilities
        self.may_request_stop = "stop" in capabilities
        self._event_name = event_name
        self._payload = payload
        self._env_ids = env_ids

    def on_tick(self, ctx: RunnerContext) -> None:
        ctx.value_store.emit(self.name, self._event_name, self._payload, env_ids=self._env_ids)

    def after_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


def _terminal_payload(requester: str, *, reason: str | None = None) -> dict[str, object]:
    return {
        "kind": "terminal",
        "requester": requester,
        "tick": 0,
        "env_ids": [0],
        "reason": reason,
    }


def _payload(name: str, log: list[tuple[str, object]]) -> Mapping[str, object] | None:
    for event_name, payload in reversed(log):
        if event_name == name and isinstance(payload, Mapping):
            return payload
    return None


def test_before_step_request_is_drained_before_the_first_output_component() -> None:
    """A before-step terminal request is visible to the first after-step output."""
    backend = FakeSceneBackend(num_envs=2)
    log: list[tuple[str, object]] = []
    runner = ComponentRunner(
        backend,
        [
            _Requester("cond", kind="terminal", env_ids=(1,), phase="before_step"),
            _DueRecorder(log),
            ResetComponent(),
        ],
        total_steps=1,
    )

    result = runner.tick()

    assert result.reset_env_ids == (1,)
    assert _payload(TERMINATION_DUE_VALUE, log) == {"env_ids": [1], "tick": 0}
    assert _payload(RESET_DUE_VALUE, log) == {"env_ids": [1], "tick": 0}


def test_after_step_request_is_drained_before_a_later_output() -> None:
    """A request-capable after-step component runs before the output that sees it."""
    backend = FakeSceneBackend(num_envs=1)
    log: list[tuple[str, object]] = []
    runner = ComponentRunner(
        backend,
        [
            _Requester("cond", kind="reset", env_ids=(0,), priority=10),
            _DueRecorder(log),
            ResetComponent(),
        ],
        total_steps=1,
    )

    result = runner.tick()

    assert result.reset_env_ids == (0,)
    assert _payload(TERMINATION_DUE_VALUE, log) is None
    assert _payload(RESET_DUE_VALUE, log) == {"env_ids": [0], "tick": 0}


def test_terminal_and_reset_requests_union_but_termination_fact_stays_terminal_only() -> None:
    """A terminal and a reset-only request merge into one due selection."""
    backend = FakeSceneBackend(num_envs=3)
    log: list[tuple[str, object]] = []
    runner = ComponentRunner(
        backend,
        [
            _Requester("terminal", kind="terminal", env_ids=(2,), priority=20),
            _Requester("reset-req", kind="reset", env_ids=(0,), priority=10),
            _DueRecorder(log),
            ResetComponent(),
        ],
        total_steps=1,
    )

    result = runner.tick()

    assert result.reset_env_ids == (0, 2)
    assert _payload(TERMINATION_DUE_VALUE, log) == {"env_ids": [2], "tick": 0}
    assert _payload(RESET_DUE_VALUE, log) == {"env_ids": [0, 2], "tick": 0}


def test_stop_request_completes_the_tick_and_sets_stopped() -> None:
    """A stop request does not skip the tick's reset; it reports stopped."""
    backend = FakeSceneBackend(num_envs=1)
    runner = ComponentRunner(
        backend,
        [
            _Requester("stopper", kind="stop", priority=10),
            _Requester("terminal", kind="terminal", env_ids=(0,), priority=5),
            ResetComponent(),
        ],
        total_steps=5,
    )

    result = runner.tick()

    assert result.stopped is True
    assert result.reset_env_ids == (0,)
    assert runner.ticks_done == 1
    runner.run()
    assert runner.ticks_done == 1


def test_auto_reset_false_reports_the_due_selection_without_resetting() -> None:
    """The caller-owned reset decision leaves the backend untouched."""
    backend = FakeSceneBackend(num_envs=1)
    runner = ComponentRunner(
        backend,
        [
            _Requester("terminal", kind="terminal", env_ids=(0,)),
            ResetComponent(),
        ],
        total_steps=1,
        auto_reset=False,
    )

    result = runner.tick()

    assert result.reset_env_ids == (0,)
    assert backend.contact_cache_epoch == 1


def test_unregistered_raw_requester_is_rejected() -> None:
    """A name that parses to an unregistered component is a hard error."""
    backend = FakeSceneBackend(num_envs=1)
    raw = _RawEmitter(
        "rogue",
        event_name="runtime/control/terminal/ghost",
        payload=_terminal_payload("ghost"),
        env_ids=(0,),
    )
    runner = ComponentRunner(backend, [raw], total_steps=1)

    with pytest.raises(ControlAuthorizationError, match="ghost"):
        runner.tick()


@pytest.mark.parametrize(
    ("event_name", "payload", "match"),
    [
        (
            "runtime/control/terminal/rogue",
            {"kind": "reset", "requester": "rogue", "tick": 0, "env_ids": [0], "reason": None},
            "kind",
        ),
        (
            "runtime/control/terminal/rogue",
            {"kind": "terminal", "requester": "rogue", "tick": 9, "env_ids": [0], "reason": None},
            "tick",
        ),
        (
            "runtime/control/terminal/rogue",
            {"kind": "terminal", "requester": "rogue", "tick": 0, "env_ids": [], "reason": None},
            "at least one",
        ),
        (
            "runtime/control/artifact/rogue",
            {"kind": "artifact", "requester": "rogue", "tick": 0},
            "unknown kind",
        ),
    ],
)
def test_malformed_raw_request_is_rejected(event_name: str, payload: object, match: str) -> None:
    """Malformed kind/tick/selection/kind-name bypasses fail loudly."""
    backend = FakeSceneBackend(num_envs=1)
    raw = _RawEmitter(
        "rogue", event_name=event_name, payload=payload, capabilities=("terminal",), env_ids=(0,)
    )
    runner = ComponentRunner(backend, [raw], total_steps=1)

    with pytest.raises(ControlRequestError, match=match):
        runner.tick()


def test_registered_component_bypass_with_capability_is_merged() -> None:
    """A trusted raw event from a capable component is consumed, not ignored."""
    backend = FakeSceneBackend(num_envs=1)
    raw = _RawEmitter(
        "rogue",
        event_name="runtime/control/terminal/rogue",
        payload=_terminal_payload("rogue", reason="x"),
        capabilities=("terminal",),
        env_ids=(0,),
    )
    runner = ComponentRunner(backend, [raw, ResetComponent()], total_steps=1)

    result = runner.tick()

    assert result.reset_env_ids == (0,)


def test_registered_component_bypass_without_capability_is_rejected() -> None:
    """The runner authorization check is authoritative even on a raw bypass."""
    backend = FakeSceneBackend(num_envs=1)
    raw = _RawEmitter(
        "rogue",
        event_name="runtime/control/terminal/rogue",
        payload=_terminal_payload("rogue"),
        env_ids=(0,),
    )
    runner = ComponentRunner(backend, [raw], total_steps=1)

    with pytest.raises(ControlAuthorizationError, match="'terminal'"):
        runner.tick()
