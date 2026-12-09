"""ComponentRunner: the phase-ordered policy loop over one neutral Backend.

Per policy tick the runner executes::

    value_store.begin_tick(t)
    before_step components (descending priority, registration tie order)
    [before_substep -> backend.step(1)] * decimation
    after_step components (descending priority, registration tie order)
    merge component due requests -> emit runtime/reset_due
    [auto reset: before_reset -> ResetComponent backend.on_reset -> on_reset -> clear]
    value_store.end_tick()

Every hook receives one :class:`~unigym.components.base.RunnerContext` with
exactly the engine owner, value store, policy tick, selected env ids, the
registered component count and an optional debug trace.  The runner owns the
backend lifecycle: it calls ``step``, ``on_reset`` and ``close`` and no
component may do so.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import torch

from unigym.backend_contract import Backend
from unigym.components.action_write import (
    ActionTrace,
    ActionWriteHook,
    ActionWritePolicy,
    ActionWriteRecorder,
    ActionWriter,
    BoundActionWriter,
)
from unigym.components.base import (
    RESET_DUE_VALUE,
    BeforeReset,
    Component,
    ComponentHook,
    ComponentRegistry,
    ComponentTrace,
    RunnerContext,
    SubstepControl,
    TerminateNotice,
    TerminateObserver,
)
from unigym.components.control import (
    CONTROL_REQUEST_PREFIX,
    BoundControlRequestChannel,
    ControlAuthorizationError,
    ControlRequestDispatcher,
    ControlRequestError,
    ControlRequestKind,
    request_capabilities,
)
from unigym.components.output import TERMINATION_DUE_VALUE
from unigym.core.episode_termination import Termination
from unigym.runner.base import ComponentStepResult
from unigym.values import ValueStore

if TYPE_CHECKING:
    from unigym.core.identity import RunIdentity

_RESET_DUE_OWNER = "runner"


def _parse_control_request_name(name: str) -> tuple[ControlRequestKind, str]:
    """Parse one reserved request name into ``(kind, requester)``."""
    remainder = name[len(CONTROL_REQUEST_PREFIX) :]
    kind, separator, requester = remainder.partition("/")
    if not separator or not requester or "/" in requester:
        raise ControlRequestError(
            f"control request event {name!r} must be "
            f"{CONTROL_REQUEST_PREFIX}<terminal|reset|stop>/<component>"
        )
    if kind not in ("terminal", "reset", "stop"):
        raise ControlRequestError(
            f"control request event {name!r} has unknown kind {kind!r}; expected "
            "terminal, reset or stop"
        )
    return kind, requester


def _component_request_capabilities(component: Component) -> frozenset[ControlRequestKind]:
    """Validate one component's request-capability mirror."""
    values = {}
    for name in ("may_request_terminal", "may_request_reset", "may_request_stop"):
        value = getattr(component, name, False)
        if not isinstance(value, bool):
            raise TypeError(f"component {component.name!r}.{name} must be a bool, got {value!r}")
        values[name] = value
    return request_capabilities(
        terminal=values["may_request_terminal"],
        reset=values["may_request_reset"],
        stop=values["may_request_stop"],
    )


class ComponentRunner:
    """Phase-loop runner over one :class:`Backend` and a component registry.

    Per policy tick the runner executes::

        value_store.begin_tick(t)
        before_step components (priority order)
        [before_substep -> backend.step(1)] * decimation
        after_step components (priority order)
        merge component due requests -> emit runtime/reset_due
        [auto reset: before_reset -> ResetComponent backend.on_reset -> on_reset -> clear]
        value_store.end_tick()

    Every hook receives one :class:`~unigym.components.base.RunnerContext` with
    exactly the engine owner, value store, policy tick, selected env ids, the
    registered component count and an optional debug trace.  The runner owns
    the backend lifecycle: it calls ``step``, ``on_reset`` and ``close`` and no
    component may do so.
    """

    def __init__(
        self,
        backend: Backend,
        components: Sequence[Component],
        *,
        total_steps: int,
        decimation: int = 1,
        values: ValueStore | None = None,
        auto_reset: bool = True,
        initial_reset: bool = True,
        stop_when: Callable[[], bool] | None = None,
        run_identity: RunIdentity | None = None,
        trace_limit: int | None = None,
        action_write_policy: ActionWritePolicy = "last_wins",
        output_dir: str | None = None,
        run_dir: str | None = None,
        terminate_observers: Sequence[Component] = (),
    ) -> None:
        if not isinstance(backend, Backend):
            raise TypeError(
                "ComponentRunner backend must be a Backend, got " f"{type(backend).__name__}"
            )
        if not isinstance(auto_reset, bool):
            raise TypeError(f"ComponentRunner auto_reset must be a bool, got {auto_reset!r}")
        if not isinstance(initial_reset, bool):
            raise TypeError(f"ComponentRunner initial_reset must be a bool, got {initial_reset!r}")
        if stop_when is not None and not callable(stop_when):
            raise TypeError(
                "ComponentRunner stop_when must be callable or None, got "
                f"{type(stop_when).__name__}"
            )
        if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 0:
            raise ValueError(
                f"ComponentRunner total_steps must be an int >= 0, got {total_steps!r}"
            )
        if isinstance(decimation, bool) or not isinstance(decimation, int) or decimation < 1:
            raise ValueError(f"ComponentRunner decimation must be an int >= 1, got {decimation!r}")
        self.backend = backend
        self.components = ComponentRegistry(components)
        # Output components and external observers both expose ``on_terminate``
        # with different signatures.  The build marks its external components
        # so the explicit boundary can finalize outputs and then notify them.
        if isinstance(terminate_observers, (str, bytes)) or not isinstance(
            terminate_observers, Sequence
        ):
            raise TypeError(
                "ComponentRunner terminate_observers must be a Sequence[Component], "
                f"got {type(terminate_observers).__name__}"
            )
        component_ids = {id(component) for component in components}
        observer_ids: set[int] = set()
        for observer in terminate_observers:
            if id(observer) not in component_ids:
                raise ValueError(
                    "ComponentRunner terminate_observers must be among the "
                    "registered components; "
                    f"{getattr(observer, 'name', type(observer).__name__)!r} is not"
                )
            if id(observer) in observer_ids:
                raise ValueError(
                    "ComponentRunner terminate_observers contains a duplicate component"
                )
            observer_ids.add(id(observer))
        self._terminate_observer_ids = frozenset(observer_ids)
        self.total_steps = total_steps
        self.decimation = decimation
        if values is None:
            values = ValueStore(backend.settings.num_envs, device="cpu")
        if not isinstance(values, ValueStore):
            raise TypeError(
                "ComponentRunner values must be a ValueStore or None, got "
                f"{type(values).__name__}"
            )
        if values.num_envs != backend.settings.num_envs:
            raise ValueError(
                "ComponentRunner value store num_envs does not match the backend: "
                f"{values.num_envs} != {backend.settings.num_envs}"
            )
        self.values = values
        self._request_capabilities: dict[str, frozenset[ControlRequestKind]] = {
            component.name: _component_request_capabilities(component)
            for component in self.components.lifecycle()
        }
        self._control_dispatcher = ControlRequestDispatcher(
            {
                name: BoundControlRequestChannel(values, name, capabilities)
                for name, capabilities in self._request_capabilities.items()
            }
        )
        self._terminal_ids: set[int] = set()
        self._reset_ids: set[int] = set()
        self._terminal_reason: dict[int, str | None] = {}
        self._emitted_terminal: tuple[int, ...] = ()
        self._emitted_reset: tuple[int, ...] = ()
        self._stopped = False
        self._stop_reason: str | None = None
        self._pending_component_stop = False
        for field_name, value in (("output_dir", output_dir), ("run_dir", run_dir)):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(
                    f"ComponentRunner {field_name} must be a non-empty str or None, "
                    f"got {value!r}"
                )
        self.output_dir = output_dir
        self.run_dir = run_dir
        self.auto_reset = auto_reset
        self.initial_reset = initial_reset
        self.stop_when = stop_when
        self.run_identity = run_identity
        self._trace = None if trace_limit is None else ComponentTrace(trace_limit)
        self._action_trace = None if trace_limit is None else ActionTrace(trace_limit)
        self._action_recorder = ActionWriteRecorder(
            backend,
            policy=action_write_policy,
            trace=self._action_trace,
        )
        self._action_writer: ActionWriter = BoundActionWriter(self._action_recorder)
        self._tick = 0
        self._started = False
        self._closed = False
        self._busy = False
        self._closed_envs: set[int] = set()

    @property
    def ticks_done(self) -> int:
        """Number of policy ticks completed so far."""
        return int(self._tick)

    @property
    def trace(self) -> ComponentTrace | None:
        """The optional bounded debug trace, or ``None`` when disabled."""
        return self._trace

    @property
    def action_trace(self) -> ActionTrace | None:
        """The optional bounded action-write trace, or ``None`` when disabled."""
        return self._action_trace

    def start(self) -> None:
        """Run the initial reset for every env id exactly once."""
        self._enter("start")
        try:
            self._start_initial_reset()
        finally:
            self._busy = False

    def tick(self) -> ComponentStepResult:
        """Advance exactly one policy tick and return its values-centric result."""
        self._enter("tick")
        try:
            self._start_initial_reset()
            closed_ids = sorted(self._closed_envs)
            if closed_ids:
                raise RuntimeError(
                    f"cannot tick: env ids {closed_ids} are closed; call "
                    f"reset({closed_ids}) to start a new episode before stepping"
                )
            t = self._tick
            self.values.begin_tick(t)
            self._action_recorder.begin_tick()
            self._begin_control_tick()
            try:
                all_ids = tuple(range(self.backend.settings.num_envs))
                ctx = self._make_context(t, all_ids)
                substeps = self.components.before_substep_components()
                for component in self.components.phase("before_step"):
                    self._run_hook(component, "on_tick", component.on_tick, ctx)
                for _ in range(self.decimation):
                    for substep in substeps:
                        if not isinstance(substep, SubstepControl):
                            raise TypeError(
                                "registered substep component does not implement SubstepControl"
                            )
                        self._run_hook(
                            substep,
                            "before_substep",
                            substep.before_substep,
                            ctx,
                        )
                    self.backend.step(1)
                self._drain_control_requests(ctx)
                for component in self.components.phase("after_step"):
                    self._run_hook(component, "on_tick", component.on_tick, ctx)
                    self._drain_control_requests(ctx)
                due = self._union_due()
                if due and self.auto_reset:
                    self._run_reset(due, t)
                self._pending_component_stop = self._stopped
                self._tick = t + 1
            finally:
                self.values.end_tick()
            return ComponentStepResult(
                t=t,
                values=self.values.snapshot_envelopes(),
                reset_env_ids=due,
                stopped=self._stopped,
            )
        finally:
            self._busy = False

    def run(self, stop_when: Callable[[], bool] | None = None) -> None:
        """Tick until ``total_steps`` or a caller/component stop decision."""
        if stop_when is not None and not callable(stop_when):
            raise TypeError(
                "ComponentRunner run stop_when must be callable or None, got "
                f"{type(stop_when).__name__}"
            )
        self.start()
        while self._tick < self.total_steps:
            if self._pending_component_stop or self._stop_requested(stop_when):
                break
            self.tick()

    def reset(
        self,
        env_ids: int | Sequence[int] | torch.Tensor | None = None,
    ) -> ComponentStepResult:
        """Reset the named/all envs through the locked reset order.

        ``env_ids=None`` selects every env.  Resetting never advances
        ``ticks_done`` and never finalizes an episode.
        """
        self._enter("reset")
        try:
            self._start_initial_reset()
            ids = self._normalize_ids(env_ids, none_means_all=True)
            self.values.begin_tick(self._tick)
            self._action_recorder.begin_tick()
            self._begin_control_tick()
            try:
                if ids:
                    self._closed_envs.difference_update(ids)
                    self._run_reset(ids, self._tick)
            finally:
                self.values.end_tick()
            return ComponentStepResult(
                t=self._tick,
                values=self.values.snapshot_envelopes(),
                reset_env_ids=ids,
            )
        finally:
            self._busy = False

    def terminate(
        self,
        env_ids: int | Sequence[int] | torch.Tensor,
        terminations: Mapping[int, Termination],
        *,
        reset: bool,
    ) -> ComponentStepResult:
        """End the named episodes through the explicit terminate boundary.

        The order is fixed: emit the due facts, finalize each output
        ``TerminateNotice``, notify each external ``TerminateObserver`` with the
        per-env ``reason`` mapping, then either reset the ids or mark them
        closed.  A notification is read-only: its action writer and control
        request channel are unbound, and it runs after output has recorded the
        boundary.
        """
        if not isinstance(reset, bool):
            raise TypeError(f"terminate reset must be a bool, got {reset!r}")
        ids = self._normalize_ids(env_ids, none_means_all=False)
        if not ids:
            raise ValueError("terminate env_ids must name at least one env")
        closed_ids = sorted(self._closed_envs.intersection(ids))
        if closed_ids:
            raise ValueError(
                f"terminate env ids {closed_ids} are already closed; "
                f"call reset({closed_ids}) before terminating them again"
            )
        requested = set(ids)
        if set(terminations) != requested:
            raise ValueError(
                "terminate terminations keys must match env_ids exactly: "
                f"missing {sorted(requested - set(terminations))}, "
                f"unexpected {sorted(set(terminations) - requested)}"
            )
        self._enter("terminate")
        try:
            self._start_initial_reset()
            t = self._tick
            self.values.begin_tick(t)
            self._action_recorder.begin_tick()
            self._begin_control_tick()
            try:
                self._emit_fact(TERMINATION_DUE_VALUE, ids, t)
                self._emit_fact(RESET_DUE_VALUE, ids, t)
                ctx = self._make_context(t, ids)
                reason: Mapping[int, Termination] = MappingProxyType(dict(terminations))
                observer_ids = self._terminate_observer_ids
                for component in self.components.lifecycle():
                    if id(component) in observer_ids:
                        continue
                    if isinstance(component, TerminateNotice):
                        self._run_hook(
                            component,
                            "on_terminate",
                            component.on_terminate,
                            ctx,
                        )
                for component in self.components.lifecycle():
                    if id(component) not in observer_ids:
                        continue
                    if not isinstance(component, TerminateObserver):
                        continue
                    self._run_terminate_observer(
                        component,
                        component.on_terminate,
                        ctx,
                        ids,
                        reason,
                    )
                if reset:
                    self._run_reset(ids, t)
                else:
                    self._closed_envs.update(ids)
            finally:
                self.values.end_tick()
            return ComponentStepResult(
                t=t,
                values=self.values.snapshot_envelopes(),
                reset_env_ids=ids,
            )
        finally:
            self._busy = False

    def close(self) -> None:
        """Close every component, then the backend, re-raising the first error."""
        if self._closed:
            return
        if self._busy:
            raise RuntimeError("cannot close: ComponentRunner is re-entrant")
        self._busy = True
        self._closed = True
        try:
            all_ids = tuple(range(self.backend.settings.num_envs))
            ctx = self._make_context(self._tick, all_ids)
            first_error: BaseException | None = None
            for component in self.components.close_order():
                try:
                    self._run_hook(component, "on_close", component.on_close, ctx)
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
            try:
                self.backend.close()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
            if first_error is not None:
                raise first_error
        finally:
            self._busy = False

    def _enter(self, operation: str) -> None:
        """Reject a closed or re-entrant lifecycle operation."""
        if self._closed:
            raise RuntimeError(f"cannot {operation}: ComponentRunner is closed")
        if self._busy:
            raise RuntimeError(f"cannot {operation}: ComponentRunner is re-entrant")
        self._busy = True

    def _start_initial_reset(self) -> None:
        """Run the initial all-env reset once, before the first tick."""
        if self._started:
            return
        if not self.initial_reset:
            self._started = True
            return
        ids = tuple(range(self.backend.settings.num_envs))
        self.values.begin_tick(self._tick)
        self._action_recorder.begin_tick()
        try:
            self._run_reset(ids, self._tick)
        finally:
            self.values.end_tick()
        self._started = True

    def _make_context(self, tick: int, env_ids: tuple[int, ...]) -> RunnerContext:
        """Build the closed per-hook runtime context for one phase."""
        return RunnerContext(
            backend=self.backend,
            value_store=self.values,
            action_writer=self._action_writer,
            control_requests=self._control_dispatcher,
            tick=tick,
            env_ids=env_ids,
            component_count=len(self.components),
            output_dir=self.output_dir,
            run_dir=self.run_dir,
            debug_stamps=self._trace,
            action_trace=self._action_trace,
        )

    def _run_hook(
        self,
        component: Component,
        hook: ComponentHook,
        callback: Callable[[RunnerContext], None],
        ctx: RunnerContext,
    ) -> None:
        """Run one synchronous hook and record its debug stamp, if enabled."""
        binding_hook: ActionWriteHook | None = None
        if hook == "on_tick":
            binding_hook = "on_tick"
        elif hook == "before_substep":
            binding_hook = "before_substep"
        if binding_hook is not None:
            self._action_recorder.bind(component.name, ctx.tick, binding_hook, component.phase)
        request_hook = hook == "on_tick" or hook == "before_substep"
        if request_hook:
            self._control_dispatcher.bind(component.name)
        trace = self._trace
        try:
            callback(ctx)
        except BaseException:
            if trace is not None:
                trace.record(
                    component=component.name,
                    phase=component.phase,
                    hook=hook,
                    tick=ctx.tick,
                    result="error",
                )
            raise
        else:
            if trace is not None:
                trace.record(
                    component=component.name,
                    phase=component.phase,
                    hook=hook,
                    tick=ctx.tick,
                    result="ok",
                )
        finally:
            if request_hook:
                self._control_dispatcher.unbind()
            if binding_hook is not None:
                self._action_recorder.unbind()

    def _run_terminate_observer(
        self,
        component: Component,
        callback: Callable[[RunnerContext, tuple[int, ...], Mapping[int, Termination]], None],
        ctx: RunnerContext,
        env_ids: tuple[int, ...],
        reason: Mapping[int, Termination],
    ) -> None:
        """Run one read-only external terminate notification and stamp it."""
        trace = self._trace
        try:
            callback(ctx, env_ids, reason)
        except BaseException:
            if trace is not None:
                trace.record(
                    component=component.name,
                    phase=component.phase,
                    hook="on_terminate",
                    tick=ctx.tick,
                    result="error",
                )
            raise
        else:
            if trace is not None:
                trace.record(
                    component=component.name,
                    phase=component.phase,
                    hook="on_terminate",
                    tick=ctx.tick,
                    result="ok",
                )

    def _run_reset(self, env_ids: tuple[int, ...], tick: int) -> None:
        """Run the locked reset order for one final env-id selection."""
        ctx = self._make_context(tick, env_ids)
        for component in self.components.before_reset():
            if not isinstance(component, BeforeReset):
                raise TypeError("registered before_reset writer does not implement BeforeReset")
            self._run_hook(component, "before_reset", component.before_reset, ctx)
        self.backend.on_reset(np.asarray(env_ids, dtype=np.int64))
        for component in self.components.lifecycle():
            self._run_hook(component, "after_reset", component.after_reset, ctx)
        self._clear_tick_facts()

    def _begin_control_tick(self) -> None:
        """Reset the per-tick terminal/reset/stop merge state."""
        self._terminal_ids = set()
        self._reset_ids = set()
        self._terminal_reason = {}
        self._emitted_terminal = ()
        self._emitted_reset = ()
        self._stopped = False
        self._stop_reason = None

    def _emit_fact(self, name: str, env_ids: tuple[int, ...], tick: int) -> None:
        """Publish one runner-owned due fact for a non-empty env selection."""
        if not env_ids:
            return
        self.values.emit(
            _RESET_DUE_OWNER,
            name,
            {"env_ids": list(env_ids), "tick": tick},
            env_ids=env_ids,
        )

    def _union_due(self) -> tuple[int, ...]:
        """Return the sorted union of terminal and reset-only requests."""
        return tuple(sorted(self._terminal_ids | self._reset_ids))

    def _drain_control_requests(self, ctx: RunnerContext) -> None:
        """Scan current request events, validate them and update due/stop state."""
        changed_terminal = False
        changed_reset = False
        for envelope in self.values.events():
            if not envelope.name.startswith(CONTROL_REQUEST_PREFIX):
                continue
            kind, requester = _parse_control_request_name(envelope.name)
            capabilities = self._request_capabilities.get(requester)
            if capabilities is None:
                raise ControlAuthorizationError(
                    f"control request {envelope.name!r} names unregistered component "
                    f"{requester!r}; registered components are "
                    f"{sorted(self._request_capabilities)}"
                )
            if envelope.metadata.owner != requester:
                raise ControlRequestError(
                    f"control request {envelope.name!r} owner is "
                    f"{envelope.metadata.owner!r}, expected requester {requester!r}"
                )
            if envelope.metadata.tick != ctx.tick:
                raise ControlRequestError(
                    f"control request {envelope.name!r} metadata tick is "
                    f"{envelope.metadata.tick}, expected {ctx.tick}"
                )
            payload = envelope.payload
            if not isinstance(payload, Mapping):
                raise ControlRequestError(
                    f"control request {envelope.name!r} payload must be a JSON object, "
                    f"got {type(payload).__name__}"
                )
            if payload.get("kind") != kind:
                raise ControlRequestError(
                    f"control request {envelope.name!r} payload kind is "
                    f"{payload.get('kind')!r}, expected {kind!r}"
                )
            if payload.get("requester") != requester:
                raise ControlRequestError(
                    f"control request {envelope.name!r} payload requester is "
                    f"{payload.get('requester')!r}, expected {requester!r}"
                )
            payload_tick = payload.get("tick")
            if payload_tick != ctx.tick:
                raise ControlRequestError(
                    f"control request {envelope.name!r} payload tick is "
                    f"{payload_tick!r}, expected {ctx.tick}"
                )
            reason = payload.get("reason")
            if reason is not None and (not isinstance(reason, str) or not reason):
                raise ControlRequestError(
                    f"control request {envelope.name!r} reason must be a non-empty "
                    f"str or None, got {reason!r}"
                )
            if kind not in capabilities:
                raise ControlAuthorizationError(
                    f"component {requester!r} requested {kind!r} without the "
                    f"capability; capabilities are {sorted(capabilities)}"
                )
            if kind == "stop":
                if not self._stopped:
                    self._stopped = True
                    self._stop_reason = reason
                continue
            raw_env_ids = payload.get("env_ids")
            if not isinstance(raw_env_ids, list):
                raise ControlRequestError(
                    f"control request {envelope.name!r} env_ids must be a JSON list, "
                    f"got {type(raw_env_ids).__name__}"
                )
            env_id_list: list[int] = []
            for raw_id in raw_env_ids:
                if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                    raise ControlRequestError(
                        f"control request {envelope.name!r} env id must be an int, "
                        f"got {raw_id!r}"
                    )
                env_id_list.append(raw_id)
            ids = self._normalize_ids(env_id_list, none_means_all=False)
            if not ids:
                raise ControlRequestError(
                    f"control request {envelope.name!r} must name at least one env"
                )
            closed = sorted(self._closed_envs.intersection(ids))
            if closed:
                raise ControlRequestError(
                    f"control request {envelope.name!r} names closed env ids {closed}"
                )
            if kind == "terminal":
                for env_id in ids:
                    self._terminal_reason.setdefault(env_id, reason)
                before = len(self._terminal_ids)
                self._terminal_ids.update(ids)
                changed_terminal = changed_terminal or len(self._terminal_ids) != before
            else:
                before = len(self._reset_ids)
                self._reset_ids.update(ids)
                changed_reset = changed_reset or len(self._reset_ids) != before
        terminal = tuple(sorted(self._terminal_ids))
        if changed_terminal or terminal != self._emitted_terminal:
            self._emit_fact(TERMINATION_DUE_VALUE, terminal, ctx.tick)
            self._emitted_terminal = terminal
        union = self._union_due()
        if changed_reset or changed_terminal or union != self._emitted_reset:
            self._emit_fact(RESET_DUE_VALUE, union, ctx.tick)
            self._emitted_reset = union

    def _clear_tick_facts(self) -> None:
        """Clear runner-owned due facts and every visible control request event."""
        self.values.clear(_RESET_DUE_OWNER)
        for envelope in self.values.events():
            if envelope.name.startswith(CONTROL_REQUEST_PREFIX):
                self.values.clear(envelope.metadata.owner, envelope.name)

    def _normalize_ids(
        self,
        env_ids: int | Sequence[int] | torch.Tensor | None,
        *,
        none_means_all: bool,
    ) -> tuple[int, ...]:
        """Normalize one env-id argument to sorted duplicate-free integers."""
        num_envs = self.backend.settings.num_envs
        if env_ids is None:
            return tuple(range(num_envs)) if none_means_all else ()
        if isinstance(env_ids, torch.Tensor):
            if env_ids.ndim != 1:
                raise TypeError(
                    f"env_ids must be a 1-D int tensor, got shape {tuple(env_ids.shape)}"
                )
            raw = env_ids.tolist()
        elif isinstance(env_ids, np.ndarray):
            if env_ids.ndim != 1:
                raise TypeError(f"env_ids must be a 1-D int array, got shape {env_ids.shape}")
            raw = env_ids.tolist()
        elif isinstance(env_ids, bool):
            raise TypeError("env_ids must be an int, a 1-D sequence of ints or None, got a bool")
        elif isinstance(env_ids, int):
            raw = [env_ids]
        elif isinstance(env_ids, Sequence) and not isinstance(env_ids, (str, bytes)):
            raw = list(env_ids)
        else:
            raise TypeError(
                "env_ids must be an int, a 1-D sequence of ints or None, got "
                f"{type(env_ids).__name__}"
            )
        ids: list[int] = []
        for raw_id in raw:
            if isinstance(raw_id, bool):
                raise TypeError(f"env_ids contains a bool id {raw_id!r}; expected ints")
            try:
                env_id = operator.index(raw_id)
            except TypeError as err:
                raise TypeError(
                    f"env_ids id {raw_id!r} is not an integer; expected a key in "
                    f"[0, {num_envs})"
                ) from err
            if env_id < 0 or env_id >= num_envs:
                raise ValueError(f"env_ids id {env_id!r} is outside [0, {num_envs})")
            ids.append(env_id)
        duplicates = sorted({env_id for env_id in ids if ids.count(env_id) > 1})
        if duplicates:
            raise ValueError(f"env_ids contains duplicate ids {duplicates}; each env is named once")
        return tuple(sorted(ids))

    def _stop_requested(self, caller_stop: Callable[[], bool] | None) -> bool:
        """Poll the caller and runner stop predicates."""
        if caller_stop is not None and caller_stop():
            return True
        return self.stop_when is not None and self.stop_when()
