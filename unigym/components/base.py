"""Phase-ordered component protocol, runtime context and bounded debug trace.

A component is a unit of runtime behavior driven by the runner in a fixed
order.  It declares one tick ``phase`` (``before_step`` or ``after_step``), a
signed ``priority`` (higher runs earlier) and exactly three required runtime
hooks: ``on_tick``, ``after_reset`` and ``on_close``.  Software-PD / control
components may additionally expose ``before_substep``; state-writer components
may additionally expose ``before_reset`` to run before the built-in
runner-owned canonical ``backend.on_reset``.  External components may
additionally expose ``on_terminate`` as a read-only explicit-terminate
notification.  The optional hooks are capabilities, not tick phases.

:class:`RunnerContext` is the complete per-hook runtime context: the engine
owner :class:`~unigym.backend_contract.Backend`, the ``ValueStore`` transport,
the policy ``tick``, the selected ``env_ids``, the registered
``component_count`` and an optional bounded :class:`ComponentTrace`.  The field
set is closed: no adapter, sink, env, action plan, observation plan or
free-form metadata mapping is reachable.

Hooks return ``None``.  A component publishes results through
``ctx.value_store``; the runner never accepts an arbitrary return object.
:class:`ComponentStamp` and ``ComponentResult`` are debug-only records emitted
into a bounded trace, not a result channel.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, runtime_checkable

from unigym._typing import is_object_sequence
from unigym.backend_contract import Backend
from unigym.components.errors import ComponentDependencyError
from unigym.values import ValueStore

if TYPE_CHECKING:
    from unigym.components.action_write import ActionTrace, ActionWriter
    from unigym.components.control import ControlRequestChannel
    from unigym.core.episode_termination import Termination

__all__ = [
    "BeforeReset",
    "Component",
    "ComponentHook",
    "ComponentPhase",
    "ComponentRegistry",
    "ComponentResult",
    "ComponentStamp",
    "ComponentTrace",
    "RESET_DUE_VALUE",
    "RunnerContext",
    "SubstepControl",
    "TerminateNotice",
    "TerminateObserver",
]

#: The runner-owned one-tick reset-due event name read by output components.
RESET_DUE_VALUE = "runtime/reset_due"

#: The two tick phases a component may participate in.
ComponentPhase: TypeAlias = Literal["before_step", "after_step"]

#: A hook invocation name used only by the debug trace.
ComponentHook: TypeAlias = Literal[
    "on_tick",
    "after_reset",
    "on_close",
    "before_substep",
    "before_reset",
    "on_terminate",
]

#: The debug-only outcome of one hook invocation.
ComponentResult: TypeAlias = Literal["ok", "error"]

_COMPONENT_PHASES: frozenset[str] = frozenset({"before_step", "after_step"})
_COMPONENT_HOOKS: frozenset[str] = frozenset(
    {
        "on_tick",
        "after_reset",
        "on_close",
        "before_substep",
        "before_reset",
        "on_terminate",
    }
)
_COMPONENT_RESULTS: frozenset[str] = frozenset({"ok", "error"})


def _require_optional_path(value: object, *, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str or None, got {value!r}")
    return value


def _require_int(value: object, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class ComponentStamp:
    """One immutable debug record for one component hook invocation.

    Sequence numbers are assigned by :class:`ComponentTrace` and increase
    monotonically for the lifetime of the trace, including across
    :meth:`ComponentTrace.clear`.  A stamp is diagnostic data only; it is never
    a hook return value or an inter-component channel.
    """

    sequence: int
    component: str
    phase: ComponentPhase
    hook: ComponentHook
    tick: int
    result: ComponentResult

    def __post_init__(self) -> None:
        _require_int(self.sequence, name="ComponentStamp.sequence", minimum=0)
        if not isinstance(self.component, str) or not self.component.strip():
            raise ValueError(
                "ComponentStamp.component must be a non-empty str, " f"got {self.component!r}"
            )
        if self.phase not in _COMPONENT_PHASES:
            raise ValueError(
                f"ComponentStamp.phase must be one of {sorted(_COMPONENT_PHASES)}, "
                f"got {self.phase!r}"
            )
        if self.hook not in _COMPONENT_HOOKS:
            raise ValueError(
                f"ComponentStamp.hook must be one of {sorted(_COMPONENT_HOOKS)}, "
                f"got {self.hook!r}"
            )
        _require_int(self.tick, name="ComponentStamp.tick", minimum=0)
        if self.result not in _COMPONENT_RESULTS:
            raise ValueError(
                f"ComponentStamp.result must be one of {sorted(_COMPONENT_RESULTS)}, "
                f"got {self.result!r}"
            )


class ComponentTrace:
    """A bounded, debug-only chronological trace of component hook stamps.

    The trace keeps at most ``limit`` most-recent stamps.  Recording a stamp
    after the limit is reached drops the oldest stamp; sequence numbers keep
    increasing so a consumer can detect the gap.  The trace is diagnostic: it
    never feeds values back into the runner or a component.
    """

    def __init__(self, limit: int) -> None:
        self._limit = _require_int(limit, name="ComponentTrace.limit", minimum=1)
        self._next_sequence = 0
        self._stamps: deque[ComponentStamp] = deque(maxlen=self._limit)

    @property
    def limit(self) -> int:
        """The maximum number of retained stamps."""
        return self._limit

    @property
    def stamps(self) -> tuple[ComponentStamp, ...]:
        """Retained stamps in chronological order."""
        return tuple(self._stamps)

    def record(
        self,
        *,
        component: str,
        phase: ComponentPhase,
        hook: ComponentHook,
        tick: int,
        result: ComponentResult,
    ) -> ComponentStamp:
        """Stamp one hook invocation and return the recorded debug record."""
        stamp = ComponentStamp(
            sequence=self._next_sequence,
            component=component,
            phase=phase,
            hook=hook,
            tick=tick,
            result=result,
        )
        self._next_sequence += 1
        self._stamps.append(stamp)
        return stamp

    def clear(self) -> None:
        """Drop retained stamps without resetting the sequence counter."""
        self._stamps.clear()

    def __len__(self) -> int:
        return len(self._stamps)


@dataclass(frozen=True, slots=True)
class RunnerContext:
    """The complete runtime context for one component hook.

    The field set is closed.  It intentionally contains no adapter, sink, env,
    term group, action plan, observation plan or free-form metadata mapping.
    ``debug_stamps`` is ``None`` when tracing is disabled; when present it is a
    bounded :class:`ComponentTrace` owned by the runner.
    """

    backend: Backend
    value_store: ValueStore
    action_writer: ActionWriter
    control_requests: ControlRequestChannel
    tick: int
    env_ids: tuple[int, ...]
    component_count: int
    output_dir: str | None
    run_dir: str | None
    debug_stamps: ComponentTrace | None = None
    action_trace: ActionTrace | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, Backend):
            raise TypeError(
                "RunnerContext.backend must be a Backend, got " f"{type(self.backend).__name__}"
            )
        if not isinstance(self.value_store, ValueStore):
            raise TypeError(
                "RunnerContext.value_store must be a ValueStore, got "
                f"{type(self.value_store).__name__}"
            )
        from unigym.components.action_write import ActionTrace, ActionWriter

        if not isinstance(self.action_writer, ActionWriter):
            raise TypeError(
                "RunnerContext.action_writer must implement the ActionWriter protocol, got "
                f"{type(self.action_writer).__name__}"
            )
        from unigym.components.control import ControlRequestChannel

        if not isinstance(self.control_requests, ControlRequestChannel):
            raise TypeError(
                "RunnerContext.control_requests must implement the ControlRequestChannel "
                f"protocol, got {type(self.control_requests).__name__}"
            )
        _require_int(self.tick, name="RunnerContext.tick", minimum=0)
        _require_int(self.component_count, name="RunnerContext.component_count", minimum=0)
        _require_optional_path(self.output_dir, name="RunnerContext.output_dir")
        _require_optional_path(self.run_dir, name="RunnerContext.run_dir")
        if not isinstance(self.env_ids, tuple):
            raise TypeError(
                "RunnerContext.env_ids must be a tuple[int, ...], got "
                f"{type(self.env_ids).__name__}"
            )
        num_envs = self.backend.settings.num_envs
        for env_id in self.env_ids:
            if isinstance(env_id, bool) or not isinstance(env_id, int):
                raise TypeError(f"RunnerContext.env_ids contains a non-int id {env_id!r}")
            if env_id < 0 or env_id >= num_envs:
                raise ValueError(
                    f"RunnerContext env id {env_id} is outside " f"[0, num_envs={num_envs})"
                )
        if len(set(self.env_ids)) != len(self.env_ids):
            raise ValueError(f"RunnerContext.env_ids must be duplicate-free, got {self.env_ids!r}")
        if self.debug_stamps is not None and not isinstance(self.debug_stamps, ComponentTrace):
            raise TypeError(
                "RunnerContext.debug_stamps must be a ComponentTrace or None, got "
                f"{type(self.debug_stamps).__name__}"
            )
        if self.action_trace is not None and not isinstance(self.action_trace, ActionTrace):
            raise TypeError(
                "RunnerContext.action_trace must be an ActionTrace or None, got "
                f"{type(self.action_trace).__name__}"
            )


@runtime_checkable
class Component(Protocol):
    """A phase-ordered runtime component.

    Implementations provide identity (``name``), a tick ``phase``, a signed
    ``priority`` and the three runtime hooks.  Hooks return ``None`` and
    publish through the context's value store; they never return an arbitrary
    object.
    """

    name: str
    phase: ComponentPhase
    priority: int

    def on_tick(self, ctx: RunnerContext) -> None:
        """Run the component's tick work in its declared phase."""
        ...

    def after_reset(self, ctx: RunnerContext) -> None:
        """Run after the runner's backend reset for ``ctx.env_ids``."""
        ...

    def on_close(self, ctx: RunnerContext) -> None:
        """Release component-owned resources exactly once."""
        ...


@runtime_checkable
class SubstepControl(Protocol):
    """Optional engine-substep control hook for software PD / control.

    This is an internal action-control capability, not a fifth public
    component phase.  Only the runner's engine-step executor calls it, and only
    for the single registered component that declares it.
    """

    def before_substep(self, ctx: RunnerContext) -> None:
        """Rewrite the control output before one engine substep."""
        ...


@runtime_checkable
class BeforeReset(Protocol):
    """Optional pre-reset state-writer capability.

    This is an internal reset capability, not a fifth public component phase.
    The runner calls it for every component that declares it after the due set
    is final and before the runner-owned canonical ``backend.on_reset``.  A
    writer that needs derived state reads it in ``after_reset``, which runs
    after the canonical reset.
    """

    def before_reset(self, ctx: RunnerContext) -> None:
        """Write episode state before the runner's backend reset."""
        ...


@runtime_checkable
class TerminateNotice(Protocol):
    """Optional output capability: observe an explicit terminate boundary."""

    def on_terminate(self, ctx: RunnerContext) -> None:
        """Finalize the named envs from the last observed tick before reset."""
        ...


@runtime_checkable
class TerminateObserver(Protocol):
    """Optional external capability: read-only explicit-terminate notification.

    The runner calls an external observer after every output component has
    finalized the boundary and before any reset runs.  The observer may read
    values and the backend and write its own files; the action writer and
    control-request channel are unbound, so it cannot mutate control, request a
    reset/terminal/stop, reset the backend or replace the output record.
    """

    def on_terminate(
        self,
        ctx: RunnerContext,
        env_ids: tuple[int, ...],
        reason: Mapping[int, Termination],
    ) -> None:
        """Observe the explicit termination decision for the named envs."""
        ...


def _validate_component(component: object) -> None:
    name = getattr(component, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise TypeError(
            "component.name must be a non-empty str, " f"got {name!r} on {type(component).__name__}"
        )
    phase = getattr(component, "phase", None)
    if phase not in _COMPONENT_PHASES:
        raise ValueError(
            f"component {name!r}.phase must be one of {sorted(_COMPONENT_PHASES)}, "
            f"got {phase!r}"
        )
    priority = getattr(component, "priority", None)
    if isinstance(priority, bool) or not isinstance(priority, int):
        raise TypeError(f"component {name!r}.priority must be an int, got {priority!r}")
    for hook in ("on_tick", "after_reset", "on_close"):
        callback = getattr(component, hook, None)
        if not callable(callback):
            raise TypeError(
                f"component {name!r}.{hook} must be callable, " f"got {type(callback).__name__}"
            )
    substep = getattr(component, "before_substep", None)
    if substep is not None and not callable(substep):
        raise TypeError(
            f"component {name!r}.before_substep must be callable or absent, "
            f"got {type(substep).__name__}"
        )
    if callable(substep) and phase != "before_step":
        raise ValueError(
            f"component {name!r}.before_substep is only legal on a 'before_step' "
            f"component; component phase is {phase!r}"
        )
    before_reset = getattr(component, "before_reset", None)
    if before_reset is not None and not callable(before_reset):
        raise TypeError(
            f"component {name!r}.before_reset must be callable or absent, "
            f"got {type(before_reset).__name__}"
        )


def _component_requires(component: Component) -> tuple[str, ...]:
    """Return one component's optional dependency names after validation."""
    raw = getattr(component, "requires", ())
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)) or not is_object_sequence(raw):
        raise ComponentDependencyError(
            f"component {component.name!r}.requires must be a tuple of names, "
            f"got {type(raw).__name__}"
        )
    normalized: list[str] = []
    for dependency in raw:
        if not isinstance(dependency, str) or not dependency:
            raise ComponentDependencyError(
                f"component {component.name!r}.requires contains a non-empty name "
                f"violation: {dependency!r}"
            )
        normalized.append(dependency)
    requires = tuple(normalized)
    if len(set(requires)) != len(requires):
        raise ComponentDependencyError(
            f"component {component.name!r}.requires contains duplicates: {requires!r}"
        )
    if component.name in requires:
        raise ComponentDependencyError(
            f"component {component.name!r}.requires may not contain itself"
        )
    return requires


_Entry = tuple[int, Component, tuple[str, ...]]


def _priority_key(entry: _Entry) -> tuple[int, int]:
    """Order a ready set by higher priority, then historical registration index."""
    index, component, _requires = entry
    return (-component.priority, index)


def _cycle_path(nodes: dict[str, _Entry]) -> str:
    """Return one dependency cycle path among *nodes* for a teaching error."""
    visiting: list[str] = []
    visited: set[str] = set()

    def visit(name: str) -> list[str] | None:
        if name in visiting:
            start = visiting.index(name)
            return [*visiting[start:], name]
        if name in visited:
            return None
        visiting.append(name)
        for dependency in nodes[name][2]:
            if dependency in nodes:
                cycle = visit(dependency)
                if cycle is not None:
                    return cycle
        visiting.pop()
        visited.add(name)
        return None

    for name in nodes:
        cycle = visit(name)
        if cycle is not None:
            return " -> ".join(cycle)
    return "<unknown>"


def _phase_order(entries: Sequence[_Entry], phase: ComponentPhase) -> tuple[Component, ...]:
    """Stable Kahn topological order for one tick phase."""
    nodes = {entry[1].name: entry for entry in entries if entry[1].phase == phase}
    dependents: dict[str, list[str]] = {name: [] for name in nodes}
    indegree: dict[str, int] = {}
    for name, entry in nodes.items():
        within = [dependency for dependency in entry[2] if dependency in nodes]
        indegree[name] = len(within)
        for dependency in within:
            dependents[dependency].append(name)
    ready = sorted((nodes[name] for name in nodes if indegree[name] == 0), key=_priority_key)
    order: list[_Entry] = []
    while ready:
        entry = ready.pop(0)
        order.append(entry)
        for dependent in dependents[entry[1].name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(nodes[dependent])
                ready.sort(key=_priority_key)
    if len(order) != len(nodes):
        raise ComponentDependencyError(
            f"component dependency cycle in phase {phase!r}: {_cycle_path(nodes)}"
        )
    return tuple(entry[1] for entry in order)


def _global_order(entries: Sequence[_Entry]) -> tuple[Component, ...]:
    """Stable Kahn order over every component; equals historical priority order."""
    nodes = {entry[1].name: entry for entry in entries}
    dependents: dict[str, list[str]] = {name: [] for name in nodes}
    indegree: dict[str, int] = {}
    for name, entry in nodes.items():
        indegree[name] = len(entry[2])
        for dependency in entry[2]:
            dependents[dependency].append(name)
    ready = sorted((nodes[name] for name in nodes if indegree[name] == 0), key=_priority_key)
    order: list[_Entry] = []
    while ready:
        entry = ready.pop(0)
        order.append(entry)
        for dependent in dependents[entry[1].name]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(nodes[dependent])
                ready.sort(key=_priority_key)
    if len(order) != len(nodes):
        raise ComponentDependencyError(f"component dependency cycle: {_cycle_path(nodes)}")
    return tuple(entry[1] for entry in order)


def _closing_order(entries: Sequence[_Entry]) -> tuple[Component, ...]:
    """Stable reverse-dependency close order; no edges keeps historical order."""
    nodes = {entry[1].name: entry for entry in entries}
    dependent_counts: dict[str, int] = {name: 0 for name in nodes}
    for entry in entries:
        for dependency in entry[2]:
            dependent_counts[dependency] += 1
    ready = sorted(
        (nodes[name] for name in nodes if dependent_counts[name] == 0),
        key=_priority_key,
    )
    order: list[_Entry] = []
    while ready:
        entry = ready.pop(0)
        order.append(entry)
        for dependency in entry[2]:
            dependent_counts[dependency] -= 1
            if dependent_counts[dependency] == 0:
                ready.append(nodes[dependency])
                ready.sort(key=_priority_key)
    if len(order) != len(nodes):
        raise ComponentDependencyError(f"component dependency cycle: {_cycle_path(nodes)}")
    return tuple(entry[1] for entry in order)


class ComponentRegistry:
    """Validated components grouped by tick phase and ordered for execution.

    Within a phase, dependencies from ``requires`` run before their dependents;
    unrelated components keep the historical ``(-priority, registration_index)``
    order.  The same per-phase order drives the tick loop, ``lifecycle()`` is a
    stable total dependency order for reset, and ``close_order()`` closes
    dependents before dependencies while preserving the historical order when no
    dependency edges exist.  Every component that declares ``before_substep``
    is exposed in the same ``before_step`` execution order.
    """

    def __init__(self, components: Sequence[Component]) -> None:
        if isinstance(components, (str, bytes)) or not isinstance(components, Sequence):
            raise TypeError(
                "ComponentRegistry components must be a Sequence[Component], got "
                f"{type(components).__name__}"
            )
        seen_names: set[str] = set()
        validated: list[_Entry] = []
        for registration_index, component in enumerate(components):
            _validate_component(component)
            if component.name in seen_names:
                raise ValueError(
                    f"duplicate component name {component.name!r} at registration "
                    f"index {registration_index}"
                )
            seen_names.add(component.name)
            validated.append((registration_index, component, _component_requires(component)))

        by_name = {entry[1].name: entry for entry in validated}
        for _index, component, requires in validated:
            for dependency in requires:
                target = by_name.get(dependency)
                if target is None:
                    raise ComponentDependencyError(
                        f"component {component.name!r} requires unknown component "
                        f"{dependency!r}; selected components: {sorted(by_name)}"
                    )
                if component.phase == "before_step" and target[1].phase == "after_step":
                    raise ComponentDependencyError(
                        f"component {component.name!r} in phase {component.phase!r} "
                        f"requires {dependency!r} in the later phase "
                        f"{target[1].phase!r}"
                    )

        self._before = _phase_order(validated, "before_step")
        self._after = _phase_order(validated, "after_step")
        self._by_phase: dict[str, tuple[Component, ...]] = {
            "before_step": self._before,
            "after_step": self._after,
        }
        self._ordered = _global_order(validated)
        self._closing = _closing_order(validated)
        self._substeps = tuple(
            component
            for component in self._before
            if callable(getattr(component, "before_substep", None))
        )

    def phase(self, phase: ComponentPhase) -> tuple[Component, ...]:
        """Return the phase's components in stable dependency/priority order."""
        if phase not in _COMPONENT_PHASES:
            raise ValueError(
                f"unknown component phase {phase!r}; expected one of "
                f"{sorted(_COMPONENT_PHASES)}"
            )
        return self._by_phase[phase]

    def order(self) -> tuple[Component, ...]:
        """Return every component in the tick's per-phase total order."""
        return self._before + self._after

    def lifecycle(self) -> tuple[Component, ...]:
        """Return every component in the shared reset execution order."""
        return self._ordered

    def close_order(self) -> tuple[Component, ...]:
        """Return every component dependents-first for close."""
        return self._closing

    def before_substep_components(self) -> tuple[Component, ...]:
        """Return every ``before_substep`` component in execution order."""
        return self._substeps

    def before_reset(self) -> tuple[Component, ...]:
        """Return the pre-reset writers in shared lifecycle order."""
        return tuple(
            component
            for component in self._ordered
            if callable(getattr(component, "before_reset", None))
        )

    def __len__(self) -> int:
        return len(self._ordered)
