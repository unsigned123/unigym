"""Phase-ordered component protocol, runtime context and bounded debug trace.

A component is a unit of runtime behavior driven by the runner in a fixed
order.  It declares one tick ``phase`` (``before_step`` or ``after_step``), a
signed ``priority`` (higher runs earlier) and exactly three required runtime
hooks: ``on_tick``, ``on_reset`` and ``on_close``.  Software-PD / control
components may additionally expose ``before_substep``; state-writer components
may additionally expose ``before_reset`` to run before the built-in
``ResetComponent``'s canonical ``backend.on_reset``.  The optional hooks are
capabilities, not tick phases.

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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeAlias, runtime_checkable

from unigym.backend_contract import Backend
from unigym.values import ValueStore

if TYPE_CHECKING:
    import torch

    from unigym.runtime.actions import NamedAction

__all__ = [
    "ActionOverride",
    "BeforeReset",
    "Component",
    "ComponentHook",
    "ComponentPhase",
    "ComponentRegistry",
    "ComponentResult",
    "ComponentStamp",
    "ComponentTrace",
    "DueRequest",
    "RESET_DUE_VALUE",
    "RunnerContext",
    "StopRequest",
    "SubstepControl",
    "TerminateNotice",
]

#: The runner-owned one-tick reset-due event name read by output components.
RESET_DUE_VALUE = "runtime/reset_due"

#: The two tick phases a component may participate in.
ComponentPhase: TypeAlias = Literal["before_step", "after_step"]

#: A hook invocation name used only by the debug trace.
ComponentHook: TypeAlias = Literal[
    "on_tick", "on_reset", "on_close", "before_substep", "before_reset"
]

#: The debug-only outcome of one hook invocation.
ComponentResult: TypeAlias = Literal["ok", "error"]

_COMPONENT_PHASES: frozenset[str] = frozenset({"before_step", "after_step"})
_COMPONENT_HOOKS: frozenset[str] = frozenset(
    {"on_tick", "on_reset", "on_close", "before_substep", "before_reset"}
)
_COMPONENT_RESULTS: frozenset[str] = frozenset({"ok", "error"})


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
    tick: int
    env_ids: tuple[int, ...]
    component_count: int
    debug_stamps: ComponentTrace | None = None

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
        _require_int(self.tick, name="RunnerContext.tick", minimum=0)
        _require_int(self.component_count, name="RunnerContext.component_count", minimum=0)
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

    def on_reset(self, ctx: RunnerContext) -> None:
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
    is final and before the ``ResetComponent`` that owns the canonical
    ``backend.on_reset``.  A state writer that sorts after the reset component
    is responsible for refreshing derived state itself.  Components that need
    derived state refreshed after their own writes call
    ``backend.on_reset(ctx.env_ids)`` themselves before reading it.
    """

    def before_reset(self, ctx: RunnerContext) -> None:
        """Write episode state before the runner's backend reset."""
        ...


@runtime_checkable
class ActionOverride(Protocol):
    """Optional external-driver capability on the action owner.

    The runner calls this instead of the owner's ``on_tick`` when a caller
    supplies the tick's joint-addressed actions directly.  It is the
    external-driver seam on the component runner, not a public fifth phase.
    """

    def on_tick_override(
        self,
        ctx: RunnerContext,
        actions: Sequence["NamedAction"],
        command: "torch.Tensor | None" = None,
    ) -> None:
        """Lower and write caller-supplied actions and optional command."""
        ...


@runtime_checkable
class TerminateNotice(Protocol):
    """Optional output capability: observe an explicit terminate boundary."""

    def on_terminate(self, ctx: RunnerContext) -> None:
        """Finalize the named envs from the last observed tick before reset."""
        ...


@runtime_checkable
class DueRequest(Protocol):
    """Optional component capability: extra episode-end ids for this tick.

    Components discover extra due ids during ``after_step`` (for example a
    live termination request).  The runner polls this capability after
    ``after_step`` and merges the result into the tick's due set before the
    reset phase.
    """

    def due_requests(self) -> Sequence[int]:
        """Return extra env ids that must end this tick, then clear them."""
        ...


@runtime_checkable
class StopRequest(Protocol):
    """Optional early-run-stop capability polled by the runner's ``run`` loop."""

    def stop_when(self) -> bool:
        """Return ``True`` when the run should end after the current tick."""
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
    for hook in ("on_tick", "on_reset", "on_close"):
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


class ComponentRegistry:
    """Validated components grouped by tick phase and ordered for execution.

    Within a phase, higher ``priority`` runs first; ties preserve registration
    order, so the order is stable and total.  The same total order drives
    ``on_reset`` and ``on_close``.  At most one component may declare
    ``before_substep``.
    """

    def __init__(self, components: Sequence[Component]) -> None:
        if isinstance(components, (str, bytes)) or not isinstance(components, Sequence):
            raise TypeError(
                "ComponentRegistry components must be a Sequence[Component], got "
                f"{type(components).__name__}"
            )
        seen_names: set[str] = set()
        validated: list[tuple[int, Component]] = []
        substep_component: Component | None = None
        for registration_index, component in enumerate(components):
            _validate_component(component)
            if component.name in seen_names:
                raise ValueError(
                    f"duplicate component name {component.name!r} at registration "
                    f"index {registration_index}"
                )
            seen_names.add(component.name)
            if callable(getattr(component, "before_substep", None)):
                if substep_component is not None:
                    raise ValueError(
                        "at most one component may declare before_substep; "
                        f"got {substep_component.name!r} and {component.name!r}"
                    )
                substep_component = component
            validated.append((registration_index, component))

        ordered = tuple(
            component
            for _, component in sorted(
                validated,
                key=lambda entry: (-entry[1].priority, entry[0]),
            )
        )
        self._ordered = ordered
        self._by_phase: dict[str, tuple[Component, ...]] = {
            phase: tuple(component for component in ordered if component.phase == phase)
            for phase in _COMPONENT_PHASES
        }
        self._before_substep_component = substep_component

    def phase(self, phase: ComponentPhase) -> tuple[Component, ...]:
        """Return the phase's components in stable execution order."""
        if phase not in _COMPONENT_PHASES:
            raise ValueError(
                f"unknown component phase {phase!r}; expected one of "
                f"{sorted(_COMPONENT_PHASES)}"
            )
        return self._by_phase[phase]

    def lifecycle(self) -> tuple[Component, ...]:
        """Return every component in the shared reset/close execution order."""
        return self._ordered

    def before_substep(self) -> Component | None:
        """Return the single component that declares ``before_substep``, if any."""
        return self._before_substep_component

    def before_reset(self) -> tuple[Component, ...]:
        """Return the pre-reset writers in shared lifecycle order."""
        return tuple(
            component
            for component in self._ordered
            if callable(getattr(component, "before_reset", None))
        )

    def __len__(self) -> int:
        return len(self._ordered)
