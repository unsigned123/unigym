"""Bounded action-write trace, guarded writer and write policy.

Effective action-target writes are physics-changing control writes.  They are
distinct from action *value publication*: publishing ``action/raw`` or a
component-scoped value never touches the backend.  This module owns the trace
record of effective writes and the guarded writer the runner exposes as
``RunnerContext.action_writer``.

The writer is phase-guarded, records one bounded stamp per call and applies the
configured write policy (``last_wins`` by default, or ``strict_disjoint``).
Shape, dtype and range validation stays with the backend, which owns the
target buffers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import numpy as np

from unigym.backend_contract import Backend, EnvIds
from unigym.components.base import ComponentPhase

__all__ = [
    "ActionConflictError",
    "ActionTargetKey",
    "ActionTrace",
    "ActionWriteContextError",
    "ActionWriteHook",
    "ActionWriteMethod",
    "ActionWritePhaseError",
    "ActionWritePolicy",
    "ActionWriteRecorder",
    "ActionWriteResult",
    "ActionWriteStamp",
    "ActionWriter",
    "BoundActionWriter",
    "WritePolicy",
]

#: One effective action-target identity: ``(articulation, joint)``.
ActionTargetKey: TypeAlias = tuple[str, str]

#: The backend action-target verbs the guarded writer mirrors.
ActionWriteMethod: TypeAlias = Literal[
    "write_native_joint_position_target",
    "write_native_joint_velocity_target",
    "write_native_joint_torque_target",
    "write_soft_joint_torque",
]

#: The two hooks allowed to perform an effective action write.
ActionWriteHook: TypeAlias = Literal["on_tick", "before_substep"]

#: The debug-only outcome of one effective-write call.
ActionWriteResult: TypeAlias = Literal["ok", "conflict", "phase_rejected"]

#: The run's cross-component action-target write policy.
ActionWritePolicy: TypeAlias = Literal["last_wins", "strict_disjoint"]
WritePolicy: TypeAlias = ActionWritePolicy

_ACTION_WRITE_METHODS: frozenset[str] = frozenset(
    {
        "write_native_joint_position_target",
        "write_native_joint_velocity_target",
        "write_native_joint_torque_target",
        "write_soft_joint_torque",
    }
)
_ACTION_WRITE_HOOKS: frozenset[str] = frozenset({"on_tick", "before_substep"})
_ACTION_WRITE_RESULTS: frozenset[str] = frozenset({"ok", "conflict", "phase_rejected"})
_ACTION_WRITE_POLICIES: frozenset[str] = frozenset({"last_wins", "strict_disjoint"})


class ActionWriteContextError(RuntimeError):
    """An action write was attempted outside an active runner binding."""


class ActionWritePhaseError(RuntimeError):
    """An action write was attempted from a hook that may not write targets."""


class ActionConflictError(RuntimeError):
    """Two different components wrote the same action target in strict mode."""


def _require_non_negative_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative int, got {value!r}")
    return value


def _require_non_empty_str(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty str, got {value!r}")
    return value


def _require_joint_names(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, tuple):
        raise TypeError(
            "ActionWriteStamp.joint_names must be a tuple of non-empty str, "
            f"got {type(value).__name__}"
        )
    for name in value:
        _require_non_empty_str(name, field="ActionWriteStamp.joint_names entry")
    if not value:
        raise ValueError("ActionWriteStamp.joint_names must name at least one joint")
    return value


def _require_env_ids(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, tuple):
        raise TypeError(
            "ActionWriteStamp.env_ids must be a tuple[int, ...] or None, "
            f"got {type(value).__name__}"
        )
    seen: set[int] = set()
    for env_id in value:
        _require_non_negative_int(env_id, field="ActionWriteStamp.env_ids entry")
        if env_id in seen:
            raise ValueError(f"ActionWriteStamp.env_ids must be duplicate-free, got {value!r}")
        seen.add(env_id)
    return value


@dataclass(frozen=True, slots=True)
class ActionWriteStamp:
    """One immutable debug record for one effective action-target call.

    A stamp describes what the writer forwarded (``result="ok"``), what it
    rejected for phase/binding (``result="phase_rejected"``) or what strict
    mode refused as a cross-component conflict (``result="conflict"``).  It is
    diagnostic data; it is never a value channel or a hook return value.
    """

    sequence: int
    component: str
    tick: int
    hook: ActionWriteHook
    phase: ComponentPhase
    method: ActionWriteMethod
    articulation: str
    joint_names: tuple[str, ...]
    env_ids: tuple[int, ...] | None
    result: ActionWriteResult

    def __post_init__(self) -> None:
        _require_non_negative_int(self.sequence, field="ActionWriteStamp.sequence")
        _require_non_empty_str(self.component, field="ActionWriteStamp.component")
        _require_non_negative_int(self.tick, field="ActionWriteStamp.tick")
        if self.hook not in _ACTION_WRITE_HOOKS:
            raise ValueError(
                f"ActionWriteStamp.hook must be one of {sorted(_ACTION_WRITE_HOOKS)}, "
                f"got {self.hook!r}"
            )
        if self.phase not in ("before_step", "after_step"):
            raise ValueError(
                "ActionWriteStamp.phase must be 'before_step' or 'after_step', "
                f"got {self.phase!r}"
            )
        if self.method not in _ACTION_WRITE_METHODS:
            raise ValueError(
                f"ActionWriteStamp.method must be one of {sorted(_ACTION_WRITE_METHODS)}, "
                f"got {self.method!r}"
            )
        _require_non_empty_str(self.articulation, field="ActionWriteStamp.articulation")
        _require_joint_names(self.joint_names)
        _require_env_ids(self.env_ids)
        if self.result not in _ACTION_WRITE_RESULTS:
            raise ValueError(
                f"ActionWriteStamp.result must be one of {sorted(_ACTION_WRITE_RESULTS)}, "
                f"got {self.result!r}"
            )


class ActionTrace:
    """A bounded, debug-only chronological trace of effective action writes.

    The trace keeps at most ``limit`` most-recent stamps.  Recording after the
    limit drops the oldest stamp; sequence numbers keep increasing so a consumer
    can detect the gap.  ``clear`` drops retained stamps without resetting the
    sequence counter.  The trace never feeds values back into the runner.
    """

    def __init__(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"ActionTrace.limit must be an int >= 1, got {limit!r}")
        self._limit = limit
        self._next_sequence = 0
        self._stamps: deque[ActionWriteStamp] = deque(maxlen=limit)

    @property
    def limit(self) -> int:
        """The maximum number of retained stamps."""
        return self._limit

    @property
    def stamps(self) -> tuple[ActionWriteStamp, ...]:
        """Retained stamps in chronological order."""
        return tuple(self._stamps)

    def record(
        self,
        *,
        component: str,
        tick: int,
        hook: ActionWriteHook,
        phase: ComponentPhase,
        method: ActionWriteMethod,
        articulation: str,
        joint_names: tuple[str, ...],
        env_ids: tuple[int, ...] | None,
        result: ActionWriteResult,
    ) -> ActionWriteStamp:
        """Stamp one effective-write call and return the recorded debug record."""
        stamp = ActionWriteStamp(
            sequence=self._next_sequence,
            component=component,
            tick=tick,
            hook=hook,
            phase=phase,
            method=method,
            articulation=articulation,
            joint_names=joint_names,
            env_ids=env_ids,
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


@runtime_checkable
class ActionWriter(Protocol):
    """The sanctioned effective action-target write path.

    It mirrors the backend's four action-target verbs so the built-in action
    component and external components share one guarded path.  A call outside
    the active component hook raises :class:`ActionWriteContextError`; a call
    from an illegal hook raises :class:`ActionWritePhaseError`.
    """

    def write_native_joint_position_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: np.ndarray,
    ) -> None:
        """Write native joint position targets for the selected envs."""
        ...

    def write_native_joint_velocity_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        velocity: np.ndarray,
    ) -> None:
        """Write native joint velocity targets for the selected envs."""
        ...

    def write_native_joint_torque_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: np.ndarray,
    ) -> None:
        """Write native joint torque targets for the selected envs."""
        ...

    def write_soft_joint_torque(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: np.ndarray,
    ) -> None:
        """Write software-PD joint torques for the selected envs."""
        ...


class ActionWriteRecorder:
    """Runner-owned recorder behind one bound :class:`ActionWriter` facade.

    The runner calls :meth:`bind` before a writing hook and :meth:`unbind` in a
    ``finally``.  :meth:`begin_tick` resets the per-tick strict-write table.
    """

    def __init__(
        self,
        backend: Backend,
        *,
        policy: ActionWritePolicy = "last_wins",
        trace: ActionTrace | None = None,
    ) -> None:
        if not isinstance(backend, Backend):
            raise TypeError(
                "ActionWriteRecorder backend must be a Backend, got " f"{type(backend).__name__}"
            )
        if policy not in _ACTION_WRITE_POLICIES:
            raise ValueError(
                f"ActionWriteRecorder policy must be one of "
                f"{sorted(_ACTION_WRITE_POLICIES)}, got {policy!r}"
            )
        if trace is not None and not isinstance(trace, ActionTrace):
            raise TypeError(
                "ActionWriteRecorder trace must be an ActionTrace or None, got "
                f"{type(trace).__name__}"
            )
        self._backend = backend
        self._policy: ActionWritePolicy = policy
        self._trace = trace
        self._binding: tuple[str, int, ActionWriteHook, ComponentPhase] | None = None
        self._written: dict[ActionTargetKey, tuple[str, ActionWriteHook]] = {}

    @property
    def policy(self) -> ActionWritePolicy:
        """The configured cross-component action-target policy."""
        return self._policy

    @property
    def binding(self) -> tuple[str, int, ActionWriteHook, ComponentPhase] | None:
        """The active ``(component, tick, hook, phase)`` binding, or ``None``."""
        return self._binding

    def bind(
        self,
        component: str,
        tick: int,
        hook: ActionWriteHook,
        phase: ComponentPhase,
    ) -> None:
        """Bind the writer to the current component hook."""
        if hook not in _ACTION_WRITE_HOOKS:
            raise ValueError(
                f"ActionWriteRecorder hook must be one of {sorted(_ACTION_WRITE_HOOKS)}, "
                f"got {hook!r}"
            )
        if phase not in ("before_step", "after_step"):
            raise ValueError(
                "ActionWriteRecorder phase must be 'before_step' or 'after_step', " f"got {phase!r}"
            )
        self._binding = (
            _require_non_empty_str(component, field="ActionWriteRecorder component"),
            _require_non_negative_int(tick, field="ActionWriteRecorder tick"),
            hook,
            phase,
        )

    def unbind(self) -> None:
        """Clear the active hook binding."""
        self._binding = None

    def begin_tick(self) -> None:
        """Reset the strict per-tick target table."""
        self._written.clear()

    def _phase_allowed(self, hook: ActionWriteHook, phase: ComponentPhase) -> bool:
        return phase == "before_step" and hook in _ACTION_WRITE_HOOKS

    def _record(
        self,
        *,
        component: str,
        tick: int,
        hook: ActionWriteHook,
        phase: ComponentPhase,
        method: ActionWriteMethod,
        articulation: str,
        joint_names: tuple[str, ...],
        env_ids: tuple[int, ...] | None,
        result: ActionWriteResult,
    ) -> None:
        trace = self._trace
        if trace is None:
            return
        trace.record(
            component=component,
            tick=tick,
            hook=hook,
            phase=phase,
            method=method,
            articulation=articulation,
            joint_names=joint_names,
            env_ids=env_ids,
            result=result,
        )

    def write(
        self,
        method: ActionWriteMethod,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        values: np.ndarray,
    ) -> None:
        """Guard, trace and forward one effective action-target write."""
        binding = self._binding
        if binding is None:
            raise ActionWriteContextError(
                "action writes are only valid during a bound before_step/"
                "before_substep component hook; the action writer is unbound"
            )
        component, tick, hook, phase = binding
        articulation_name = _require_non_empty_str(articulation, field="action write articulation")
        names = tuple(joint_names)
        stamp_env_ids = _normalize_trace_env_ids(env_ids)
        if not self._phase_allowed(hook, phase):
            self._record(
                component=component,
                tick=tick,
                hook=hook,
                phase=phase,
                method=method,
                articulation=articulation_name,
                joint_names=names,
                env_ids=stamp_env_ids,
                result="phase_rejected",
            )
            raise ActionWritePhaseError(
                f"component {component!r} may not write action targets from "
                f"hook {hook!r} in phase {phase!r}; only before_step on_tick or "
                "before_substep may write"
            )
        if self._policy == "strict_disjoint":
            conflict = self._find_conflict(component, articulation_name, names)
            if conflict is not None:
                target, first_component = conflict
                self._record(
                    component=component,
                    tick=tick,
                    hook=hook,
                    phase=phase,
                    method=method,
                    articulation=articulation_name,
                    joint_names=names,
                    env_ids=stamp_env_ids,
                    result="conflict",
                )
                raise ActionConflictError(
                    f"strict action-target conflict at tick {tick}: target "
                    f"{target!r} was first written by {first_component!r} and "
                    f"is now written by {component!r} via {method} "
                    f"(hook {hook})"
                )
        getattr(self._backend, method)(
            env_ids,
            articulation_name,
            names,
            values,
        )
        self._record(
            component=component,
            tick=tick,
            hook=hook,
            phase=phase,
            method=method,
            articulation=articulation_name,
            joint_names=names,
            env_ids=stamp_env_ids,
            result="ok",
        )
        for joint in names:
            self._written[(articulation_name, joint)] = (component, hook)

    def _find_conflict(
        self,
        component: str,
        articulation: str,
        joint_names: tuple[str, ...],
    ) -> tuple[ActionTargetKey, str] | None:
        for joint in joint_names:
            target = (articulation, joint)
            previous = self._written.get(target)
            if previous is not None and previous[0] != component:
                return target, previous[0]
        return None


def _normalize_trace_env_ids(
    env_ids: EnvIds | Sequence[int] | None,
) -> tuple[int, ...] | None:
    """Return an immutable trace selection without reordering the write."""
    if env_ids is None:
        return None
    if isinstance(env_ids, np.ndarray):
        return tuple(int(env_id) for env_id in env_ids.reshape(-1).tolist())
    try:
        return tuple(int(env_id) for env_id in env_ids)
    except TypeError:
        return tuple(int(env_id) for env_id in np.asarray(env_ids).reshape(-1).tolist())


class BoundActionWriter:
    """The frozen facade stored on :class:`RunnerContext`.

    It delegates to one runner-owned :class:`ActionWriteRecorder`; the recorder
    holds the current hook binding.  A retained facade therefore still rejects
    calls made outside its hook.
    """

    __slots__ = ("_recorder",)

    def __init__(self, recorder: ActionWriteRecorder) -> None:
        if not isinstance(recorder, ActionWriteRecorder):
            raise TypeError(
                "BoundActionWriter recorder must be an ActionWriteRecorder, got "
                f"{type(recorder).__name__}"
            )
        self._recorder = recorder

    def write_native_joint_position_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: np.ndarray,
    ) -> None:
        """Write native joint position targets through the recorder."""
        self._recorder.write(
            "write_native_joint_position_target",
            env_ids,
            articulation,
            joint_names,
            position,
        )

    def write_native_joint_velocity_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        velocity: np.ndarray,
    ) -> None:
        """Write native joint velocity targets through the recorder."""
        self._recorder.write(
            "write_native_joint_velocity_target",
            env_ids,
            articulation,
            joint_names,
            velocity,
        )

    def write_native_joint_torque_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: np.ndarray,
    ) -> None:
        """Write native joint torque targets through the recorder."""
        self._recorder.write(
            "write_native_joint_torque_target",
            env_ids,
            articulation,
            joint_names,
            torque,
        )

    def write_soft_joint_torque(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: np.ndarray,
    ) -> None:
        """Write software-PD joint torques through the recorder."""
        self._recorder.write(
            "write_soft_joint_torque",
            env_ids,
            articulation,
            joint_names,
            torque,
        )
