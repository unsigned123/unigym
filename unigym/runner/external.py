"""ExternalRunner: a caller-driven component runner with no output stack.

The runner owns one neutral :class:`~unigym.backend_contract.Backend` and a
small component stack (reset writer, action owner and observation component).
It has no adapter policy clock, termination group, writer, logger or
output directory: the caller owns the command, the reset decision and every
output.

:meth:`step` supplies a ``Sequence[NamedAction]`` (and an optional command) to
the caller action component, then advances exactly one component tick.  It
never auto-resets due rows and never evaluates termination.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeAlias

import torch

from unigym.backend_contract import Backend
from unigym.components.action import CallerActionComponent
from unigym.components.base import Component
from unigym.runner.base import ComponentStepResult
from unigym.runner.sync import ComponentRunner
from unigym.values import ValueStore

if TYPE_CHECKING:
    from unigym.runtime.actions import NamedAction

ActionFn: TypeAlias = Callable[[int], Sequence["NamedAction"]]


class ExternalRunner:
    """A Runner whose clock is advanced explicitly by the caller.

    ``action_fn`` is optional and only powers :meth:`run`; a manual loop can
    drive :meth:`step` directly.  ``terminate_observers`` names the external
    components eligible for the explicit terminate notification, which the
    wrapped component runner dispatches.  The runner owns the backend through
    its component loop and closes it exactly once.
    """

    def __init__(
        self,
        backend: Backend,
        components: Sequence[Component],
        *,
        action_component: CallerActionComponent,
        action_fn: ActionFn | None = None,
        values: ValueStore | None = None,
        run_dir: str | None = None,
        terminate_observers: Sequence[Component] = (),
    ) -> None:
        if not isinstance(action_component, CallerActionComponent):
            raise TypeError(
                "ExternalRunner action_component must be a CallerActionComponent, got "
                f"{type(action_component).__name__}"
            )
        self._action_component = action_component
        self._runner = ComponentRunner(
            backend,
            components,
            total_steps=0,
            auto_reset=False,
            initial_reset=False,
            values=values,
            output_dir=None,
            run_dir=run_dir,
            terminate_observers=terminate_observers,
        )
        self.action_fn = action_fn

    @property
    def backend(self) -> Backend:
        """The backend this runner owns."""
        return self._runner.backend

    @property
    def ticks_done(self) -> int:
        """Number of completed :meth:`step` calls (resets do not advance it)."""
        return int(self._runner.ticks_done)

    def step(
        self,
        actions: Sequence[NamedAction],
        command: torch.Tensor | None = None,
    ) -> ComponentStepResult:
        """Advance one policy tick with caller-supplied named actions."""
        self._action_component.set(actions, command)
        try:
            return self._runner.tick()
        finally:
            self._action_component.clear()

    def tick(
        self,
        actions: Sequence["NamedAction"] | None = None,
    ) -> ComponentStepResult:
        """Advance one tick from explicit actions (there is no adapter path)."""
        if actions is None:
            raise RuntimeError(
                "ExternalRunner has no adapter clock: pass the tick's "
                "Sequence[NamedAction] to step(actions) or tick(actions)"
            )
        return self.step(actions)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> ComponentStepResult:
        """Reset every env (``None``) or the named rows; never advances the clock."""
        return self._runner.reset(env_ids)

    def run(self, stop_when: Callable[[], bool] | None = None) -> dict:
        """Drive ``action_fn(t)`` steps until an explicit ``stop_when`` is true."""
        if self.action_fn is None:
            raise RuntimeError(
                "ExternalRunner.run() needs an action_fn (t -> "
                "Sequence[NamedAction]); drive ExternalRunner.step(actions) "
                "yourself for a manual loop"
            )
        if stop_when is None:
            raise RuntimeError(
                "ExternalRunner.run() needs an explicit stop_when predicate; "
                "there is no built-in step budget or output terminal"
            )
        while not stop_when():
            self.step(self.action_fn(int(self.ticks_done)))
        return {}

    def close(self) -> None:
        """Close the component loop and the backend it owns."""
        self._runner.close()
