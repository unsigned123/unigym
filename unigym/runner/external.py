"""ExternalRunner: a standalone, caller-driven env driver.

The runner borrows one :class:`~unigym.env.backends.base.EnvBackend` and owns
only the tick clock.  It has no adapter, sampler, termination, sink, writer,
logger, recorder, value store, replay or rewind stack: the caller owns the
command, the termination decision and every output.

:meth:`step` forwards a caller-supplied ``Sequence[NamedAction]`` (and an
optional command tensor) straight to ``env.step``.  It never auto-resets and
never evaluates termination; the returned :class:`StepResult` always carries
``terminated=None``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeAlias

import torch

from unigym.runner.base import StepResult

if TYPE_CHECKING:
    from unigym.env.backends.base import EnvBackend
    from unigym.runtime.actions import NamedAction

ActionFn: TypeAlias = Callable[[int], Sequence["NamedAction"]]


class ExternalRunner:
    """A Runner whose clock is advanced explicitly by the caller.

    ``action_fn`` is optional and only powers :meth:`run`; a manual loop can
    drive :meth:`step` directly.  Both the env and the output are borrowed:
    :meth:`close` is intentionally a no-op.
    """

    def __init__(
        self,
        env: EnvBackend,
        *,
        action_fn: ActionFn | None = None,
    ) -> None:
        self.env = env
        self.action_fn = action_fn
        self._tick = 0

    @property
    def ticks_done(self) -> int:
        """Number of completed :meth:`step` calls (resets do not advance it)."""
        return int(self._tick)

    def step(
        self,
        actions: Sequence[NamedAction],
        command: torch.Tensor | None = None,
    ) -> StepResult:
        """Advance one env step with caller-supplied named actions.

        The command is forwarded verbatim to ``env.step(actions, cmd=command)``.
        No reset and no termination evaluation happens here; ``due`` rows are
        reported through ``reset_env_ids`` for the caller to act on.
        """
        step = self.env.step(actions, cmd=command)
        t = int(self._tick)
        self._tick = t + 1
        return StepResult(
            t=t,
            obs=step.obs,
            record=step.record,
            reset_env_ids=step.reset_env_ids,
            terminated=None,
        )

    def tick(self, actions_override: Sequence[NamedAction] | None = None) -> StepResult:
        """Advance one tick from explicit actions (there is no adapter path)."""
        if actions_override is None:
            raise RuntimeError(
                "ExternalRunner has no adapter clock: pass the tick's "
                "Sequence[NamedAction] to tick(actions_override=...) or step(actions)"
            )
        return self.step(actions_override)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> StepResult:
        """Reset every env (``None``) or the named rows; never advances the clock."""
        if env_ids is None:
            reset_ids = self.env.reset_all()
        else:
            ids = torch.as_tensor(env_ids, dtype=torch.int64, device=self.env.device).reshape(-1)
            reset_ids = self.env.reset_envs(ids)
        return StepResult(
            t=int(self._tick),
            obs=self.env.obs.snapshot(),
            record=self.env.record(),
            reset_env_ids=reset_ids,
            terminated=None,
        )

    def run(self, stop_when: Callable[[], bool] | None = None) -> dict:
        """Drive ``action_fn(t)`` steps until an explicit ``stop_when`` is true.

        There is no sink summary: the caller owns output, so this returns an
        empty mapping.  Both ``action_fn`` and ``stop_when`` are required.
        """
        if self.action_fn is None:
            raise RuntimeError(
                "ExternalRunner.run() needs an action_fn (t -> "
                "Sequence[NamedAction]); drive ExternalRunner.step(actions) "
                "yourself for a manual loop"
            )
        if stop_when is None:
            raise RuntimeError(
                "ExternalRunner.run() needs an explicit stop_when predicate; "
                "there is no built-in step budget or sink terminal"
            )
        while not stop_when():
            self.step(self.action_fn(int(self._tick)))
        return {}

    def close(self) -> None:
        """No-op: the env is owned by ``Run`` and the caller owns output."""
