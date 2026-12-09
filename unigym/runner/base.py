"""Runner protocol data types and the structural runner contract.

``ComponentStepResult`` is the values-centric product of one policy tick.  The
component runner returns it for both the default sync path and the caller-driven
external path; observations, actions and records are read from the value store
instead of a per-tick adapter object.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from unigym.runtime.actions import NamedAction
    from unigym.values import ValueSnapshot


@dataclass(frozen=True, slots=True)
class ComponentStepResult:
    """The values-centric product of one component phase-loop tick."""

    t: int
    values: ValueSnapshot
    reset_env_ids: tuple[int, ...]
    stopped: bool = False


@runtime_checkable
class Runner(Protocol):
    """Time/control-flow owner of one constructed run.

    A runner owns the backend lifecycle: it closes the engine it was built
    with.  The four methods are the whole contract; new drivers compose them
    instead of extending this protocol.
    """

    def tick(
        self,
        actions_override: Sequence[NamedAction] | None = None,
    ) -> ComponentStepResult:
        """Advance exactly one policy tick."""
        ...

    def run(self, stop_when: Callable[[], bool] | None = None) -> dict | None:
        """Drive ticks until the run ends; return the output summary."""
        ...

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> ComponentStepResult:
        """Reset the named envs (all when None); ids may be a 1-D int tensor."""
        ...

    def close(self) -> None:
        """Close the runner and the backend it owns."""
        ...

    @property
    def ticks_done(self) -> int:
        """Number of policy ticks completed so far (public clock read)."""
        ...
