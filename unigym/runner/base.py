"""Runner protocol data types (R0/R2: single-step results + the protocol).

``StepResult`` is what one policy tick produces.  ``SyncRunner.tick()``
returns it; ``SyncRunner.run()`` is the loop around it.  The fields are a
verbatim mapping of the values the engine already computes per tick -- no
new semantics, no extra RNG.

``Runner`` is the structural contract every driver implements:
four methods only, no ownership of the borrowed env.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import torch

if TYPE_CHECKING:
    from unigym.env.obs import ObsSnapshot
    from unigym.runtime.actions import NamedAction
    from unigym.values import ValueSnapshot


Record = Mapping[str, torch.Tensor]
"""Canonical record values are tensors; no non-tensor payload is admitted."""


@dataclass
class StepResult:
    """One policy tick's product (see module docstring)."""

    t: int
    obs: ObsSnapshot
    record: Record
    reset_env_ids: torch.Tensor
    terminated: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class ComponentStepResult:
    """The values-centric product of one component phase-loop tick.

    This is the transitional result of the ComponentRunner path.  The legacy
    :class:`StepResult` stays on the ``SyncRunner``/``EnvBackend`` path until
    the C6 cutover; new code consumes observations, actions and records from
    the value store instead of per-tick adapter objects.
    """

    t: int
    values: ValueSnapshot
    reset_env_ids: tuple[int, ...]
    stopped: bool = False


@runtime_checkable
class Runner(Protocol):
    """Time/control-flow owner of one constructed run.

    A runner *borrows* the live env: it never closes it.  The four methods
    are the whole contract; new drivers compose them instead of extending
    this protocol.
    """

    def tick(
        self,
        actions_override: Sequence[NamedAction] | None = None,
    ) -> StepResult | ComponentStepResult:
        """Advance exactly one policy tick.

        Args:
            actions_override: Optional external-driver action sequence.  When
                supplied the adapter forward/postprocess is skipped and the
                self-describing actions go straight to the env step; ``None``
                runs the adapter-driven path.
        """
        ...

    def run(self, stop_when: Callable[[], bool] | None = None) -> dict | None:
        """Drive ticks until the run ends; return the sink summary."""
        ...

    def reset(
        self, env_ids: Sequence[int] | torch.Tensor | None = None
    ) -> StepResult | ComponentStepResult:
        """Reset the named envs (all when None); ids may be a 1-D int tensor."""
        ...

    def close(self) -> None:
        """Stop the runner's loop/thread; does not close the instance."""
        ...

    @property
    def ticks_done(self) -> int:
        """Number of policy ticks completed so far (public clock read)."""
        ...
