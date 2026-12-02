"""The run-layer env composition protocol used by the private build package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Protocol

    from unigym.env.backends.base import EnvBackend
    from unigym.runtime.actions import OrderedActionGroup

    class RunEnv(EnvBackend, Protocol):
        """Env backend plus the run-layer wiring and snapshot faces.

        The snapshot/restore pair is the rewind face (all registered backends
        implement it, and rewind gates on the SNAPSHOT trait before use).
        ``effective_action_groups`` is the consumer-side action table (authored
        groups + backend-declared prop groups); it is metadata for
        sinks/runners, never backend routing input.  Policy ownership
        partitions are runner-owned build metadata and are not env surface.
        """

        effective_action_groups: tuple[OrderedActionGroup, ...]
