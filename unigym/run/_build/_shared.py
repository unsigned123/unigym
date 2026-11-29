"""The run-layer env composition protocol used by the private build package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Protocol

    from unigym.camera import CameraSet
    from unigym.env.backends.base import EnvBackend
    from unigym.env.native import NativeHandle
    from unigym.runtime.actions import OrderedActionGroup

    class RunEnv(EnvBackend, Protocol):
        """Env backend plus the run-layer wiring and snapshot faces.

        ``adapter_groups`` (policy ownership) and ``adapter_joint_targets``
        (the joint -> kind validation partition) are stamped by
        :func:`build_live`; the snapshot/restore pair is the rewind face (all
        registered backends implement it, and rewind gates on the SNAPSHOT
        trait before use).  ``effective_action_groups`` is the consumer-side
        action table (authored groups + backend-declared prop groups); it is
        metadata for sinks/runners, never backend routing input.
        """

        adapter_groups: dict[str, tuple[tuple[str, str], ...]]
        adapter_joint_targets: dict[str, dict[tuple[str, str], str]]
        effective_action_groups: tuple[OrderedActionGroup, ...]
        declared_cameras: CameraSet

        def snapshot(self) -> object:
            """Capture the engine state for a rewind checkpoint."""
            ...

        def restore(self, state: object) -> None:
            """Restore a state captured by :meth:`snapshot`."""
            ...

        def native(self, backend: str) -> NativeHandle:
            """Return the backend's unstable native escape hatch."""
            ...
