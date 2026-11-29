"""RunInstance: the live resource bundle owned by one constructed run.

``build_instance`` returns this object; a Runner borrows it and never
closes it.  ``close()`` is idempotent and tears down the SHM bridge, any
owned recorder close hook and the env backend (the pre-split
``collect_cli`` finally path).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from unigym.capabilities.specs import backend_spec
from unigym.capabilities.traits import CANONICAL_BACKENDS, Trait
from unigym.query.errors import QueryStaleError
from unigym.sink import Sink

from .spec import RunSpec

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.camera import CameraSet
    from unigym.cameras.manager import CameraManager
    from unigym.commands.base import CommandSampler
    from unigym.contacts.manager import ContactManager
    from unigym.director import Director
    from unigym.env.backends.base import EnvBackend
    from unigym.env.native import NativeHandle
    from unigym.io.writer import ShardWriter
    from unigym.logger import DataCollectLogger
    from unigym.model import ModelSet
    from unigym.props.base import PropManager
    from unigym.query.facade import Query
    from unigym.recorder import Recorder
    from unigym.robots.base import RobotProfile
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.bridge import Bridge
    from unigym.runtime.controllers import (
        ResolvedControl,
        ResolvedControlPlan,
    )
    from unigym.runtime.rewind_providers import RewindStateProvider
    from unigym.terminations.composite import TerminationGroup
    from unigym.trace.replay import TraceReplay
    from unigym.values import ValueStore


if TYPE_CHECKING:

    class RunEnv(EnvBackend, Protocol):
        """Env backend plus the run-layer wiring and snapshot faces.

        ``adapter_groups`` (policy ownership) and ``adapter_joint_targets``
        (the joint -> kind validation partition) are stamped by
        :func:`build_instance`; the snapshot/restore pair is the rewind face
        (all registered backends implement it, and rewind gates on the
        SNAPSHOT trait before use).  ``effective_action_groups`` is the
        consumer-side action table (authored groups + backend-declared prop
        groups); it is metadata for sinks/runners, never backend routing input.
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


def _empty_providers() -> list[RewindStateProvider]:
    """Typed empty default for :attr:`RunInstance.rewind_providers`."""
    return []


@dataclass
class RunInstance:
    """Live resources of one run (env / managers / sinks / bridge)."""

    spec: RunSpec
    adapter: Adapter
    sampler: CommandSampler | None
    term_group: TerminationGroup
    env: RunEnv
    bridge: Bridge
    values: ValueStore | None = None
    recorder: Recorder | None = None
    director: Director | None = None
    sink: Sink | None = None
    writer: ShardWriter | None = None
    logger: DataCollectLogger | None = None
    replay: TraceReplay | None = None
    rewind_providers: list[RewindStateProvider] = field(default_factory=_empty_providers)
    stop_when: Callable[[], bool] | None = None
    artifacts_dir: Path | None = None
    out_dir: str | None = None
    reset_on_termination: bool = False
    query_backend: Callable[[], Callable[..., Query]] | None = field(default=None, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _query: Query | None = field(default=None, init=False, repr=False)

    @property
    def query(self) -> Query:
        """The trait-gated on-demand runtime query facade.

        The query object is created lazily on first access and reused for the
        lifetime of this live env instance.  It is not an observation channel
        and never publishes or records.

        Raises:
            NotImplementedError: The live backend does not declare the
                ``RUNTIME_QUERY`` trait (or exposes no query factory).
            QueryStaleError: This run is already closed.
        """
        if self._closed:
            raise QueryStaleError(
                f"run.query for backend {self.spec.backend!r} is stale: the run is closed"
            )
        if self._query is not None:
            return self._query
        live = self.spec.backend
        info = backend_spec(live)
        if Trait.RUNTIME_QUERY not in info.traits:
            raise NotImplementedError(
                f"backend {live!r} does not declare the RUNTIME_QUERY trait "
                f"(run.query is optional and this backend declares it absent)"
            )
        env_query = getattr(self.env, "query", None)
        if env_query is not None:
            self._query = env_query
            return env_query
        factory = self.query_backend
        if factory is None:
            raise NotImplementedError(
                f"backend {live!r} declares RUNTIME_QUERY but exposes no "
                f"env.query and composition injected no query_backend factory"
            )
        self._query = factory()(self.env)
        return self._query

    @property
    def profile(self) -> RobotProfile:
        """The env-owned robot profile (compatibility forwarding property)."""
        return self.env.profile

    @property
    def plan(self) -> ResolvedControlPlan | None:
        """The env-owned frozen control plan (compatibility property)."""
        return self.env.control_plan

    @property
    def action_groups(self) -> tuple[OrderedActionGroup, ...]:
        """The env-owned effective action table (compatibility property)."""
        return self.env.action_groups

    @property
    def camera_manager(self) -> CameraManager | None:
        """The env-owned camera manager (compatibility property)."""
        return self.env.camera_manager

    @property
    def prop_manager(self) -> PropManager | None:
        """The env-owned prop manager (compatibility property)."""
        return self.env.prop_manager

    @property
    def contact_manager(self) -> ContactManager | None:
        """The env-owned contact manager (compatibility property)."""
        return self.env.contact_manager

    @property
    def resolved_controls(self) -> tuple[ResolvedControl, ...]:
        """The frozen :class:`ResolvedControl` rows of :attr:`plan`."""
        return () if self.plan is None else tuple(self.plan.controls)

    @property
    def gated(self) -> bool:
        """True when the run carries the pause gate (``serve_pause``).

        "Paused/gated" is a run-level property, not a runner kind: the
        declaration is ``spec.bridges["serve_pause"]`` and the mechanism is
        the bridge's ``StepGate``.  This reads that declaration (the
        transient paused/stepping state is never duplicated here).
        """
        bridges = self.spec.bridges or {}
        return bool(bridges.get("serve_pause", False))

    @property
    def model(self) -> ModelSet:
        """The env-owned :class:`~unigym.model.set.ModelSet`.

        The set holds one ``ModelIR`` per policy articulation plus the
        whole-scene ``merged`` IR (``None`` when the backend has no honest
        merge).  It is forwarded from ``env.model`` (one source; no copy is
        stored here).
        """
        return self.env.model

    def native(self, backend: str) -> NativeHandle:
        """Return the live backend's unstable native escape hatch.

        Args:
            backend: A canonical backend name; it must match this run's live
                backend.  The removed ``isaaclab`` / ``isaaclab3`` aliases are
                rejected (no silent resolution).

        Returns:
            A :class:`~unigym.env.native.NativeHandle` of identity
            references (external packs only; unstable).

        Raises:
            ValueError: *backend* is not canonical, or does not match the live
                backend.
            NotImplementedError: The live backend does not declare the
                ``NATIVE_HANDLE`` trait (or exposes no native method).
        """
        live = self.spec.backend
        if not isinstance(backend, str) or backend not in CANONICAL_BACKENDS:
            raise ValueError(
                f"native(backend={backend!r}) is not a canonical backend | "
                f"hint: pass exactly one of: {', '.join(CANONICAL_BACKENDS)} "
                "(the 'isaaclab' / 'isaaclab3' aliases were removed)"
            )
        requested = backend
        if requested != live:
            raise ValueError(
                f"native(backend={backend!r}) does not match this run's live "
                f"backend {live!r} (canonical requested {requested!r})"
            )
        if Trait.NATIVE_HANDLE not in backend_spec(live).traits:
            raise NotImplementedError(
                f"backend {live!r} does not declare the NATIVE_HANDLE trait "
                f"(env.native is an external-pack-only escape hatch)"
            )
        method = getattr(self.env, "native", None)
        if not callable(method):
            raise NotImplementedError(
                f"backend {live!r} declares NATIVE_HANDLE but its env exposes "
                f"no native() method"
            )
        return self.env.native(live)

    def model_edit(self):
        """Open one global model-edit transaction on the live backend.

        Returns:
            A :class:`~unigym.model.edit.ModelEditor` bound to this run.

        Raises:
            RuntimeError: The run is closed.
            NotImplementedError: The live backend does not declare
                ``MODEL_EDIT`` (or its env exposes no ``model_edit`` method).
        """
        if self._closed:
            raise RuntimeError("RunInstance is closed: model edits need a live backend")
        live = self.spec.backend
        if Trait.MODEL_EDIT not in backend_spec(live).traits:
            raise NotImplementedError(
                f"backend {live!r} does not declare the MODEL_EDIT trait "
                f"(run.model_edit is optional and this backend declares it absent)"
            )
        method = getattr(self.env, "model_edit", None)
        if not callable(method):
            raise NotImplementedError(
                f"backend {live!r} declares MODEL_EDIT but its env exposes "
                f"no model_edit() method"
            )
        return method()

    def close(self) -> None:
        """Idempotent teardown: bridge -> recorder (if it owns one) -> env."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.bridge is not None:
                self.bridge.close()
        finally:
            try:
                close = getattr(self.recorder, "close", None)
                if callable(close):
                    close()
            finally:
                try:
                    if self._query is not None:
                        self._query.close()
                finally:
                    if self.env is not None:
                        self.env.close()
