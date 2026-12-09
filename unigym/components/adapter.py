"""Adapter action and observation components.

The adapter action component owns the adapter, the latest adapter observation
frame and the latest dataset-facing collect frame.  It lowers the adapter's
joint-addressed actions through :class:`~unigym.components.action.ActionLowering`
and writes only through ``ctx.action_writer``.  The observation component
refreshes the adapter frames once per policy tick after the observation phase.

The adapter receives only the narrow :class:`AdapterEnvView` face
(``num_envs``, ``device`` and ``obs``), never an ``Env`` layer or a second
runtime context.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from unigym.adapters.base import Adapter, AdapterEnv
from unigym.backend_contract import Backend
from unigym.components.action import ActionLowering, require_payload_tensor
from unigym.components.base import ComponentPhase, RunnerContext
from unigym.components.observation import BackendObservationComponent
from unigym.components.output import OBS_COLLECT_VALUE
from unigym.observation import ObsSnapshot, ObservationRegistry
from unigym.runtime.actions import OrderedActionGroup
from unigym.runtime.controllers import ControlRuntime, ControlKey

__all__ = [
    "AdapterComponent",
    "AdapterEnvView",
    "AdapterObservationComponent",
]


class AdapterEnvView:
    """The narrow adapter env face: ``num_envs``, ``device`` and ``obs`` only.

    It is a concrete value view over one backend and observation registry, not
    an ``Env`` layer and not a second runtime context.
    """

    def __init__(
        self,
        *,
        backend: Backend,
        obs: ObservationRegistry,
        device: str | torch.device,
    ) -> None:
        """Bind the narrow face to one backend/registry and tensor device."""
        self.num_envs = backend.settings.num_envs
        self.device = str(device)
        self.obs = obs


class AdapterComponent:
    """Adapter policy observations -> guarded backend control writes.

    ``on_tick`` runs in ``before_step`` with ``priority = 0``.  The component
    owns the adapter, the latest adapter observation frame and the latest
    collect frame.  It never computes the observation frame itself; only
    :class:`AdapterObservationComponent` refreshes it after the observation
    phase.
    """

    name = "action"
    phase: ComponentPhase = "before_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        adapter: Adapter,
        controls: Mapping[ControlKey, ControlRuntime],
        action_groups: Sequence[OrderedActionGroup] = (),
        decimation: int = 1,
        pd_gains: Mapping[tuple[str, str], tuple[float, float]] | None = None,
    ) -> None:
        """Build the adapter action component; reject a non-Adapter object."""
        if not isinstance(adapter, Adapter):
            raise TypeError(
                "AdapterComponent adapter must be an Adapter, " f"got {type(adapter).__name__}"
            )
        self._adapter = adapter
        self._lowering = ActionLowering(
            controls=controls,
            action_groups=action_groups,
            decimation=decimation,
            pd_gains=pd_gains,
        )
        self._obs_frame: torch.Tensor | None = None
        self._collect_frame: torch.Tensor | None = None

    @property
    def obs_frame(self) -> torch.Tensor | None:
        """The latest adapter input frame, or ``None`` before the first update."""
        return self._obs_frame

    @property
    def collect_frame(self) -> torch.Tensor | None:
        """The latest dataset-facing frame, or ``None``."""
        return self._collect_frame

    def update_observation(
        self,
        *,
        snapshot: ObsSnapshot,
        env: AdapterEnv,
    ) -> None:
        """Recompute the adapter input/collect frames from one observation.

        This is the only caller of ``compute_obs`` and
        ``compute_obs_collect``.  It must run exactly once per policy tick
        after the observation phase.
        """
        self._obs_frame = self._adapter.compute_obs(snapshot, env)
        self._collect_frame = self._adapter.compute_obs_collect(self._obs_frame, snapshot, env)

    def on_tick(self, ctx: RunnerContext) -> None:
        """Call ``adapter.act`` on the latest frame, postprocess, lower and write."""
        self._lowering.require_capabilities(ctx.backend)
        num_envs = ctx.backend.settings.num_envs
        raw = require_payload_tensor(
            self._adapter.act(self._obs_frame),
            field="Adapter.act return",
            num_envs=num_envs,
        )
        actions = () if raw is None else self._adapter.postprocess_action(raw)
        self._lowering.apply(
            ctx,
            raw=raw,
            command=None,
            actions=actions,
            publish_command=False,
        )

    def before_substep(self, ctx: RunnerContext) -> None:
        """Rewrite software-PD torque before one engine substep."""
        self._lowering.before_substep(ctx)

    def after_reset(self, ctx: RunnerContext) -> None:
        """Clear lowered state and call ``adapter.on_reset(env_ids)``."""
        self._lowering.reset()
        ids = torch.tensor(ctx.env_ids, dtype=torch.int64, device=ctx.value_store.device)
        self._adapter.on_reset(ids)

    def on_close(self, ctx: RunnerContext) -> None:
        """The adapter has no close hook; the runner closes the backend."""
        del ctx


class AdapterObservationComponent:
    """Refresh adapter frames after the observation phase and publish collect."""

    name = "action:observation"
    phase: ComponentPhase = "after_step"
    priority = 900
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        action: AdapterComponent,
        observation: BackendObservationComponent,
    ) -> None:
        """Bind the action component and the already-built observation owner."""
        if not isinstance(action, AdapterComponent):
            raise TypeError(
                "AdapterObservationComponent action must be an AdapterComponent, "
                f"got {type(action).__name__}"
            )
        if not isinstance(observation, BackendObservationComponent):
            raise TypeError(
                "AdapterObservationComponent observation must be a "
                f"BackendObservationComponent, got {type(observation).__name__}"
            )
        self._action = action
        self._observation = observation

    def on_tick(self, ctx: RunnerContext) -> None:
        """Refresh frames from the current registry and publish ``obs_collect``."""
        registry = self._observation.obs
        self._action.update_observation(
            snapshot=registry.snapshot(),
            env=AdapterEnvView(
                backend=ctx.backend,
                obs=registry,
                device=str(ctx.value_store.device),
            ),
        )
        publisher = ctx.value_store.publisher(self.name)
        collect_frame = self._action.collect_frame
        if collect_frame is None:
            publisher.clear(OBS_COLLECT_VALUE)
        else:
            publisher.publish(OBS_COLLECT_VALUE, collect_frame)

    def after_reset(self, ctx: RunnerContext) -> None:
        """The post-reset hook has no frame work; the action reset clears state."""
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        """Release no resources."""
        del ctx
