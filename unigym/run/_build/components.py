"""Build the component pipeline for one sync run over a neutral ``Backend``.

This module is the C6 cutover seam: it turns the already-resolved build facts
into the three runtime components (action, observation, output) plus the two
transitional helpers the neutral backend needs (the reset state writer and the
explicit command producer).  It constructs no ``Env`` layer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from unigym.backend_contract import Backend
from unigym.components.action import ControlActionComponent
from unigym.components.base import Component, ComponentPhase, RunnerContext
from unigym.components.observation import BackendObservationComponent
from unigym.components.output import (
    OBS_COLLECT_VALUE,
    TERMINATION_DUE_VALUE,
)
from unigym._typing import JsonValue
from unigym.evaluation import EnvView, EvalContext
from unigym.runtime.actions import NamedAction, OrderedActionGroup
from unigym.scenes.articulation import resolve_spawn_quat
from unigym.terminations import TerminationGroup

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.commands.base import CommandSampler
    from unigym.observation import ObsSnapshot, ObservationRegistry
    from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime

__all__ = [
    "AdapterObservationComponent",
    "BackendResetComponent",
    "TerminationComponent",
    "SamplerCommandComponent",
    "build_adapter_env",
    "build_component_pipeline",
    "build_external_pipeline",
]


class AdapterActionSource:
    """The build-owned adapter source with an after-step observation update."""

    def __init__(self, adapter: Adapter) -> None:
        self._adapter = adapter
        self._obs_frame: torch.Tensor | None = None
        self._collect_frame: torch.Tensor | None = None

    @property
    def obs_frame(self) -> torch.Tensor | None:
        """The latest adapter input frame, or ``None`` before the first update."""
        return self._obs_frame

    @property
    def collect_frame(self) -> torch.Tensor | None:
        """The latest dataset-facing frame (``compute_obs_collect`` result)."""
        return self._collect_frame

    def act(self, ctx: RunnerContext) -> torch.Tensor | None:
        del ctx
        return self._adapter.act(self._obs_frame)

    def postprocess(
        self,
        raw: torch.Tensor | None,
        ctx: RunnerContext,
    ) -> Sequence[NamedAction]:
        del ctx
        if raw is None:
            return ()
        return self._adapter.postprocess_action(raw)

    def on_reset(self, ctx: RunnerContext) -> None:
        ids = torch.tensor(ctx.env_ids, dtype=torch.int64, device=ctx.value_store.device)
        self._adapter.on_reset(ids)

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx

    def update_observation(
        self,
        *,
        snapshot: ObsSnapshot,
        env: _AdapterEnv,
    ) -> None:
        """Recompute the adapter input/collect frames from one observation."""
        self._obs_frame = self._adapter.compute_obs(snapshot, env)
        self._collect_frame = self._adapter.compute_obs_collect(
            self._obs_frame, snapshot, env
        )


class _AdapterEnv:
    """The narrow adapter env face (num_envs/device/obs), never an Env layer."""

    def __init__(self, backend: Backend, registry: ObservationRegistry) -> None:
        self.num_envs = backend.settings.num_envs
        self.device = "cpu"
        self.obs = registry


def build_adapter_env(
    backend: Backend,
    observation: BackendObservationComponent,
) -> _AdapterEnv:
    """The narrow adapter env face for one built observation component."""
    return _AdapterEnv(backend, observation.obs)


class AdapterObservationComponent:
    """Recompute the adapter observation frames after the observation phase."""

    name = "action:observation"
    phase: ComponentPhase = "after_step"
    priority = 900

    def __init__(
        self,
        *,
        source: AdapterActionSource,
        observation: BackendObservationComponent,
    ) -> None:
        self._source = source
        self._observation = observation

    def on_tick(self, ctx: RunnerContext) -> None:
        registry = self._observation.obs
        self._source.update_observation(
            snapshot=registry.snapshot(),
            env=_AdapterEnv(ctx.backend, registry),
        )
        publisher = ctx.value_store.publisher(self.name)
        collect_frame = self._source.collect_frame
        if collect_frame is None:
            publisher.clear(OBS_COLLECT_VALUE)
        else:
            publisher.publish(OBS_COLLECT_VALUE, collect_frame)

    def on_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


class _SamplerCommandState:
    """The sampler-backed command producer (reset/update lifecycle)."""

    def __init__(self, sampler: CommandSampler, policy_dt: float) -> None:
        self._sampler = sampler
        self._policy_dt = float(policy_dt)
        self._cmd: torch.Tensor | None = None

    def command(self, ctx: RunnerContext) -> torch.Tensor | None:
        cmd = self._cmd
        if cmd is None:
            raise RuntimeError("command sampler produced no initial command buffer")
        self._cmd = self._sampler.update(self._policy_dt, cmd)
        return self._cmd

    def reset(self, ctx: RunnerContext) -> torch.Tensor | None:
        ids = torch.tensor(ctx.env_ids, dtype=torch.int64, device=ctx.value_store.device)
        self._cmd = self._sampler.reset(ids)
        return self._cmd

    def episode_end(self, env_ids: tuple[int, ...]) -> None:
        ids = torch.tensor(env_ids, dtype=torch.int64, device=self._sampler.cmd.device)
        self._sampler.on_episode_end(ids, {})


class _AdapterCommandState:
    """The self-commanding adapter producer (``last_command`` after ``act``)."""

    def __init__(self, adapter: Adapter) -> None:
        self._adapter = adapter

    def command(self, ctx: RunnerContext) -> torch.Tensor | None:
        del ctx
        last = getattr(self._adapter, "last_command", None)
        if last is None:
            raise RuntimeError(
                f"adapter {type(self._adapter).__name__!r} generates commands but "
                "published no last_command"
            )
        return last

    def reset(self, ctx: RunnerContext) -> torch.Tensor | None:
        del ctx
        return None

    def episode_end(self, env_ids: tuple[int, ...]) -> None:
        del env_ids


class SamplerCommandComponent:
    """Publish the explicit command value after the engine step.

    The component runs in ``after_step`` above the observation component so
    ``obs/command`` and the output record see the post-update command, exactly
    like the legacy loop.  It owns the ``action/command`` name through the
    action-owned publisher; no command source means the value stays absent.
    """

    name = "action:command"
    phase: ComponentPhase = "after_step"
    priority = 1100

    def __init__(self, *, source: _SamplerCommandState | _AdapterCommandState) -> None:
        self._source = source

    def on_tick(self, ctx: RunnerContext) -> None:
        self._publish(ctx, self._source.command(ctx))

    def on_reset(self, ctx: RunnerContext) -> None:
        command = self._source.reset(ctx)
        if command is not None:
            self._publish(ctx, command)

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx

    def episode_end(self, env_ids: tuple[int, ...]) -> None:
        """Forward the episode-end hook to the sampler/adaptor source."""
        self._source.episode_end(env_ids)

    def _publish(self, ctx: RunnerContext, command: torch.Tensor | None) -> None:
        publisher = ctx.value_store.publisher("action")
        if command is None:
            publisher.clear("action/command")
        else:
            publisher.publish("action/command", command)


class BackendResetComponent:
    """Write the declared root/joint reset state before the backend reset.

    This is the transitional reset writer for C6.  The runner still owns the
    canonical ``backend.on_reset``; this component writes the spawn and q0
    state first, preserving the neutral reset semantics without an ``Env``.
    """

    name = "reset"
    phase: ComponentPhase = "before_step"
    priority = 10000

    def __init__(self, *, articulations: Mapping[str, ArticulationRuntime]) -> None:
        self._articulations = dict(articulations)

    def on_tick(self, ctx: RunnerContext) -> None:
        del ctx

    def before_reset(self, ctx: RunnerContext) -> None:
        ids = np.asarray(ctx.env_ids, dtype=np.int64)
        if ids.size == 0:
            return
        zeros = np.zeros((ids.size, 3), dtype=np.float64)
        for name, articulation in self._articulations.items():
            spawn = articulation.spawn or {}
            raw_pos = spawn.get("pos", (0.0, 0.0, 0.0))
            pos = np.asarray(raw_pos, dtype=np.float64)
            if pos.shape != (3,):
                raise ValueError(
                    f"articulation {name!r} spawn.pos must be a 3-vector, got {pos!r}"
                )
            spawn_quat = np.asarray(
                resolve_spawn_quat(spawn, default_yaw=0.0), dtype=np.float64
            )
            if articulation.root == "free":
                ctx.backend.write_root_state(
                    ids,
                    name,
                    np.repeat(pos[None, :], ids.size, axis=0),
                    np.repeat(spawn_quat[None, :], ids.size, axis=0),
                    zeros,
                    zeros,
                )
            q0 = articulation.q0
            if q0 is None:  # pragma: no cover - construction invariant
                raise RuntimeError(f"articulation {name!r} has no q0")
            q0_values = q0.detach().to("cpu", torch.float64).numpy()
            ctx.backend.write_articulation_joint_state(
                ids,
                name,
                articulation.joint_names,
                np.repeat(q0_values[None, :], ids.size, axis=0),
                np.zeros((ids.size, len(articulation.joint_names)), dtype=np.float64),
            )

    def on_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


class TerminationComponent:
    """Evaluate the live termination group and publish runtime facts.

    The component runs after the observation component (fresh values) and
    before the output components, so output sees the tick's alive/term metrics
    and any reset-on-termination due facts.  It is the transitional C8
    termination owner: the future Condition/Reset slice replaces it with
    condition events plus the runner's reset policy.
    """

    name = "termination"
    phase: ComponentPhase = "after_step"
    priority = 500

    def __init__(
        self,
        *,
        term_group: TerminationGroup | None,
        observation: BackendObservationComponent,
        adapter_source: AdapterActionSource,
        controls: Sequence[ControlRuntime],
        articulations: Mapping[str, ArticulationRuntime],
        reset_on_termination: bool,
        num_envs: int,
        device: str,
    ) -> None:
        self._term_group = term_group
        self._observation = observation
        self._adapter_source = adapter_source
        self._controls = {
            (control.articulation, control.name): control for control in controls
        }
        self._articulations = dict(articulations)
        self._reset_on_termination = bool(reset_on_termination)
        self._num_envs = int(num_envs)
        self._device = str(device)
        self._pending_due: tuple[int, ...] = ()
        self._view: EnvView | None = None

    def on_tick(self, ctx: RunnerContext) -> None:
        """Compute the term mask and publish runtime/output facts."""
        self._close_view()
        registry = self._observation.obs
        snapshot = registry.snapshot()
        record = dict(registry.record())
        view = EnvView(
            record=record,
            obs=snapshot,
            env_id=None,
            num_envs=self._num_envs,
            device=self._device,
            backend=str(ctx.backend.settings.name),
            articulations=self._articulations,
            controls=self._controls,
        )
        detail: dict[str, torch.Tensor] = {}
        terminated = torch.zeros(self._num_envs, dtype=torch.bool)
        if self._term_group is not None:
            eval_ctx = EvalContext(env=view, t=ctx.tick)
            detail = self._term_group.check_detail(eval_ctx)
            combined = self._term_group.combine(detail)
            if combined is not None:
                terminated = combined
        obs_frame = self._observation_frame(snapshot)
        alive = (~terminated) & torch.isfinite(obs_frame).all(dim=-1)
        term_metrics: dict[str, JsonValue] = {
            "terminated": float(terminated.float().mean()),
            "fallen": float(terminated.float().mean()),
        }
        if len(detail) > 1:
            for name, mask in detail.items():
                term_metrics[f"term_{name}"] = float(mask.float().mean())
        publisher = ctx.value_store.publisher("termination")
        publisher.publish("runtime/alive", alive.to(torch.float32))
        publisher.publish("runtime/term_metrics", term_metrics)
        publisher.publish(
            "runtime/reset_state",
            [
                {"reset_index": 0, "reset_valid": None, "reset_reason": None}
                for _ in range(self._num_envs)
            ],
        )
        due: tuple[int, ...] = ()
        if self._reset_on_termination:
            due = tuple(
                env_id
                for env_id in range(self._num_envs)
                if bool(terminated[env_id])
            )
            if due:
                ctx.value_store.emit(
                    "termination",
                    TERMINATION_DUE_VALUE,
                    {"env_ids": list(due), "tick": int(ctx.tick)},
                    env_ids=due,
                )
        self._pending_due = due
        self._view = view

    def due_requests(self) -> Sequence[int]:
        """Return this tick's reset-on-termination ids once."""
        due = self._pending_due
        self._pending_due = ()
        return due

    def on_reset(self, ctx: RunnerContext) -> None:
        """Close the per-tick evaluation view after the reset."""
        del ctx
        self._close_view()

    def on_close(self, ctx: RunnerContext) -> None:
        """Close the last evaluation view."""
        del ctx
        self._close_view()

    def _observation_frame(self, snapshot: ObsSnapshot) -> torch.Tensor:
        frame = self._adapter_source.obs_frame
        if frame is not None:
            return frame
        values = tuple(snapshot.values.values())
        if values:
            return values[0]
        return torch.zeros(self._num_envs, 0)

    def _close_view(self) -> None:
        view = self._view
        if view is not None:
            view.close()
            self._view = None


@dataclass(frozen=True)
class _Pipeline:
    components: tuple[Component, ...]
    outputs: tuple[Component, ...]


def build_component_pipeline(
    *,
    backend: Backend,
    articulations: Mapping[str, ArticulationRuntime],
    controls: Sequence[ControlRuntime],
    action_groups: Sequence[OrderedActionGroup],
    observation_component: BackendObservationComponent,
    adapter: Adapter | None,
    sampler: CommandSampler | None,
    policy_dt: float,
    decimation: int,
    pd_gains: Mapping[tuple[str, str], tuple[float, float]],
    outputs: Sequence[Component],
    term_group: TerminationGroup | None,
    reset_on_termination: bool,
    device: str = "cpu",
) -> _Pipeline:
    """Construct the built-in action/observation/output component stack."""
    num_envs = backend.settings.num_envs
    if adapter is None:
        raise RuntimeError("the component pipeline requires an adapter")
    source = AdapterActionSource(adapter)
    action = ControlActionComponent(
        controls={(control.articulation, control.name): control for control in controls},
        action_groups=action_groups,
        source=source,
        decimation=decimation,
        pd_gains=pd_gains,
    )
    adapter_observation = AdapterObservationComponent(
        source=source,
        observation=observation_component,
    )
    command: SamplerCommandComponent | None = None
    if sampler is not None:
        command = SamplerCommandComponent(
            source=_SamplerCommandState(sampler, policy_dt)
        )
    elif bool(getattr(adapter, "generates_command", False)):
        command = SamplerCommandComponent(source=_AdapterCommandState(adapter))
    termination = TerminationComponent(
        term_group=term_group,
        observation=observation_component,
        adapter_source=source,
        controls=controls,
        articulations=articulations,
        reset_on_termination=reset_on_termination,
        num_envs=num_envs,
        device=device,
    )
    reset = BackendResetComponent(articulations=articulations)
    components: list[Component] = [reset, action, observation_component]
    if command is not None:
        components.append(command)
    components.append(adapter_observation)
    components.append(termination)
    components.extend(outputs)
    return _Pipeline(components=tuple(components), outputs=tuple(outputs))


class _ExternalActionSource:
    """A placeholder action source for the caller-driven external runner.

    The external runner always supplies its tick actions through the action
    owner's override hook, so this source is never asked to act.
    """

    def act(self, ctx: RunnerContext) -> torch.Tensor | None:
        del ctx
        raise RuntimeError(
            "the external runner has no policy source; pass actions to "
            "ExternalRunner.step(actions)"
        )

    def postprocess(
        self,
        raw: torch.Tensor | None,
        ctx: RunnerContext,
    ) -> Sequence[NamedAction]:
        del raw, ctx
        return ()

    def on_reset(self, ctx: RunnerContext) -> None:
        del ctx

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx


def build_external_pipeline(
    *,
    articulations: Mapping[str, ArticulationRuntime],
    controls: Sequence[ControlRuntime],
    action_groups: Sequence[OrderedActionGroup],
    observation_component: BackendObservationComponent,
    decimation: int,
    pd_gains: Mapping[tuple[str, str], tuple[float, float]],
) -> tuple[Component, ...]:
    """Build the no-output component stack for a caller-driven external run."""
    action = ControlActionComponent(
        controls={(control.articulation, control.name): control for control in controls},
        action_groups=action_groups,
        source=_ExternalActionSource(),
        decimation=decimation,
        pd_gains=pd_gains,
    )
    reset = BackendResetComponent(articulations=articulations)
    return (reset, action, observation_component)
