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
from unigym.components.output import RESET_DUE_VALUE
from unigym._typing import JsonValue
from unigym.core.episode_termination import Termination
from unigym.evaluation import EnvStepContext, EnvView, EvalContext
from unigym.runtime.actions import NamedAction, OrderedActionConfig, OrderedActionGroup
from unigym.scenes.articulation import resolve_spawn_quat
from unigym.sink import ResetAwareSink, Sink, StoppingSink, TerminalSink
from unigym.terminations import TerminationGroup
from unigym.values import StepValues, Value

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.commands.base import CommandSampler
    from unigym.core.identity import RunIdentity
    from unigym.observation import ObsSnapshot, ObservationRegistry
    from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime

__all__ = [
    "AdapterObservationComponent",
    "BackendResetComponent",
    "LegacySinkOutputComponent",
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


class _BoundaryValues:
    """A payload ``ValueView`` over one immutable ``StepValues`` snapshot."""

    def __init__(self, values: StepValues) -> None:
        self._values = values

    def get(self, name: str) -> Value | None:
        return self._values.get(name)

    def snapshot(self) -> Mapping[str, Value]:
        return self._values.snapshot()

    def __contains__(self, name: object) -> bool:
        return name in self._values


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


def _store_tensor(
    ctx: RunnerContext,
    name: str,
) -> torch.Tensor | None:
    payload = ctx.value_store.get(name)
    if payload is None:
        return None
    if not isinstance(payload, torch.Tensor):
        raise TypeError(
            f"value {name!r} must carry a torch.Tensor payload, got "
            f"{type(payload).__name__}"
        )
    return payload


def _reset_due_event(ctx: RunnerContext) -> tuple[int, ...]:
    envelope = ctx.value_store.latest(RESET_DUE_VALUE)
    if envelope is None:
        return ()
    payload = envelope.payload
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"value {RESET_DUE_VALUE!r} must carry a JSON object, got "
            f"{type(payload).__name__}"
        )
    raw_ids = payload.get("env_ids")
    if not isinstance(raw_ids, (list, tuple)):
        raise TypeError(
            f"value {RESET_DUE_VALUE!r}.env_ids must be a list, got "
            f"{type(raw_ids).__name__}"
        )
    ids: list[int] = []
    for env_id in raw_ids:
        if isinstance(env_id, bool) or not isinstance(env_id, int):
            raise TypeError(
                f"value {RESET_DUE_VALUE!r}.env_ids contains a non-int {env_id!r}"
            )
        ids.append(env_id)
    return tuple(sorted(ids))


class LegacySinkOutputComponent:
    """Wrap the existing consumer sink as one ``after_step`` output component.

    The wrapper rebuilds the legacy runner bundle from the value store, the
    observation registry and the build-owned term/control facts.  It exists
    only for the C6-C7 migration window: pack sinks keep their four-callback
    contract until the output-component migration completes.
    """

    name = "output:legacy"
    phase: ComponentPhase = "after_step"
    priority = -1000

    def __init__(
        self,
        *,
        sink: Sink,
        observation: BackendObservationComponent,
        action: ControlActionComponent,
        adapter_source: AdapterActionSource,
        adapter_observation: AdapterObservationComponent,
        command: SamplerCommandComponent | None,
        term_group: TerminationGroup | None,
        reset_on_termination: bool,
        auto_reset: bool,
        controls: Sequence[ControlRuntime],
        articulations: Mapping[str, ArticulationRuntime],
        action_groups: Sequence[OrderedActionGroup],
        num_envs: int,
        device: str,
        policy_dt: float,
        run_identity: RunIdentity | None,
    ) -> None:
        self._sink = sink
        self._observation = observation
        self._action = action
        self._adapter_source = adapter_source
        self._adapter_observation = adapter_observation
        self._command = command
        self._term_group = term_group
        self._reset_on_termination = bool(reset_on_termination)
        self._auto_reset = bool(auto_reset)
        self._controls = tuple(controls)
        self._articulations = dict(articulations)
        self._groups = tuple(action_groups)
        self._num_envs = int(num_envs)
        self._device = str(device)
        self._policy_dt = float(policy_dt)
        self._run_identity = run_identity
        self._episode_step = torch.zeros(self._num_envs, dtype=torch.int64)
        self._episode_id = torch.zeros(self._num_envs, dtype=torch.int64)
        self._pending_due: tuple[int, ...] = ()
        self._bundle: dict[str, object] | None = None
        self._view: EnvView | None = None
        self._last_tick = 0
        self._tick_due = False
        self._summary: dict[str, object] | None = None

    @property
    def summary(self) -> dict[str, object] | None:
        """The sink summary written at close, if any."""
        return self._summary

    def on_terminate(self, ctx: RunnerContext) -> None:
        """Finalize explicitly terminated ids before the runner reset."""
        bundle = self._bundle
        if bundle is None:
            return
        due = torch.tensor(ctx.env_ids, dtype=torch.int64)
        bundle["final_step"] = None
        self._sink.on_episode_end(due, bundle)
        if self._command is not None:
            self._command.episode_end(tuple(ctx.env_ids))

    def due_requests(self) -> Sequence[int]:
        """Return the tick's final due selection once (runner-owned merge)."""
        due = self._pending_due
        self._pending_due = ()
        return due

    def on_tick(self, ctx: RunnerContext) -> None:
        self._close_view()
        self._last_tick = ctx.tick
        self._episode_step += 1
        registry = self._observation.obs
        obs_snapshot = registry.snapshot()
        record: dict[str, torch.Tensor] = dict(registry.record())
        record["time_in_episode"] = self._time_in_episode()
        record["episode_id"] = self._episode_id.clone()
        raw = _store_tensor(ctx, "action/raw")
        command = _store_tensor(ctx, "action/command")
        targets = self._action.last_actions or ()
        projection = (
            None
            if not self._groups or not targets
            else OrderedActionConfig(self._groups).project_groups(targets)
        )
        view = EnvView(
            record=record,
            obs=obs_snapshot,
            env_id=None,
            num_envs=self._num_envs,
            device=self._device,
            backend=str(ctx.backend.settings.name),
            articulations=self._articulations,
            controls={(c.articulation, c.name): c for c in self._controls},
        )
        detail: dict[str, torch.Tensor] = {}
        terminated = torch.zeros(self._num_envs, dtype=torch.bool)
        if self._term_group is not None:
            eval_ctx = EvalContext(env=view, t=ctx.tick)
            detail = self._term_group.check_detail(eval_ctx)
            combined = self._term_group.combine(detail)
            if combined is not None:
                terminated = combined
        obs_frame = self._adapter_observation_frame(obs_snapshot)
        alive = (~terminated) & torch.isfinite(obs_frame).all(dim=-1)
        term_metrics = {
            "terminated": float(terminated.float().mean()),
            "fallen": float(terminated.float().mean()),
        }
        if self._term_group is not None and len(detail) > 1:
            for name, mask in detail.items():
                term_metrics[f"term_{name}"] = float(mask.float().mean())
        step_index = self._episode_step.clone()
        time_s = step_index.to(torch.float32) * float(self._policy_dt)
        reset_state: dict[int, dict[str, JsonValue]] = {
            env_id: {"reset_index": 0, "reset_valid": None, "reset_reason": None}
            for env_id in range(self._num_envs)
        }
        bundle: dict[str, object] = {
            "t": ctx.tick,
            "raw": raw,
            "targets": targets,
            "obs": obs_snapshot,
            "obs_frame": obs_frame,
            "obs_collect": self._adapter_source.collect_frame,
            "record": record,
            "cmd": command,
            "action_group_values": projection,
            "terminated": terminated,
            "alive": alive,
            "term_metrics": term_metrics,
            "terminations": {},
            "step_index": step_index,
            "time_s": time_s,
            "reset_state": reset_state,
            "run_identity": self._run_identity,
            "view": view,
            "step": EnvStepContext(
                view=view,
                values=_BoundaryValues(ctx.value_store.snapshot()),
                t=ctx.tick,
                step_index=step_index,
                time_s=time_s,
                cmd=command,
                reset_state=reset_state,
            ),
        }
        due = set(_reset_due_event(ctx))
        if self._reset_on_termination:
            for env_id in range(self._num_envs):
                if bool(terminated[env_id]):
                    due.add(env_id)
        self._sink.on_step(ctx.tick, bundle)
        due |= self._drain_terminations()
        if due:
            due_ids = tuple(sorted(due))
            bundle["reset_facts"] = {env_id: {"reset_index": 0} for env_id in due_ids}
            final_view = view
            bundle["final_step"] = EnvStepContext(
                view=final_view,
                values=_BoundaryValues(ctx.value_store.snapshot()),
                t=ctx.tick,
                step_index=step_index,
                time_s=time_s,
                cmd=command,
                reset_state=reset_state,
            )
            self._sink.on_episode_end(
                torch.tensor(due_ids, dtype=torch.int64), bundle
            )
            if self._command is not None:
                self._command.episode_end(due_ids)
        self._pending_due = tuple(sorted(due))
        self._bundle = bundle
        self._view = view
        self._tick_due = bool(due)
        if not due or not self._auto_reset:
            bundle["view"] = None
            bundle["step"] = None
            bundle["final_step"] = None
            self._close_view()
            self._sink.on_step_end(ctx.tick, bundle)

    def on_reset(self, ctx: RunnerContext) -> None:
        self._close_view()
        bundle = self._bundle
        if bundle is not None:
            bundle["view"] = None
            bundle["step"] = None
            bundle["final_step"] = None
            if isinstance(self._sink, ResetAwareSink):
                self._sink.on_reset(list(ctx.env_ids))
            if self._tick_due:
                self._sink.on_step_end(self._last_tick, bundle)
        for env_id in ctx.env_ids:
            self._episode_step[env_id] = 0
            self._episode_id[env_id] += 1
        self._pending_due = ()
        self._bundle = None
        self._tick_due = False

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx
        if self._summary is not None:
            return
        self._summary = self._sink.on_run_end()

    def stop_when(self) -> bool:
        """Forward the wrapped sink's early-stop predicate, if any."""
        if isinstance(self._sink, StoppingSink):
            return self._sink.stop_when()
        return False

    def _drain_terminations(self) -> set[int]:
        if not isinstance(self._sink, TerminalSink):
            return set()
        drained: Mapping[int, Termination] = self._sink.drain_terminations()
        due: set[int] = set()
        for raw_env_id, termination in drained.items():
            if isinstance(raw_env_id, bool) or not isinstance(raw_env_id, int):
                raise TypeError(
                    "sink terminal env id must be an int, got "
                    f"{raw_env_id!r}"
                )
            if not isinstance(termination, Termination):
                raise TypeError(
                    "sink terminal value must be a Termination, got "
                    f"{type(termination).__name__}"
                )
            if raw_env_id < 0 or raw_env_id >= self._num_envs:
                raise ValueError(
                    f"sink terminal env id {raw_env_id} is outside "
                    f"[0, num_envs={self._num_envs})"
                )
            due.add(raw_env_id)
        return due

    def _adapter_observation_frame(self, snapshot: ObsSnapshot) -> torch.Tensor:
        frame = self._adapter_source.obs_frame
        if frame is not None:
            return frame
        values = tuple(snapshot.values.values())
        if values:
            return values[0]
        return torch.zeros(self._num_envs, 0)

    def _time_in_episode(self) -> torch.Tensor:
        return self._episode_step.to(torch.float32) * float(self._policy_dt)

    def _close_view(self) -> None:
        view = self._view
        if view is not None:
            view.close()
            self._view = None


@dataclass(frozen=True)
class _Pipeline:
    components: tuple[Component, ...]
    output: LegacySinkOutputComponent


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
    sink: Sink,
    term_group: TerminationGroup | None,
    reset_on_termination: bool,
    auto_reset: bool,
    run_identity: RunIdentity | None,
) -> _Pipeline:
    """Construct the built-in action/observation/output component stack."""
    device = "cpu"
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
    output = LegacySinkOutputComponent(
        sink=sink,
        observation=observation_component,
        action=action,
        adapter_source=source,
        adapter_observation=adapter_observation,
        command=command,
        term_group=term_group,
        reset_on_termination=reset_on_termination,
        auto_reset=auto_reset,
        controls=controls,
        articulations=articulations,
        action_groups=action_groups,
        num_envs=num_envs,
        device=device,
        policy_dt=policy_dt,
        run_identity=run_identity,
    )
    reset = BackendResetComponent(articulations=articulations)
    components: list[Component] = [reset, action, observation_component]
    if command is not None:
        components.append(command)
    components.append(adapter_observation)
    components.append(output)
    return _Pipeline(components=tuple(components), output=output)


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
