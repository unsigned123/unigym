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

import torch

from unigym.backend_contract import Backend
from unigym.components.action import CallerActionFeed, ControlActionComponent
from unigym.components.base import Component, ComponentPhase, RunnerContext
from unigym.components.condition import ConditionComponent
from unigym.components.control import (
    BoundControlRequestChannel,
    ControlRequestChannel,
    request_capabilities,
    validate_request_output_order,
)
from unigym.components.errors import ComponentRegistrationError
from unigym.components.observation import BackendObservationComponent
from unigym.components.output import OBS_COLLECT_VALUE
from unigym.components.registry import COMPONENT_FACTORY_REGISTRY
from unigym.components.reset import ResetComponent
from unigym.components.spec import (
    CORE_COMPONENT_NAMES,
    ComponentBuildContext,
    ComponentSpec,
    ComponentValueScope,
)
from unigym.errors import ConfigError
from unigym.runtime.actions import NamedAction, OrderedActionGroup
from unigym.terminations import TerminationGroup
from unigym.values import ValueStore

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.commands.base import CommandSampler
    from unigym.observation import ObsSnapshot, ObservationRegistry
    from unigym.runtime.controllers import ArticulationRuntime, ControlRuntime
    from unigym.run.spec import ComponentSelection

__all__ = [
    "AdapterObservationComponent",
    "SamplerCommandComponent",
    "build_adapter_env",
    "build_component_pipeline",
    "build_external_components",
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
    requires: tuple[str, ...] = ()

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

    def after_reset(self, ctx: RunnerContext) -> None:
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
    requires: tuple[str, ...] = ()

    def __init__(self, *, source: _SamplerCommandState | _AdapterCommandState) -> None:
        self._source = source

    def on_tick(self, ctx: RunnerContext) -> None:
        self._publish(ctx, self._source.command(ctx))

    def after_reset(self, ctx: RunnerContext) -> None:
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


@dataclass(frozen=True)
class _Pipeline:
    components: tuple[Component, ...]
    outputs: tuple[Component, ...]


_EXTERNAL_FORBIDDEN_CAPABILITIES = (
    "on_tick_override",
    "due_requests",
    "stop_when",
    "on_terminate",
)


def _validate_external_component(component: object, spec: ComponentSpec) -> None:
    """Validate a factory result against its spec and the v2 hook access matrix."""
    name = getattr(component, "name", None)
    phase = getattr(component, "phase", None)
    priority = getattr(component, "priority", None)
    requires = tuple(getattr(component, "requires", ()))
    facts = (
        ("name", name, spec.name),
        ("phase", phase, spec.phase),
        ("priority", priority, spec.priority),
        ("requires", requires, spec.requires),
    )
    for field_name, actual, expected in facts:
        if actual != expected:
            raise ComponentRegistrationError(
                f"component {spec.name!r} factory returned a component whose "
                f"{field_name} is {actual!r}; the registered spec requires "
                f"{expected!r}"
            )
    for capability in ("may_request_terminal", "may_request_reset", "may_request_stop"):
        actual = getattr(component, capability, False)
        expected = getattr(spec, capability)
        if not isinstance(actual, bool):
            raise ComponentRegistrationError(
                f"component {spec.name!r}.{capability} must be a bool, got {actual!r}"
            )
        if actual != expected:
            raise ComponentRegistrationError(
                f"component {spec.name!r} factory returned {capability}={actual!r}; "
                f"the registered spec requires {expected!r}"
            )
    for capability in _EXTERNAL_FORBIDDEN_CAPABILITIES:
        if getattr(component, capability, None) is not None:
            raise ComponentRegistrationError(
                f"external component {spec.name!r} may not expose the removed "
                f"core capability {capability!r}; external control flow is "
                "caller-owned (use ctx.control_requests for terminal/reset/stop, "
                "ExternalRunner.run(stop_when=...) for caller stop, and the "
                "caller action component for actions)"
            )
    for hook in ("before_substep", "before_reset"):
        callback = getattr(component, hook, None)
        if callback is not None and not callable(callback):
            raise ComponentRegistrationError(
                f"external component {spec.name!r}.{hook} must be callable or "
                f"absent, got {type(callback).__name__}"
            )
    substep = getattr(component, "before_substep", None)
    if callable(substep) and phase != "before_step":
        raise ComponentRegistrationError(
            f"external component {spec.name!r}.before_substep is only legal on a "
            f"'before_step' component; component phase is {phase!r}"
        )


def build_external_components(
    *,
    selections: Sequence["ComponentSelection"],
    num_envs: int,
    device: torch.device,
    policy_dt: float,
    values: ValueStore,
    config_path: str,
    output_dir: str | None = None,
    run_dir: str | None = None,
) -> tuple[Component, ...]:
    """Call each selected external factory exactly once over one value store.

    Every component receives a :class:`ComponentBuildContext` bound to its
    ``component/<name>/`` value scope and no live backend.  A factory/identity
    or forbidden-capability failure fails the build before the runner starts.
    """
    if not isinstance(values, ValueStore):
        raise TypeError(
            f"build_external_components values must be a ValueStore, got {type(values).__name__}"
        )
    built: list[Component] = []
    for selection in selections:
        if selection.name in CORE_COMPONENT_NAMES:
            continue
        spec = COMPONENT_FACTORY_REGISTRY.get(selection.name)
        if spec is None:
            raise ConfigError(
                f"{config_path}: component {selection.name!r} is no longer registered"
            )
        scope = ComponentValueScope(values, spec.name)
        requests: ControlRequestChannel = BoundControlRequestChannel(
            values,
            spec.name,
            request_capabilities(
                terminal=spec.may_request_terminal,
                reset=spec.may_request_reset,
                stop=spec.may_request_stop,
            ),
        )
        context = ComponentBuildContext(
            pack=spec.pack,
            name=spec.name,
            num_envs=num_envs,
            device=device,
            policy_dt=policy_dt,
            options=selection.options,
            values=scope,
            requests=requests,
            output_dir=output_dir,
            run_dir=run_dir,
        )
        try:
            component = spec.factory(context)
        except Exception as err:
            raise ConfigError(
                f"{config_path}: component {spec.name!r} factory failed: {err}"
            ) from err
        _validate_external_component(component, spec)
        built.append(component)
    return tuple(built)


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
    external_components: Sequence[Component] = (),
) -> _Pipeline:
    """Construct the built-in reset/condition/action/observation/output stack."""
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
    condition = ConditionComponent(
        term_group=term_group,
        articulations=articulations,
        controls=controls,
        reset_on_termination=reset_on_termination,
        num_envs=num_envs,
        frame_source=source,
    )
    reset = ResetComponent(articulations=articulations)
    components: list[Component] = [reset, action, observation_component]
    if command is not None:
        components.append(command)
    components.append(adapter_observation)
    components.append(condition)
    components.extend(outputs)
    components.extend(external_components)
    validate_request_output_order(tuple(components), tuple(outputs))
    return _Pipeline(components=tuple(components), outputs=tuple(outputs))


def build_external_pipeline(
    *,
    articulations: Mapping[str, ArticulationRuntime],
    controls: Sequence[ControlRuntime],
    action_groups: Sequence[OrderedActionGroup],
    observation_component: BackendObservationComponent,
    decimation: int,
    pd_gains: Mapping[tuple[str, str], tuple[float, float]],
    external_components: Sequence[Component] = (),
) -> tuple[tuple[Component, ...], CallerActionFeed]:
    """Build the no-output stack and its caller action feed."""
    feed = CallerActionFeed()
    action = ControlActionComponent(
        controls={(control.articulation, control.name): control for control in controls},
        action_groups=action_groups,
        source=feed,
        command_source=feed,
        decimation=decimation,
        pd_gains=pd_gains,
    )
    reset = ResetComponent(articulations=articulations)
    return (reset, action, observation_component, *external_components), feed
