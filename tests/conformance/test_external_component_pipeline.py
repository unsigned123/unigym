"""External components run in dependency order over one fake backend."""

from __future__ import annotations

import pytest
import torch

from unigym.components import (
    ComponentBuildContext,
    ComponentSpec,
    ComponentValueScope,
    RunnerContext,
)
from unigym.components.registry import (
    COMPONENT_FACTORY_REGISTRY,
    register_component,
    restore_component_registry,
    snapshot_component_registry,
)
from unigym.runner.sync import ComponentRunner
from unigym.registration import RegistrationPhase, enter_phase
from unigym.values import ValueStore

from tests._support.control import bound_control_requests
from tests._support.fakes.backend_contract import FakeSceneBackend


@pytest.fixture(autouse=True)
def _isolate_component_registry():
    snapshot = snapshot_component_registry()
    enter_phase(RegistrationPhase.ACTIVATE)
    try:
        yield
    finally:
        restore_component_registry(snapshot)


class _Recorder:
    """A real component that records hooks and publishes through its scope."""

    def __init__(
        self,
        *,
        name: str,
        phase: str,
        priority: int,
        requires: tuple[str, ...],
        context: ComponentBuildContext,
        log: list[tuple[str, object]],
    ) -> None:
        self.name = name
        self.phase = phase
        self.priority = priority
        self.requires = requires
        self._scope = context.values
        self._log = log
        self.closes = 0
        self.resets: list[tuple[int, ...]] = []

    def on_tick(self, ctx: RunnerContext) -> None:
        self._log.append(("tick", self.name))
        if self.name == "acme.base":
            self._scope.publish("ticks", torch.tensor([ctx.tick, ctx.tick + 1]))
        else:
            self._log.append(("read", ctx.value_store.get("component/acme.base/ticks")))
            self._log.append(("num_envs", ctx.backend.settings.num_envs))

    def after_reset(self, ctx: RunnerContext) -> None:
        self.resets.append(ctx.env_ids)
        self._log.append(("reset", self.name))

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx
        self.closes += 1
        self._log.append(("close", self.name))


def _register(name: str, factory, *, requires: tuple[str, ...] = ()) -> None:
    register_component(
        ComponentSpec(
            pack="acme",
            name=name,
            phase="after_step",
            priority=0 if not requires else 10,
            factory=factory,
            requires=requires,
        )
    )


def _build(names: tuple[str, ...], values: ValueStore) -> tuple[object, ...]:
    built = []
    for name in names:
        spec = COMPONENT_FACTORY_REGISTRY[name]
        scope = ComponentValueScope(values, spec.name)
        context = ComponentBuildContext(
            pack=spec.pack,
            name=spec.name,
            num_envs=values.num_envs,
            device=torch.device("cpu"),
            policy_dt=0.01,
            options={},
            values=scope,
            requests=bound_control_requests(values, component=spec.name),
            output_dir=None,
            run_dir=None,
        )
        built.append(spec.factory(context))
    return tuple(built)


def test_external_components_run_publish_and_read_in_dependency_order() -> None:
    """A dependent runs after its dependency, publishes namespaced values and reads ctx."""
    log: list[tuple[str, object]] = []

    def base_factory(context: ComponentBuildContext) -> _Recorder:
        return _Recorder(
            name=context.name,
            phase="after_step",
            priority=0,
            requires=(),
            context=context,
            log=log,
        )

    def dependent_factory(context: ComponentBuildContext) -> _Recorder:
        return _Recorder(
            name=context.name,
            phase="after_step",
            priority=10,
            requires=("acme.base",),
            context=context,
            log=log,
        )

    _register("acme.base", base_factory)
    _register("acme.dependent", dependent_factory, requires=("acme.base",))

    backend = FakeSceneBackend(num_envs=2)
    values = ValueStore(num_envs=2, device="cpu")
    components = _build(("acme.base", "acme.dependent"), values)
    runner = ComponentRunner(backend, components, total_steps=1, values=values)

    runner.tick()

    ticks = [entry for entry in log if entry[0] == "tick"]
    assert ticks == [("tick", "acme.base"), ("tick", "acme.dependent")]
    assert ("num_envs", 2) in log
    read = next(entry for entry in log if entry[0] == "read")
    assert read[1] is not None
    assert "component/acme.base/ticks" in values
    assert "action/raw" not in values

    log.clear()
    runner.reset([1])
    assert [entry for entry in log if entry[0] == "reset"] == [
        ("reset", "acme.base"),
        ("reset", "acme.dependent"),
    ]

    log.clear()
    runner.close()
    assert [entry for entry in log if entry[0] == "close"] == [
        ("close", "acme.dependent"),
        ("close", "acme.base"),
    ]
