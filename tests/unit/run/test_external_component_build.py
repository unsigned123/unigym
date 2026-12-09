"""Build-time validation of external component factories."""

from __future__ import annotations

import pytest
import torch

from unigym.components import (
    ComponentBuildContext,
    ComponentRegistrationError,
    ComponentSpec,
)
from unigym.components.registry import (
    register_component,
    restore_component_registry,
    snapshot_component_registry,
)
from unigym.errors import ConfigError
from unigym.registration import RegistrationPhase, enter_phase
from unigym.run._build.components import build_external_components
from unigym.run.spec import ComponentSelection
from unigym.values import ValueStore


@pytest.fixture(autouse=True)
def _isolate_component_registry():
    snapshot = snapshot_component_registry()
    enter_phase(RegistrationPhase.ACTIVATE)
    try:
        yield
    finally:
        restore_component_registry(snapshot)


class _Component:
    name = "acme.reward"
    phase = "after_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def on_tick(self, ctx):
        return None

    def on_reset(self, ctx):
        return None

    def on_close(self, ctx):
        return None


def _register(factory) -> None:
    register_component(
        ComponentSpec(
            pack="acme",
            name="acme.reward",
            phase="after_step",
            priority=0,
            factory=factory,
        )
    )


def _build(values: ValueStore) -> tuple[object, ...]:
    return build_external_components(
        selections=(ComponentSelection("acme.reward"),),
        num_envs=values.num_envs,
        device=torch.device("cpu"),
        policy_dt=0.01,
        values=values,
        config_path="run.yaml",
    )


def test_factory_identity_mismatch_fails_the_build() -> None:
    """A factory-returned component must agree with its registered spec."""

    class _WrongName(_Component):
        name = "acme.other"

    _register(lambda context: _WrongName())

    with pytest.raises(ComponentRegistrationError, match="name"):
        _build(ValueStore(num_envs=1, device="cpu"))


def test_external_core_capability_is_rejected() -> None:
    """An external component may not expose a core control capability in v1."""

    class _Leaky(_Component):
        def before_substep(self, ctx):
            return None

    _register(lambda context: _Leaky())

    with pytest.raises(ComponentRegistrationError, match="core capability"):
        _build(ValueStore(num_envs=1, device="cpu"))


def test_factory_exception_fails_the_build_as_a_config_error() -> None:
    """A raising factory fails before the runner starts with a teaching error."""

    def _boom(context: ComponentBuildContext):
        raise RuntimeError("boom")

    _register(_boom)

    with pytest.raises(ConfigError, match="factory failed"):
        _build(ValueStore(num_envs=1, device="cpu"))


def test_factory_is_called_exactly_once() -> None:
    """One selected component is built by exactly one factory call."""
    calls: list[int] = []

    def _factory(context: ComponentBuildContext) -> _Component:
        calls.append(1)
        return _Component()

    _register(_factory)

    components = _build(ValueStore(num_envs=1, device="cpu"))

    assert len(components) == 1
    assert calls == [1]
