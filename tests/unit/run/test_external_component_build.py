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

    def after_reset(self, ctx):
        return None

    def on_close(self, ctx):
        return None


class _BeforeStepComponent(_Component):
    """A before_step variant so substep hooks are legal."""

    phase = "before_step"


def _register(factory, *, phase: str = "after_step") -> None:
    register_component(
        ComponentSpec(
            pack="acme",
            name="acme.reward",
            phase=phase,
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


@pytest.mark.parametrize(
    "capability",
    ["on_tick_override", "due_requests", "stop_when"],
)
def test_removed_core_capabilities_are_rejected_by_name(capability: str) -> None:
    """An external component may not expose any removed core control hook."""
    leaky_type = type(
        "_Leaky",
        (_Component,),
        {capability: lambda self, ctx: None},
    )

    _register(lambda context: leaky_type())

    with pytest.raises(ComponentRegistrationError, match=capability):
        _build(ValueStore(num_envs=1, device="cpu"))


def test_factory_returned_configure_backend_is_rejected() -> None:
    """A runtime component may not expose the build-time callback."""

    class _Leaky(_Component):
        def configure_backend(self, build):
            return None

    _register(lambda context: _Leaky())

    with pytest.raises(ComponentRegistrationError, match="configure_backend"):
        _build(ValueStore(num_envs=1, device="cpu"))


def test_external_component_may_expose_the_terminate_notification() -> None:
    """on_terminate is an allowed read-only external notification hook."""

    class _Observer(_Component):
        def on_terminate(self, ctx, env_ids, reason):
            return None

    _register(lambda context: _Observer())

    components = _build(ValueStore(num_envs=1, device="cpu"))

    assert len(components) == 1
    assert callable(getattr(components[0], "on_terminate", None))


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


def test_component_request_capability_must_agree_with_its_spec() -> None:
    """The runtime request mirror is validated against the registered spec."""

    class _Leaky(_Component):
        may_request_terminal = True

    _register(lambda context: _Leaky())

    with pytest.raises(ComponentRegistrationError, match="may_request_terminal"):
        _build(ValueStore(num_envs=1, device="cpu"))


def test_external_build_context_is_bound_to_the_spec_request_capabilities() -> None:
    """A factory sees a channel authorized for exactly its spec capabilities."""
    seen: list[frozenset[str]] = []

    class _ResetRequester(_Component):
        may_request_reset = True

    def _factory(context: ComponentBuildContext):
        seen.append(frozenset(context.requests.capabilities))
        return _ResetRequester()

    register_component(
        ComponentSpec(
            pack="acme",
            name="acme.reward",
            phase="after_step",
            priority=0,
            factory=_factory,
            may_request_reset=True,
        )
    )

    _build(ValueStore(num_envs=1, device="cpu"))

    assert seen == [frozenset({"reset"})]


def test_external_build_context_receives_none_output_dir_and_optional_run_dir(
    tmp_path,
) -> None:
    """External runs expose no output dir and pass an optional caller run dir."""
    seen: list[tuple[str | None, str | None]] = []

    def _factory(context: ComponentBuildContext):
        seen.append((context.output_dir, context.run_dir))
        return _Component()

    _register(_factory)

    build_external_components(
        selections=(ComponentSelection("acme.reward"),),
        num_envs=1,
        device=torch.device("cpu"),
        policy_dt=0.01,
        values=ValueStore(num_envs=1, device="cpu"),
        config_path="run.yaml",
        output_dir=None,
        run_dir=str(tmp_path),
    )

    assert seen == [(None, str(tmp_path))]


def test_external_component_may_expose_v2_control_capabilities() -> None:
    """before_substep/before_reset/after_reset are open on a before_step component."""

    class _Capable(_BeforeStepComponent):
        def before_substep(self, ctx):
            return None

        def before_reset(self, ctx):
            return None

    _register(lambda context: _Capable(), phase="before_step")

    components = _build(ValueStore(num_envs=1, device="cpu"))

    assert len(components) == 1


def test_external_before_substep_on_after_step_component_is_rejected() -> None:
    """A substep hook on an after_step component fails at the build boundary."""

    class _Mismatch(_Component):
        def before_substep(self, ctx):
            return None

    _register(lambda context: _Mismatch())

    with pytest.raises(ComponentRegistrationError, match="before_substep"):
        _build(ValueStore(num_envs=1, device="cpu"))


@pytest.mark.parametrize("hook", ["before_substep", "before_reset", "on_terminate"])
def test_non_callable_optional_hook_is_rejected(hook: str) -> None:
    """A present but non-callable optional hook is not an absent hook."""
    leaky_type = type("_NotCallable", (_BeforeStepComponent,), {hook: 5})

    _register(lambda context: leaky_type(), phase="before_step")

    with pytest.raises(ComponentRegistrationError, match=hook):
        _build(ValueStore(num_envs=1, device="cpu"))
