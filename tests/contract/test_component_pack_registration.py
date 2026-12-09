"""Contract for external component registration surfaces.

The spec/build/scope records are public, the factory registry is the one
process-global name table, and ``unigym.pack_api`` exposes the lazy wrapper
without importing torch or pack Python at import time.
"""

from __future__ import annotations

import pytest

import unigym.pack_api as pack_api
from unigym.components import (
    COMPONENT_API,
    CORE_COMPONENT_NAMES,
    ComponentBuildContext,
    ComponentFactory,
    ComponentProfile,
    ComponentSpec,
    ComponentValueScope,
)
from unigym.components.registry import (
    COMPONENT_FACTORY_REGISTRY,
    component_origin,
    component_providers,
    register_component,
    restore_component_registry,
    snapshot_component_registry,
)
from unigym.registration import RegistrationPhase, enter_phase


@pytest.fixture(autouse=True)
def _isolate_component_registry():
    """Restore the process-global component registry after every test."""
    snapshot = snapshot_component_registry()
    yield
    restore_component_registry(snapshot)


def _factory(ctx: ComponentBuildContext):
    return None


def _spec(name: str = "acme.reward") -> ComponentSpec:
    return ComponentSpec(
        pack="acme",
        name=name,
        phase="after_step",
        priority=0,
        factory=_factory,
    )


def test_public_component_records_are_exported() -> None:
    """The spec, context, scope and factory alias are public names."""
    for public in (
        COMPONENT_API,
        CORE_COMPONENT_NAMES,
        ComponentBuildContext,
        ComponentFactory,
        ComponentProfile,
        ComponentSpec,
        ComponentValueScope,
    ):
        assert public is not None
    assert "action" in CORE_COMPONENT_NAMES


def test_pack_api_exposes_lazy_component_wrappers() -> None:
    """The pack API re-exports the component wrappers by name."""
    assert callable(pack_api.register_component)
    assert callable(pack_api.register_component_profile)
    assert "register_component" in pack_api.__all__
    assert "register_component_profile" in pack_api.__all__


def test_pack_api_wrapper_registers_the_same_spec() -> None:
    """The lazy wrapper delegates to the component registry owner."""
    enter_phase(RegistrationPhase.ACTIVATE)
    spec = _spec()

    assert pack_api.register_component(spec) is spec
    assert COMPONENT_FACTORY_REGISTRY["acme.reward"] is spec
    assert component_origin("acme.reward").kind == "unknown"
    assert [ref.name for ref in component_providers("component")] == ["acme.reward"]


def test_registry_module_owner_holds_the_single_table() -> None:
    """Registration through the owner module is observable through the table."""

    def first(ctx):
        return None

    def second(ctx):
        return None

    enter_phase(RegistrationPhase.ACTIVATE)
    register_component(
        ComponentSpec(pack="acme", name="acme.one", phase="after_step", priority=0, factory=first)
    )
    register_component(
        ComponentSpec(pack="acme", name="acme.two", phase="after_step", priority=0, factory=second)
    )

    assert sorted(COMPONENT_FACTORY_REGISTRY) == ["acme.one", "acme.two"]
