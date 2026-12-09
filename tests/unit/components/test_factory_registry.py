"""External component factory registry, profiles, provenance and rollback."""

from __future__ import annotations

import pytest

from unigym.components import (
    ComponentProfile,
    ComponentRegistrationError,
    ComponentSpec,
    ComponentVersionError,
)
from unigym.components.registry import (
    COMPONENT_FACTORY_REGISTRY,
    component_origin,
    component_profile,
    component_providers,
    register_component,
    register_component_profile,
    restore_component_profiles,
    restore_component_registry,
    snapshot_component_profiles,
    snapshot_component_registry,
)
from unigym.provenance import ProviderOrigin
from unigym.registration import (
    RegistrationError,
    RegistrationPhase,
    RegistrationSealedError,
    enter_phase,
    reset_registration,
    seal_runtime,
)


@pytest.fixture(autouse=True)
def _isolate_component_registries():
    """Restore component specs, profiles and origins after every test."""
    specs = snapshot_component_registry()
    profiles = snapshot_component_profiles()
    yield
    restore_component_registry(specs)
    restore_component_profiles(profiles)


def _factory(ctx):
    return None


def _spec(name: str = "acme.reward", **overrides: object) -> ComponentSpec:
    fields: dict[str, object] = {
        "pack": "acme",
        "name": name,
        "phase": "after_step",
        "priority": 5,
        "factory": _factory,
    }
    fields.update(overrides)
    return ComponentSpec(**fields)


def _origin(item_id: str = "acme.reward") -> ProviderOrigin:
    return ProviderOrigin(kind="manifest", pack="acme", item_id=item_id, face="providers")


def test_register_query_and_provenance() -> None:
    """Registration inserts the spec and records its origin."""
    enter_phase(RegistrationPhase.ACTIVATE)
    spec = _spec()
    origin = _origin()

    assert register_component(spec, origin=origin) is spec

    assert COMPONENT_FACTORY_REGISTRY["acme.reward"] is spec
    assert component_origin("acme.reward") is origin
    refs = component_providers()
    assert [(ref.name, ref.kind) for ref in refs] == [("acme.reward", "component")]
    assert refs[0].origin is origin
    assert component_providers("robot") == ()


def test_duplicate_name_is_rejected_without_replacement() -> None:
    """A second registration for the same name fails and keeps the first."""
    enter_phase(RegistrationPhase.ACTIVATE)
    first = _spec()
    register_component(first)

    with pytest.raises(ComponentRegistrationError, match="already registered"):
        register_component(_spec())

    assert COMPONENT_FACTORY_REGISTRY["acme.reward"] is first


def test_one_factory_under_two_names_is_an_alias_error() -> None:
    """One factory object owns exactly one component name."""
    enter_phase(RegistrationPhase.ACTIVATE)
    register_component(_spec("acme.one"))

    with pytest.raises(ComponentRegistrationError, match="exactly one"):
        register_component(_spec("acme.two"))


def test_snapshot_restore_includes_provenance() -> None:
    """Restoring a snapshot drops later entries and their origins exactly."""
    enter_phase(RegistrationPhase.ACTIVATE)
    origin = _origin("acme.one")
    register_component(_spec("acme.one"), origin=origin)
    snapshot = snapshot_component_registry()

    def second(ctx):
        return None

    register_component(_spec("acme.two", factory=second), origin=_origin("acme.two"))

    restore_component_registry(snapshot)

    assert set(COMPONENT_FACTORY_REGISTRY) == {"acme.one"}
    assert component_origin("acme.one") is origin
    with pytest.raises(ComponentRegistrationError, match="unknown component"):
        component_origin("acme.two")


def test_wrong_phase_and_sealed_runtime_are_rejected() -> None:
    """A component registers only during ACTIVATE; RUNTIME is sealed."""
    enter_phase(RegistrationPhase.SPEC)
    with pytest.raises(RegistrationError, match="component"):
        register_component(_spec())
    assert "acme.reward" not in COMPONENT_FACTORY_REGISTRY

    reset_registration()
    seal_runtime()
    with pytest.raises(RegistrationSealedError):
        register_component(_spec())


def test_version_mismatch_fails_before_mutation() -> None:
    """An unsatisfied requires.unigym range registers nothing."""
    enter_phase(RegistrationPhase.ACTIVATE)

    with pytest.raises(ComponentVersionError, match="requires unigym"):
        register_component(_spec(requires_unigym="<0.1"))

    assert "acme.reward" not in COMPONENT_FACTORY_REGISTRY


def test_component_profile_registration_and_query() -> None:
    """A profile registers by name and expands nowhere at registration time."""
    enter_phase(RegistrationPhase.ACTIVATE)
    profile = ComponentProfile(
        pack="acme",
        name="acme.stack",
        components=("acme.reward", "action"),
        options={"acme.reward": {"weight": 0.5}},
    )

    assert register_component_profile(profile) is profile
    assert component_profile("acme.stack") is profile

    with pytest.raises(ComponentRegistrationError, match="already registered"):
        register_component_profile(profile)


def test_component_profile_rejects_unknown_option_keys() -> None:
    """Profile options may only name selected components."""
    with pytest.raises(ComponentRegistrationError, match="not selected"):
        ComponentProfile(
            pack="acme",
            name="acme.stack",
            components=("acme.reward",),
            options={"acme.other": {"weight": 0.5}},
        )


def test_component_profile_requires_same_pack_components() -> None:
    """A profile from one pack cannot select another pack's component."""
    with pytest.raises(ComponentRegistrationError, match="pack"):
        ComponentProfile(
            pack="acme",
            name="acme.stack",
            components=("other.reward",),
        )
