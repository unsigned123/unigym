"""Process-global external component factory and profile registries.

Pack activation registers :class:`~unigym.components.spec.ComponentSpec` values
here during the ``ACTIVATE`` window.  The runtime build resolves a selected
name to its spec and calls the factory exactly once.  Registration is
metadata-only: it never imports a backend and never calls a factory.

The registries are name-indexed with a private provenance side table, mirroring
the robot/adapter registries.  Duplicate names, one factory under two names,
reserved core names and incompatible versions all fail before mutation.  A
registration snapshot captures values and origins together for the pack
activation rollback.
"""

from __future__ import annotations

from unigym.provenance import (
    OriginTable,
    ProviderOrigin,
    ProviderRef,
    RegistrySnapshot,
)
from unigym.registration import PackFace, require_registration

from .errors import ComponentRegistrationError
from .spec import ComponentProfile, ComponentSpec, is_reserved_component_name

__all__ = [
    "attribute_component",
    "attribute_component_profile",
    "component_origin",
    "component_profile",
    "component_providers",
    "register_component",
    "register_component_profile",
    "restore_component_profiles",
    "restore_component_registry",
    "snapshot_component_profiles",
    "snapshot_component_registry",
]

COMPONENT_FACTORY_REGISTRY: dict[str, ComponentSpec] = {}
"""Registered external component specs by name."""

_COMPONENT_ORIGINS = OriginTable()
"""Private provenance side table beside :data:`COMPONENT_FACTORY_REGISTRY`."""

_COMPONENT_PROFILES: dict[str, ComponentProfile] = {}
"""Registered component profiles by name."""

_COMPONENT_PROFILE_ORIGINS = OriginTable()
"""Private provenance side table beside :data:`_COMPONENT_PROFILES`."""

ComponentRegistrySnapshot = RegistrySnapshot[str, ComponentSpec]
"""The origin-aware component spec registry snapshot type."""

ComponentProfileRegistrySnapshot = RegistrySnapshot[str, ComponentProfile]
"""The origin-aware component profile registry snapshot type."""


def _spec_label(spec: ComponentSpec) -> str:
    """Return a stable ``module.qualname`` label for one factory."""
    module = getattr(spec.factory, "__module__", None)
    qualname = getattr(spec.factory, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        return f"{module}.{qualname}"
    return repr(spec.factory)


def _origin_label(origin: ProviderOrigin) -> str:
    """Return a short readable provenance label for an error message."""
    parts = [origin.kind]
    if origin.pack is not None:
        parts.append(f"pack={origin.pack}")
    if origin.item_id is not None:
        parts.append(f"item={origin.item_id}")
    return "(" + ", ".join(parts) + ")"


def register_component(
    spec: ComponentSpec,
    *,
    origin: ProviderOrigin | None = None,
) -> ComponentSpec:
    """Register one external component spec in the process-global registry.

    Checks run before any mutation: the registration phase, the declared
    ``requires.unigym`` range, reserved core names, duplicate names and the
    one-factory-one-name rule.

    Args:
        spec: The validated component registration identity.
        origin: Internal/runtime-only provenance; pack authors never pass it.

    Returns:
        *spec*, so registration reads like the other pack helpers.

    Raises:
        TypeError: *spec* is not a :class:`ComponentSpec`, or *origin* is not a
            :class:`ProviderOrigin`.
        ComponentRegistrationError: The name is reserved, duplicate or aliased.
        ComponentVersionError: The ``requires.unigym`` range is unsatisfied.
        RegistrationError: The process is outside the component window.
    """
    if not isinstance(spec, ComponentSpec):
        raise TypeError(f"register_component requires a ComponentSpec, got {type(spec).__name__}")
    require_registration(PackFace.COMPONENT, name=spec.name)
    if origin is not None and not isinstance(origin, ProviderOrigin):
        raise TypeError(
            f"component {spec.name!r}: origin must be a ProviderOrigin, got "
            f"{type(origin).__name__}"
        )
    spec.check_unigym()
    if is_reserved_component_name(spec.name):
        raise ComponentRegistrationError(f"component name {spec.name!r} is reserved by core")
    existing = COMPONENT_FACTORY_REGISTRY.get(spec.name)
    if existing is not None:
        existing_origin = _COMPONENT_ORIGINS.origin(spec.name)
        raise ComponentRegistrationError(
            f"component {spec.name!r} is already registered by pack "
            f"{existing.pack!r} {_origin_label(existing_origin)}; cannot register "
            f"{_spec_label(spec)} from pack {spec.pack!r}"
        )
    alias = next(
        (
            name
            for name, registered in COMPONENT_FACTORY_REGISTRY.items()
            if registered.factory is spec.factory
        ),
        None,
    )
    if alias is not None:
        raise ComponentRegistrationError(
            f"component factory {_spec_label(spec)} is already registered as "
            f"{alias!r}; one factory owns exactly one component name, so it "
            f"cannot also register as {spec.name!r}"
        )
    COMPONENT_FACTORY_REGISTRY[spec.name] = spec
    if origin is None:
        _COMPONENT_ORIGINS.remove(spec.name)
    else:
        _COMPONENT_ORIGINS.set(spec.name, origin)
    return spec


def component_origin(name: str) -> ProviderOrigin:
    """Return the origin of one registered component (never ``None``)."""
    if name not in COMPONENT_FACTORY_REGISTRY:
        raise ComponentRegistrationError(
            f"unknown component {name!r}; registered components are "
            f"{sorted(COMPONENT_FACTORY_REGISTRY)}"
        )
    return _COMPONENT_ORIGINS.origin(name)


def component_providers(kind: str | None = None) -> tuple[ProviderRef, ...]:
    """Return registered components as live :class:`ProviderRef` records."""
    if kind is not None and kind != "component":
        return ()
    return tuple(
        ProviderRef(name=name, kind="component", origin=_COMPONENT_ORIGINS.origin(name))
        for name in sorted(COMPONENT_FACTORY_REGISTRY)
    )


def attribute_component(name: str, origin: ProviderOrigin) -> None:
    """Attach pack-code provenance to an already-registered component.

    Only an unattributed (``unknown``) registration may be labeled; a manifest
    or core origin is never relabeled.
    """
    if name not in COMPONENT_FACTORY_REGISTRY:
        raise ComponentRegistrationError(
            f"unknown component {name!r}; registered components are "
            f"{sorted(COMPONENT_FACTORY_REGISTRY)}"
        )
    if not isinstance(origin, ProviderOrigin):
        raise TypeError(
            f"component {name!r}: origin must be a ProviderOrigin, got " f"{type(origin).__name__}"
        )
    existing = _COMPONENT_ORIGINS.get(name)
    if existing is not None and existing.kind != "unknown":
        raise ComponentRegistrationError(
            f"component {name!r} already has a {existing.kind!r} origin; only an "
            "unattributed registration may be labeled"
        )
    _COMPONENT_ORIGINS.set(name, origin)


def snapshot_component_registry() -> ComponentRegistrySnapshot:
    """Return a total snapshot of component specs and their origins."""
    return RegistrySnapshot.capture(COMPONENT_FACTORY_REGISTRY, _COMPONENT_ORIGINS)


def restore_component_registry(snapshot: ComponentRegistrySnapshot) -> None:
    """Restore component specs and origins to exactly *snapshot*."""
    if not isinstance(snapshot, RegistrySnapshot):
        raise TypeError(
            "restore_component_registry expects a component registry snapshot, "
            f"got {type(snapshot).__name__}"
        )
    snapshot.restore(COMPONENT_FACTORY_REGISTRY, _COMPONENT_ORIGINS)


def register_component_profile(
    profile: ComponentProfile,
    *,
    origin: ProviderOrigin | None = None,
) -> ComponentProfile:
    """Register one named component profile during the activation window.

    The profile expands at ``SPEC``; this call validates its frozen shape and
    rejects a duplicate profile name.  It does not require the named components
    to be registered yet: a pack may register a profile before the component
    specs in the same activation, and name resolution stays a ``SPEC`` step.
    """
    if not isinstance(profile, ComponentProfile):
        raise TypeError(
            "register_component_profile requires a ComponentProfile, got "
            f"{type(profile).__name__}"
        )
    require_registration(PackFace.COMPONENT, name=profile.name)
    if origin is not None and not isinstance(origin, ProviderOrigin):
        raise TypeError(
            f"component profile {profile.name!r}: origin must be a ProviderOrigin, "
            f"got {type(origin).__name__}"
        )
    existing = _COMPONENT_PROFILES.get(profile.name)
    if existing is not None:
        existing_origin = _COMPONENT_PROFILE_ORIGINS.origin(profile.name)
        raise ComponentRegistrationError(
            f"component profile {profile.name!r} is already registered by pack "
            f"{existing.pack!r} {_origin_label(existing_origin)}"
        )
    _COMPONENT_PROFILES[profile.name] = profile
    if origin is None:
        _COMPONENT_PROFILE_ORIGINS.remove(profile.name)
    else:
        _COMPONENT_PROFILE_ORIGINS.set(profile.name, origin)
    return profile


def component_profile(name: str) -> ComponentProfile:
    """Return one registered component profile or fail with the known names."""
    profile = _COMPONENT_PROFILES.get(name)
    if profile is None:
        raise ComponentRegistrationError(
            f"unknown component profile {name!r}; registered profiles are "
            f"{sorted(_COMPONENT_PROFILES)}"
        )
    return profile


def attribute_component_profile(name: str, origin: ProviderOrigin) -> None:
    """Attach pack-code provenance to an unattributed profile registration."""
    if name not in _COMPONENT_PROFILES:
        raise ComponentRegistrationError(
            f"unknown component profile {name!r}; registered profiles are "
            f"{sorted(_COMPONENT_PROFILES)}"
        )
    if not isinstance(origin, ProviderOrigin):
        raise TypeError(
            f"component profile {name!r}: origin must be a ProviderOrigin, got "
            f"{type(origin).__name__}"
        )
    existing = _COMPONENT_PROFILE_ORIGINS.get(name)
    if existing is not None and existing.kind != "unknown":
        raise ComponentRegistrationError(
            f"component profile {name!r} already has a {existing.kind!r} origin; "
            "only an unattributed registration may be labeled"
        )
    _COMPONENT_PROFILE_ORIGINS.set(name, origin)


def snapshot_component_profiles() -> ComponentProfileRegistrySnapshot:
    """Return a total snapshot of component profiles and their origins."""
    return RegistrySnapshot.capture(_COMPONENT_PROFILES, _COMPONENT_PROFILE_ORIGINS)


def restore_component_profiles(snapshot: ComponentProfileRegistrySnapshot) -> None:
    """Restore component profiles and origins to exactly *snapshot*."""
    if not isinstance(snapshot, RegistrySnapshot):
        raise TypeError(
            "restore_component_profiles expects a component profile registry "
            f"snapshot, got {type(snapshot).__name__}"
        )
    snapshot.restore(_COMPONENT_PROFILES, _COMPONENT_PROFILE_ORIGINS)
