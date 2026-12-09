"""Static-root pack loader: discover, resolve resources, activate.

The loader is the Phase 3 contract over ``unigym.pack/1``.  :func:`discover`
reads explicit roots, or the configured sources when the caller names none,
loads their manifests without importing pack Python, and returns a loader that
owns the pure :class:`~unigym.packs.packset.PackSet`, each pack's root and the
per-pack activation cache.  Resources resolve under their own pack root.
A code pack activates through normal Python: its ``python/`` directory is the
explicit import boundary, the manifest entrypoint is imported and called with
one :class:`PackContext`, and the activated Pack snapshot is cached per loader.

This is the only pack loader.  There is no implicit repository mount, no
mount order and no separate code loader.  The declaration/index model lives in
:mod:`unigym.packs.schema` and :mod:`unigym.packs.packset`; it never imports
this module.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import yaml

from unigym.assets.refs import canonical_asset_path
from unigym.core.paths import repo_root
from unigym.provenance import ProviderOrigin, RegistrySnapshot, attribution

from . import PackError
from .packset import PackSet
from .schema import (
    PROVIDER_ID_RE,
    EntrypointLocator,
    Face,
    ItemStatus,
    Pack,
    PackItem,
    ResourceLocator,
    load_manifest_v1,
    pack_origin,
    provider_param_declarations,
    with_pack_origin,
)

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.actuator_law import ActuatorLawSnapshot
    from unigym.components.registry import (
        ComponentProfileRegistrySnapshot,
        ComponentRegistrySnapshot,
    )
    from unigym.initializers.base import InitializerRegistrySnapshot
    from unigym.props.templates import PropTemplateRegistrySnapshot
    from unigym.robots import RobotProfile
    from unigym.scenes.pipeline import SceneContentFillerRegistrySnapshot
    from unigym.scenes.provider_params import ProviderParamConfig
    from unigym.scenes.providers import SceneProvider, SceneProviderRegistrySnapshot
    from unigym.terminations import TerminationRegistrySnapshot

_ASSET_PACK_PREFIX = "pack:"

_PACKS_ENV_VAR = "UNIGYM_PACKS"
_DEPS_ENV_VAR = "UNIGYM_DEPS_ROOT"
_PACKS_YAML_KEY = "packs"
_PACKS_TOP_DIR = "unigym_packs"
_LOCAL_YAML_NAME = "unigym.local.yaml"
_ENTRY_POINT_GROUP = "unigym.packs"


@dataclass(frozen=True)
class PackContext:
    """The explicit handle a pack entrypoint receives on activation.

    It names the activated pack, its root and the loader that owns resource
    resolution, so pack code never infers ambient state.  The loader stays
    private: pack code gets resource resolution, not discovery or activation
    authority.  :meth:`resource` delegates to :meth:`PackLoader.resource` and
    therefore applies the same inside-root path rules.
    """

    pack: str
    root: Path
    _loader: PackLoader = field(repr=False, compare=False)

    def resource(self, rel: str) -> Path:
        """Resolve *rel* inside this pack's root through the owning loader."""
        return self._loader.resource(self.pack, rel)


_REGISTERED_PROVIDER_KINDS = frozenset({"adapter", "robot", "scene", "actuator_law", "component"})


def _activated_item_status(item: PackItem, adopted_scene_ids: frozenset[str]) -> ItemStatus:
    """Return the post-activation status of one declared item.

    Data faces stay declared because they resolve on demand.  Registered
    provider kinds report ``REGISTERED``; a scene provider that adopted an
    identical pack-code registration reports ``ADOPTED``.  Actuator
    implementations, asset generators and unknown provider kinds are not
    executed by activation and therefore report ``INERT``.
    """
    if item.face is not Face.PROVIDERS:
        return ItemStatus.DECLARED
    if item.kind == "scene" and item.id in adopted_scene_ids:
        return ItemStatus.ADOPTED
    if item.kind in _REGISTERED_PROVIDER_KINDS:
        return ItemStatus.REGISTERED
    return ItemStatus.INERT


def _activated_pack(manifest: Pack, adopted_scene_ids: frozenset[str]) -> Pack:
    """Build the immutable activated snapshot for *manifest*."""
    items = tuple(
        replace(item, status=_activated_item_status(item, adopted_scene_ids))
        for item in manifest.items
    )
    return replace(manifest, items=items)


def _pack_entrypoint(manifest: Pack) -> str | None:
    """Return the exact manifest entrypoint spelling, or ``None``."""
    locator: EntrypointLocator | None = manifest.entrypoint
    return None if locator is None else locator.raw


def _import_boundary(manifest: Pack, entrypoint: str | None = None) -> Path:
    """Return a code pack's explicit ``python/`` import boundary.

    The directory is required: importing the entrypoint from an ambient
    ``sys.path`` entry would make activation depend on unrelated state.
    """
    python_dir = manifest.root / "python"
    if not python_dir.is_dir():
        declared = entrypoint if entrypoint is not None else _pack_entrypoint(manifest)
        raise PackError(
            f"pack {manifest.name!r} entrypoint {declared!r} needs the pack's "
            f"python/ import boundary, but it is missing: {python_dir}"
        )
    return python_dir.resolve()


def _add_to_sys_path(python_dir: Path) -> None:
    """Put *python_dir* at the front of ``sys.path`` exactly once.

    The boundary stays for the process lifetime: a pack entrypoint may import
    its own submodules after activation returns, so removing it immediately
    would break the pack.
    """
    for entry in sys.path:
        try:
            if Path(entry or ".").resolve() == python_dir:
                return
        except OSError:
            continue
    sys.path.insert(0, str(python_dir))


def _import_entrypoint(entrypoint: str) -> object:
    """Import ``module:attribute`` and return the declared value."""
    module_name, separator, attribute = entrypoint.partition(":")
    if not separator or not module_name or not attribute:
        raise PackError(f"entrypoint {entrypoint!r} must be 'module:attribute'")
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attribute)
    except AttributeError as err:
        raise PackError(
            f"entrypoint {entrypoint!r} resolves to missing attribute "
            f"{attribute!r} on module {module_name!r}"
        ) from err


def _resolve_entrypoint(entrypoint: str) -> Callable[..., Any]:
    """Import ``module:attribute`` and return the callable target."""
    target = _import_entrypoint(entrypoint)
    if not callable(target):
        raise PackError(f"entrypoint {entrypoint!r} target {target!r} is not callable")
    return target


def _activate_adapter_providers(
    manifest: Pack,
    runtime: PackLoader,
) -> tuple[str, ...]:
    """Import and register manifest-declared ``kind: adapter`` providers.

    The item id becomes the adapter name a run config selects.  Validation is
    complete before any registration: every item must carry an entrypoint,
    resolve to an ``Adapter`` subclass class and name a free registry slot.
    A later invalid item therefore leaves no earlier registration behind, and
    retrying the same pack fails on the original defect rather than on a
    leaked duplicate.  Each registration records its exact manifest origin.
    The adapter package imports torch, so it is imported lazily here and never
    at runtime-module import time.  Other provider kinds stay inert in this
    phase.
    """
    items = manifest.items_for(face=Face.PROVIDERS, kind="adapter")
    if not items:
        return ()

    from unigym.adapters import ADAPTER_REGISTRY, Adapter, register_adapter

    for item in items:
        if item.entrypoint is None:
            raise PackError(
                f"pack {manifest.name!r} provider id {item.id!r} declares "
                f"kind 'adapter' but no entrypoint; declare "
                f"'entrypoint: module:AdapterClass'"
            )

    python_dir = _import_boundary(manifest, items[0].entrypoint)
    _add_to_sys_path(python_dir)

    validated: list[tuple[PackItem, type[Adapter]]] = []
    proposed: set[str] = set()
    for item in items:
        where = f"pack {manifest.name!r} provider id {item.id!r}"
        entrypoint = item.entrypoint
        if entrypoint is None:
            raise PackError(
                f"{where} declares kind 'adapter' but no entrypoint; declare "
                f"'entrypoint: module:AdapterClass'"
            )
        try:
            target = _resolve_entrypoint(entrypoint)
        except Exception as err:
            raise PackError(f"{where} entrypoint {entrypoint!r} failed to import: {err}") from err
        if not isinstance(target, type) or not issubclass(target, Adapter):
            raise PackError(
                f"{where} entrypoint {entrypoint!r} target {target!r} must be "
                f"an Adapter subclass class, not an instance or factory"
            )
        existing = ADAPTER_REGISTRY.get(item.id)
        if existing is not None:
            raise PackError(
                f"{where} entrypoint {entrypoint!r} cannot register adapter "
                f"name {item.id!r}: already registered to "
                f"{existing.__module__}.{existing.__qualname__}"
            )
        if item.id in proposed:
            raise PackError(f"{where} appears more than once in the adapter provider list")
        proposed.add(item.id)
        validated.append((item, target))

    registered: list[str] = []
    failed_item = validated[0][0]
    try:
        for current_item, target in validated:
            failed_item = current_item
            register_adapter(
                current_item.id,
                target,
                origin=_manifest_provider_origin(manifest, runtime, current_item),
            )
            registered.append(current_item.id)
    except Exception as err:
        # Origins are restored by the activation transaction in ``activate``;
        # this local rollback only preserves the precise error message.
        for name in registered:
            ADAPTER_REGISTRY.pop(name, None)
        raise PackError(
            f"pack {manifest.name!r} provider id {failed_item.id!r} entrypoint "
            f"{failed_item.entrypoint!r} failed to register: {err}"
        ) from err
    return tuple(item.id for item in items)


def _constant_robot_factory(where: str, profile: RobotProfile) -> Callable[..., RobotProfile]:
    """Return the parameterless factory a resource robot registers under its id."""

    def factory(**params: object) -> RobotProfile:
        if params:
            raise PackError(
                f"{where} is a resource robot and takes no parameters, " f"got {sorted(params)}"
            )
        return profile

    return factory


def _activate_robot_providers(manifest: Pack, runtime: PackLoader) -> tuple[str, ...]:
    """Load and register manifest-declared ``kind: robot`` providers.

    The item id becomes the robot name a run config selects.  An item is
    either an ``entrypoint`` factory (R1) or a ``resource`` pointing at one
    ``unigym.robot/1`` document.  A resource-only provider needs no ``python/``
    directory and never mutates ``sys.path``.  When both forms are mixed, the
    import boundary comes from the first item that declares an entrypoint.

    Validation is complete before any registration: every resource profile is
    loaded and checked against its item id, every entrypoint resolves to a
    callable factory and every item names a free registry slot (the policy
    owner is :mod:`unigym.robots`).  A later invalid item therefore leaves no
    earlier registration behind, and retrying the same pack fails on the
    original defect rather than on a leaked duplicate.  Return-type and
    profile-name legality for entrypoint factories stay in
    :func:`unigym.robots.build_robot_profile`; a resource profile's name is
    checked here because the document is already loaded.  Other registration
    helpers are imported lazily here.
    """
    items = manifest.items_for(face=Face.PROVIDERS, kind="robot")
    if not items:
        return ()

    from unigym.robots import (
        load_robot_profile,
        register_robot,
        validate_robot_registration,
    )

    first_entrypoint = next(
        (item.entrypoint for item in items if item.entrypoint is not None), None
    )
    if first_entrypoint is not None:
        python_dir = _import_boundary(manifest, first_entrypoint)
        _add_to_sys_path(python_dir)

    validated: list[tuple[PackItem, Callable[..., RobotProfile]]] = []
    for item in items:
        where = f"pack {manifest.name!r} provider id {item.id!r}"
        if item.entrypoint is not None:
            entrypoint = item.entrypoint
            try:
                target = _resolve_entrypoint(entrypoint)
            except Exception as err:
                raise PackError(
                    f"{where} entrypoint {entrypoint!r} failed to import: {err}"
                ) from err
            try:
                validate_robot_registration(item.id, target)
            except ValueError as err:
                raise PackError(
                    f"{where} entrypoint {entrypoint!r} cannot register robot "
                    f"name {item.id!r}: {err}"
                ) from err
            alias = next((earlier.id for earlier, factory in validated if factory is target), None)
            if alias is not None:
                raise PackError(
                    f"{where} entrypoint {entrypoint!r} registers the same robot "
                    f"factory as provider id {alias!r} under a second name {item.id!r}; "
                    f"one factory owns exactly one name"
                )
            validated.append((item, target))
            continue

        resource = item.resource
        assert resource is not None  # schema guarantees exactly one locator
        try:
            resource_path = runtime.resource(manifest.name, resource)
        except PackError as err:
            raise PackError(f"{where} resource {resource!r} failed to load: {err}") from err
        try:
            profile = load_robot_profile(resource_path)
        except ValueError as err:
            raise PackError(f"{where} resource {resource!r} failed to load: {err}") from err
        if profile.name != item.id:
            raise PackError(
                f"{where} resource {resource!r} declares profile name "
                f"{profile.name!r}; the resource profile name must equal the "
                f"provider id {item.id!r}"
            )
        factory = _constant_robot_factory(where, profile)
        try:
            validate_robot_registration(item.id, factory)
        except ValueError as err:
            raise PackError(
                f"{where} resource {resource!r} cannot register robot " f"name {item.id!r}: {err}"
            ) from err
        validated.append((item, factory))

    for item, target in validated:
        locator = (
            f"entrypoint {item.entrypoint!r}"
            if item.entrypoint is not None
            else (f"resource {item.resource!r}")
        )
        try:
            register_robot(
                item.id,
                target,
                origin=_manifest_provider_origin(manifest, runtime, item),
            )
        except Exception as err:
            raise PackError(
                f"pack {manifest.name!r} provider id {item.id!r} {locator} "
                f"failed to register: {err}"
            ) from err
    return tuple(item.id for item in items)


def _provider_schema_diff(
    left: Mapping[str, ProviderParamConfig] | None,
    right: Mapping[str, ProviderParamConfig] | None,
) -> list[str]:
    """Return the parameter names whose normalized declarations differ."""
    left_map = dict(left or {})
    right_map = dict(right or {})
    keys = sorted(set(left_map) | set(right_map))
    return [key for key in keys if left_map.get(key) != right_map.get(key)]


def _manifest_provider_origin(
    manifest: Pack,
    runtime: PackLoader,
    item: PackItem,
) -> ProviderOrigin:
    """Build the exact provenance record for one manifest provider item."""
    discovered_by = runtime.origins.get(manifest.name, "unknown")
    return ProviderOrigin(
        kind="manifest",
        pack=manifest.name,
        pack_version=manifest.version,
        root=str(manifest.root),
        discovered_by=discovered_by,
        face="providers",
        item_id=item.id,
        resource=item.resource,
        entrypoint=item.entrypoint,
        activation_entrypoint=_pack_entrypoint(manifest),
        # An entry-point root may load its target during discovery (§2.1).
        location_imported=discovered_by == "entry-point",
    )


def _pack_code_origin(manifest: Pack, runtime: PackLoader) -> ProviderOrigin:
    """Build the activation-window origin for pack-code registrations."""
    discovered_by = runtime.origins.get(manifest.name, "unknown")
    return ProviderOrigin(
        kind="pack-code",
        pack=manifest.name,
        pack_version=manifest.version,
        root=str(manifest.root),
        discovered_by=discovered_by,
        item_id=None,
        activation_entrypoint=_pack_entrypoint(manifest),
        location_imported=discovered_by == "entry-point",
    )


def _attribute_pack_code_robots(
    manifest: Pack,
    runtime: PackLoader,
    before: RegistrySnapshot[str, Callable[..., RobotProfile]],
) -> None:
    """Label robots the pack registered itself during the activation window."""
    from unigym.robots import ROBOT_REGISTRY, attribute_robot, robot_origin

    origin = _pack_code_origin(manifest, runtime)
    for name in attribution(before.entries, ROBOT_REGISTRY, origin):
        # A manifest item already recorded the exact manifest origin; only
        # unattributed registrations are pack-code.
        if robot_origin(name).kind == "unknown":
            attribute_robot(name, origin)


def _attribute_pack_code_adapters(
    manifest: Pack,
    runtime: PackLoader,
    before: RegistrySnapshot[str, type[Adapter]],
) -> None:
    """Label adapters the pack registered itself during the activation window."""
    from unigym.adapters import ADAPTER_REGISTRY, adapter_origin, attribute_adapter

    origin = _pack_code_origin(manifest, runtime)
    for name in attribution(before.entries, ADAPTER_REGISTRY, origin):
        if adapter_origin(name).kind == "unknown":
            attribute_adapter(name, origin)


def _attribute_pack_code_scene_providers(
    manifest: Pack,
    runtime: PackLoader,
    before: SceneProviderRegistrySnapshot,
) -> None:
    """Label scene providers the pack registered itself during activation."""
    from unigym.scenes.providers import (
        attribute_scene_provider,
        registered_scene_providers,
        scene_provider_origin,
    )

    origin = _pack_code_origin(manifest, runtime)
    for name in registered_scene_providers():
        if name in before.providers:
            continue
        # A manifest item adopted this name and already recorded the exact
        # manifest origin; only unattributed registrations are pack-code.
        if scene_provider_origin(name).kind != "unknown":
            continue
        attribute_scene_provider(name, origin)


def _attribute_pack_code_content_fillers(
    manifest: Pack,
    runtime: PackLoader,
    before: SceneContentFillerRegistrySnapshot,
) -> None:
    """Label content fillers the pack registered itself during activation."""
    from unigym.scenes.pipeline import (
        attribute_scene_content_filler,
        registered_scene_content_fillers,
        scene_content_filler_origin,
    )

    origin = _pack_code_origin(manifest, runtime)
    for name in registered_scene_content_fillers():
        if name in before.entries:
            continue
        if scene_content_filler_origin(name).kind != "unknown":
            continue
        attribute_scene_content_filler(name, origin)


def _attribute_pack_code_prop_templates(
    manifest: Pack,
    runtime: PackLoader,
    before: PropTemplateRegistrySnapshot,
) -> None:
    """Label prop templates the pack registered itself during activation."""
    from unigym.props.templates import (
        attribute_prop_template,
        prop_template_origin,
        prop_template_providers,
    )

    origin = _pack_code_origin(manifest, runtime)
    for info in prop_template_providers():
        if info.name in before.templates:
            continue
        if prop_template_origin(info.name).kind != "unknown":
            continue
        attribute_prop_template(info.name, origin)


def _attribute_pack_code_initializers(
    manifest: Pack,
    runtime: PackLoader,
    before: InitializerRegistrySnapshot,
) -> None:
    """Label initializers the pack registered itself during activation."""
    from unigym.initializers.base import (
        INITIALIZER_REGISTRY,
        attribute_initializer,
        initializer_origin,
    )

    origin = _pack_code_origin(manifest, runtime)
    for name in sorted(INITIALIZER_REGISTRY):
        if name in before.entries:
            continue
        if initializer_origin(name).kind != "unknown":
            continue
        attribute_initializer(name, origin)


def _attribute_pack_code_terminations(
    manifest: Pack,
    runtime: PackLoader,
    before: TerminationRegistrySnapshot,
) -> None:
    """Label terminations the pack registered itself during activation."""
    from unigym.terminations import (
        TERMINATION_REGISTRY,
        attribute_termination,
        termination_origin,
    )

    origin = _pack_code_origin(manifest, runtime)
    for name in sorted(TERMINATION_REGISTRY):
        if name in before.entries:
            continue
        if termination_origin(name).kind != "unknown":
            continue
        attribute_termination(name, origin)


def _activate_component_providers(
    manifest: Pack,
    runtime: PackLoader,
) -> tuple[str, ...]:
    """Import and register manifest-declared ``kind: component`` providers.

    A component item is entrypoint-backed: the entrypoint resolves to a
    :class:`~unigym.components.spec.ComponentSpec` whose ``pack`` and ``name``
    must equal the manifest name and item id.  Validation is complete before
    any registration, so a later invalid item leaves no earlier registration
    behind.  Component options are selected by the run config/profile, never
    baked into the manifest.
    """
    items = manifest.items_for(face=Face.PROVIDERS, kind="component")
    if not items:
        return ()

    from unigym.components.registry import COMPONENT_FACTORY_REGISTRY, register_component
    from unigym.components.spec import ComponentSpec

    first_entrypoint = next(
        (item.entrypoint for item in items if item.entrypoint is not None), None
    )
    if first_entrypoint is None:
        raise PackError(
            f"pack {manifest.name!r} component providers require entrypoints; "
            "declare 'entrypoint: module:spec_factory' on every component item"
        )
    python_dir = _import_boundary(manifest, first_entrypoint)
    _add_to_sys_path(python_dir)

    validated: list[tuple[PackItem, ComponentSpec]] = []
    proposed: set[str] = set()
    for item in items:
        where = f"pack {manifest.name!r} component provider id {item.id!r}"
        if item.resource is not None:
            raise PackError(
                f"{where} is entrypoint-backed and must not declare resource "
                f"{item.resource!r}; drop 'resource:'"
            )
        if item.entrypoint is None:
            raise PackError(
                f"{where} requires an entrypoint; declare 'entrypoint: module:spec_factory'"
            )
        if item.id in proposed:
            raise PackError(f"{where} appears more than once in the component provider list")
        proposed.add(item.id)
        try:
            target = _import_entrypoint(item.entrypoint)
        except Exception as err:
            raise PackError(
                f"{where} entrypoint {item.entrypoint!r} failed to import: {err}"
            ) from err
        if not isinstance(target, ComponentSpec):
            raise PackError(
                f"{where} entrypoint {item.entrypoint!r} target {target!r} must be a "
                "ComponentSpec value, not a class, instance or bare factory"
            )
        if target.pack != manifest.name:
            raise PackError(
                f"{where} spec declares pack {target.pack!r}; a component declared by "
                f"pack {manifest.name!r} must declare the same pack"
            )
        if target.name != item.id:
            raise PackError(
                f"{where} spec name {target.name!r} must equal the provider id {item.id!r}"
            )
        existing = COMPONENT_FACTORY_REGISTRY.get(target.name)
        if existing is not None:
            raise PackError(
                f"{where} cannot register component name {target.name!r}: already "
                f"registered by pack {existing.pack!r}"
            )
        alias = next(
            (
                name
                for name, registered in COMPONENT_FACTORY_REGISTRY.items()
                if registered.factory is target.factory
            ),
            None,
        )
        if alias is not None:
            raise PackError(
                f"{where} registers the same component factory as {alias!r} under a "
                f"second name {target.name!r}; one factory owns exactly one name"
            )
        validated.append((item, target))

    for item, target in validated:
        try:
            register_component(
                target,
                origin=_manifest_provider_origin(manifest, runtime, item),
            )
        except Exception as err:
            raise PackError(
                f"pack {manifest.name!r} component provider id {item.id!r} entrypoint "
                f"{item.entrypoint!r} failed to register: {err}"
            ) from err
    return tuple(item.id for item in items)


def _attribute_pack_code_components(
    manifest: Pack,
    runtime: PackLoader,
    before: ComponentRegistrySnapshot,
) -> None:
    """Label components the pack registered itself during activation."""
    from unigym.components.registry import (
        COMPONENT_FACTORY_REGISTRY,
        attribute_component,
        component_origin,
    )

    origin = _pack_code_origin(manifest, runtime)
    for name in attribution(before.entries, COMPONENT_FACTORY_REGISTRY, origin):
        if component_origin(name).kind == "unknown":
            attribute_component(name, origin)


def _activate_scene_provider_providers(
    manifest: Pack,
    runtime: PackLoader,
    *,
    window_names: frozenset[str],
) -> tuple[str, ...]:
    """Import and register manifest-declared ``kind: scene`` providers.

    A scene provider item is entrypoint-backed: the item id becomes the
    provider name and the entrypoint resolves to the pure provider factory.
    Validation is complete before any registration: every entrypoint imports,
    every target is a documented callable that is not a ``Scene`` instance,
    every id uses the adapter/robot grammar and is free (unless this pack's
    entrypoint already registered that exact factory as its code mirror), and
    every manifest ``params`` declaration is a valid schema.  When a manifest
    item adopts a pack-code registration, the two parameter schemas must match
    exactly: a one-sided declaration (manifest only or code only) is forbidden
    just like a differing value, and the manifest schema is authoritative.

    Args:
        manifest: The pack being activated.
        runtime: The runtime that owns discovery provenance labels.
        window_names: Public provider names the pack's entrypoint registered
            during this activation window.  Those names may be adopted by a
            manifest item; any other pre-existing name is a duplicate.

    Returns:
        The manifest ``kind: scene`` item ids, in declaration order.

    Raises:
        PackError: A scene provider item or its parameter schema is invalid.
    """
    items = manifest.items_for(face=Face.PROVIDERS, kind="scene")
    if not items:
        return ()

    from unigym.scenes.provider_params import (
        SceneProviderParamError,
        normalize_manifest_params,
        schemas_equal,
    )
    from unigym.scenes.providers import (
        attribute_scene_provider,
        register_scene_provider,
        snapshot_scene_providers,
    )
    from unigym.scenes.scene_ir import Scene

    first_entrypoint = next(
        (item.entrypoint for item in items if item.entrypoint is not None), None
    )
    if first_entrypoint is not None:
        python_dir = _import_boundary(manifest, first_entrypoint)
        _add_to_sys_path(python_dir)

    snapshot = snapshot_scene_providers()
    validated: list[
        tuple[PackItem, SceneProvider, Mapping[str, ProviderParamConfig] | None, bool]
    ] = []
    proposed: set[str] = set()
    for item in items:
        where = f"pack {manifest.name!r} scene provider id {item.id!r}"
        if item.id in proposed:
            raise PackError(f"{where} appears more than once in the scene provider list")
        proposed.add(item.id)
        if PROVIDER_ID_RE.fullmatch(item.id) is None:
            raise PackError(
                f"{where} id must use the adapter/robot grammar "
                "[a-z][a-z0-9_]*(?:\\.[a-z][a-z0-9_]*)*"
            )
        # The manifest schema already rejects a resource-backed scene item; this
        # re-check keeps activation honest for a hand-built manifest object.
        if item.resource is not None:
            raise PackError(
                f"{where} is entrypoint-backed and must not declare "
                f"resource {item.resource!r}; drop 'resource:'"
            )
        if item.entrypoint is None:
            raise PackError(f"{where} requires an entrypoint; declare 'entrypoint: module:factory'")
        try:
            target = _resolve_entrypoint(item.entrypoint)
        except Exception as err:
            raise PackError(
                f"{where} entrypoint {item.entrypoint!r} failed to import: {err}"
            ) from err
        if isinstance(target, Scene):
            raise PackError(
                f"{where} entrypoint {item.entrypoint!r} target is a Scene instance, "
                "not a provider factory"
            )
        if not (getattr(target, "__doc__", "") or "").strip():
            raise PackError(f"{where} entrypoint {item.entrypoint!r} target must have a docstring")
        try:
            manifest_schema = (
                normalize_manifest_params(provider_param_declarations(item.params))
                if item.params is not None
                else None
            )
        except SceneProviderParamError as err:
            raise PackError(f"{where} params declaration is invalid: {err}") from err

        adopted = item.id in snapshot.providers
        if adopted:
            if item.id not in window_names:
                raise PackError(
                    f"{where} name {item.id!r} is already registered; a manifest "
                    "scene provider id must be free"
                )
            if snapshot.providers[item.id] is not target:
                raise PackError(
                    f"{where} entrypoint {item.entrypoint!r} names a different factory "
                    f"than the one pack code registered under {item.id!r}"
                )
            code_schema = snapshot.params.get(item.id)
            if not schemas_equal(manifest_schema, code_schema):
                differing = _provider_schema_diff(manifest_schema, code_schema)
                one_sided = (manifest_schema is None) != (code_schema is None)
                hint = (
                    "; declare the schema on both the manifest item and the pack-code "
                    "registration, or on neither"
                    if one_sided
                    else "; the manifest schema is authoritative"
                )
                raise PackError(
                    f"{where} manifest params {manifest_schema!r} disagree with the "
                    f"pack-code registration schema {code_schema!r} "
                    f"(differing keys: {differing}){hint}"
                )
        else:
            alias = next(
                (name for name, factory in snapshot.providers.items() if factory is target),
                None,
            )
            if alias is None:
                alias = next(
                    (name for name, factory in snapshot.inline.items() if factory is target),
                    None,
                )
            if alias is not None:
                raise PackError(
                    f"{where} entrypoint {item.entrypoint!r} registers the same factory "
                    f"as scene provider {alias!r} under a second name {item.id!r}; "
                    "one factory owns exactly one name"
                )
        validated.append((item, target, manifest_schema, adopted))

    for item, target, manifest_schema, adopted in validated:
        origin = _manifest_provider_origin(manifest, runtime, item)
        if adopted:
            attribute_scene_provider(item.id, origin, params=manifest_schema)
        else:
            try:
                register_scene_provider(
                    item.id,
                    target,
                    params=item.params,
                    origin=origin,
                )
            except Exception as err:
                raise PackError(
                    f"pack {manifest.name!r} scene provider id {item.id!r} entrypoint "
                    f"{item.entrypoint!r} failed to register: {err}"
                ) from err
    return tuple(item.id for item in items)


def _normalize_origin_override(pack: Pack, value: ProviderOrigin | str) -> ProviderOrigin:
    """Normalize one ``from_pack_set(origins=...)`` value to a pack origin."""
    if isinstance(value, str):
        return pack_origin(pack, value)
    if not isinstance(value, ProviderOrigin):
        raise PackError(
            f"origin for pack {pack.name!r} must be a ProviderOrigin or a "
            f"discovery label string, got {type(value).__name__}"
        )
    if value.kind == "pack":
        facts = (
            ("pack", value.pack, pack.name),
            ("pack_version", value.pack_version, pack.version),
            ("root", value.root, str(pack.root)),
        )
        for field_name, actual, expected in facts:
            if actual != expected:
                raise PackError(
                    f"origin for pack {pack.name!r} has {field_name} "
                    f"{actual!r}, expected {expected!r}"
                )
        return value
    if value.kind == "unknown":
        return pack_origin(pack, "unknown")
    raise PackError(
        f"origin for pack {pack.name!r} must be a pack-level ProviderOrigin "
        f"(kind='pack'), got kind {value.kind!r}"
    )


class PackLoader:
    """Discovery result, current pack set, roots/origins, activation cache.

    The loader is explicitly stateful: it owns the current
    :class:`~unigym.packs.packset.PackSet` snapshot, each pack's resolved root,
    the discovery label per pack (``explicit-root``, ``env:UNIGYM_PACKS``,
    ``local-yaml``, ``entry-point`` or ``deps-root``) and the per-pack
    activation cache.  It is the only owner of resource path resolution and
    object loading; the declaration model never imports this class.

    ``root_by_pack`` must name exactly the pack set's packs; the constructor
    fails fast instead of letting a later resource or activation lookup miss.
    A loader built from a hand-built pack set without labels reports
    ``unknown`` provenance.
    """

    def __init__(
        self,
        pack_set: PackSet,
        *,
        root_by_pack: Mapping[str, Path] | None = None,
        origins: Mapping[str, str] | None = None,
    ) -> None:
        """Bind a pure pack set to its roots, discovery labels and cache."""
        if not isinstance(pack_set, PackSet):
            raise PackError(f"PackLoader requires a PackSet, got {type(pack_set).__name__}")
        names = tuple(pack.name for pack in pack_set.packs())
        roots_input = (
            {pack.name: pack.root for pack in pack_set.packs()}
            if root_by_pack is None
            else {str(name): Path(root) for name, root in root_by_pack.items()}
        )
        expected = set(names)
        if set(roots_input) != expected:
            raise PackError(
                f"pack loader roots {sorted(roots_input)} do not match "
                f"catalog packs {sorted(expected)}"
            )
        roots = {name: roots_input[name].resolve() for name in names}
        labels = (
            {pack.name: str(pack.origin.discovered_by or "unknown") for pack in pack_set.packs()}
            if origins is None
            else {str(name): str(label) for name, label in origins.items()}
        )
        unknown = sorted(set(labels) - expected)
        if unknown:
            raise PackError(
                f"pack loader origin labels {unknown} do not match "
                f"catalog packs {sorted(expected)}"
            )
        self._pack_set = pack_set
        self._root_by_pack: Mapping[str, Path] = MappingProxyType(roots)
        self._origins: Mapping[str, str] = MappingProxyType(labels)
        self._activated: dict[str, Pack] = {}

    @classmethod
    def discover(
        cls,
        roots: Iterable[str | Path] | None = None,
        *,
        config_path: str | Path | None = None,
        entry_points: bool = False,
    ) -> PackLoader:
        """Discover packs from explicit roots or the configured sources.

        A non-``None`` *roots* iterable is authoritative: only those roots are
        read, in order, and configured sources are ignored.  ``discover([])``
        is therefore an explicit empty discovery.

        ``roots=None`` reads, in order, the ``UNIGYM_PACKS`` entries, the
        ``packs:`` entries of the local overlay (``<repo>/unigym.local.yaml``
        by default), installed ``unigym.packs`` entry points when
        *entry_points* is true, and the sorted
        ``<UNIGYM_DEPS_ROOT>/unigym_packs/*`` directories.

        Canonical duplicate roots are visited once.  Every root must carry a
        valid ``unigym.pack.yaml``; duplicate pack names fail.  Default
        discovery reads manifests only and never imports pack Python.
        """
        return _discover_loader(cls, roots, config_path=config_path, entry_points=entry_points)

    @classmethod
    def from_pack_set(
        cls,
        pack_set: PackSet,
        *,
        origins: Mapping[str, ProviderOrigin | str] | None = None,
    ) -> PackLoader:
        """Build a loader over an existing pack set without rediscovering roots.

        ``origins`` overrides the pack-level discovery origin per pack name.
        A string is a discovery label (``discovered_by``); a
        :class:`~unigym.provenance.ProviderOrigin` must be pack-level
        (``kind="pack"``) or the explicit ``unknown()`` record.  Omitted packs
        keep their own label.

        Construction is pure: it relabels the already-loaded packs and builds
        the root/label tables; it never resolves entry points, imports pack
        Python or activates a pack.
        """
        if not isinstance(pack_set, PackSet):
            raise PackError(f"from_pack_set requires a PackSet, got {type(pack_set).__name__}")
        selected = pack_set
        labels = {
            pack.name: str(pack.origin.discovered_by or "unknown") for pack in pack_set.packs()
        }
        if origins is not None:
            names = {pack.name for pack in pack_set.packs()}
            unknown = sorted(set(origins) - names)
            if unknown:
                raise PackError(
                    f"origins name unknown packs {unknown}; known packs: {sorted(names)}"
                )
            by_name = {pack.name: pack for pack in pack_set.packs()}
            relabeled: list[Pack] = []
            for pack in pack_set.packs():
                value = origins.get(pack.name)
                desired = (
                    pack_origin(pack, labels[pack.name])
                    if value is None
                    else _normalize_origin_override(by_name[pack.name], value)
                )
                relabeled.append(with_pack_origin(pack, desired))
                labels[pack.name] = str(desired.discovered_by or "unknown")
            selected = PackSet(tuple(relabeled))
        roots = {pack.name: pack.root for pack in selected.packs()}
        return cls(selected, root_by_pack=roots, origins=labels)

    @property
    def pack_set(self) -> PackSet:
        """The current pure pack-set snapshot."""
        return self._pack_set

    @property
    def root_by_pack(self) -> Mapping[str, Path]:
        """Resolved pack root per pack name."""
        return self._root_by_pack

    @property
    def origins(self) -> Mapping[str, str]:
        """Discovery label per pack name."""
        return self._origins

    def pack(self, name: str) -> Pack:
        """Return the named pack or fail with the known pack names."""
        return self._pack_set.pack(name)

    def item(self, face: Face | str, name: str) -> PackItem:
        """Return the unique stored ``(face, name)`` item across the set."""
        return self._pack_set.item(face, name)

    def provider(self, kind: str, name: str) -> PackItem:
        """Return the unique ``providers`` item for an exact ``(kind, name)`` pair."""
        return self._pack_set.provider(kind, name)

    def resource(self, pack: str, rel: str) -> Path:
        """Resolve *rel* to an absolute path inside the named pack's root.

        The same relative/inside-root rules as the manifest schema apply:
        non-empty, not absolute, no ``..`` component, no symlink escape.

        Raises:
            PackError: The pack is unknown, the path is illegal, or it does
                not exist.  The message names both the pack and the path.
        """
        self._pack_set.pack(pack)
        root = self._root_by_pack[pack]
        where = f"pack {pack!r} resource {rel!r}"
        if not isinstance(rel, str) or not rel:
            raise PackError(f"{where} must be a non-empty relative path")
        relative = Path(rel)
        if not relative.parts:
            raise PackError(f"{where} must be a non-empty relative path")
        if relative.is_absolute():
            raise PackError(f"{where} must be relative to the pack root")
        if any(part == ".." for part in relative.parts):
            raise PackError(f"{where} must not contain '..'")
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise PackError(f"{where} escapes the pack root {root}") from None
        if not candidate.exists():
            raise PackError(f"{where} does not exist under {root}")
        return candidate

    def asset_path(self, value: str) -> Path:
        """Resolve one declared asset reference to an absolute path.

        Accepted forms are a pack-qualified ``pack:<pack>/<rel>`` reference and
        an absolute or ``~`` filesystem path:

        - a pack reference is canonicalized with the pure texture-leaf rule
          (:func:`unigym.assets.refs.canonical_asset_path`) and then
          resolved through :meth:`resource`, inheriting the inside-root path
          checks and the existence requirement;
        - an absolute or ``~`` path is the run config's own asset: it is
          expanded and returned without an existence check, matching the legacy
          absolute pass-through;
        - a bare relative reference is rejected because it has no owning pack.

        Raises:
            PackError: The value is empty or not a string, the reference is a
                bare relative path, the pack is unknown, the path is illegal or
                the resource is absent.  Pack and reference are both named.
        """
        if not isinstance(value, str) or not value:
            raise PackError(f"asset reference {value!r} must be a non-empty string")

        from unigym.assets.release import is_release_ref, resolve_release_ref

        if is_release_ref(value):
            try:
                return Path(resolve_release_ref(value))
            except ValueError as err:
                raise PackError(f"asset reference {value!r}: {err}") from err

        path = Path(value).expanduser()
        if path.is_absolute():
            return path
        if not value.startswith(_ASSET_PACK_PREFIX):
            raise PackError(
                f"asset reference {value!r} is not pack-qualified or absolute: "
                "write 'pack:<pack>/<rel>' or an absolute filesystem path; "
                "a bare relative asset reference has no owning pack"
            )

        canonical = canonical_asset_path(value)
        pack, separator, rel = canonical[len(_ASSET_PACK_PREFIX) :].partition("/")
        if not separator or not pack or not rel:
            raise PackError(
                f"asset reference {value!r} must be 'pack:<pack>/<rel>'; "
                "the pack name or relative resource path is missing"
            )
        try:
            return self.resource(pack, rel)
        except PackError as err:
            raise PackError(f"asset reference {value!r}: {err}") from err

    def resource_for(self, item: PackItem) -> Path:
        """Resolve one stored item's declared resource under its pack root.

        The lookup is catalog-only: it never activates or imports pack code.
        An entrypoint-only item has no resource path, so it raises a teaching
        error that points at :meth:`activate` instead.

        Raises:
            PackError: The item declares an entrypoint rather than a resource,
                or the declared resource fails the existing path checks.
        """
        if not isinstance(item, PackItem):
            raise PackError(f"resource_for requires a PackItem, got {type(item).__name__}")
        if not isinstance(item.locator, ResourceLocator):
            raise PackError(
                f"pack {item.pack!r} face {item.face.value!r} id {item.name!r} "
                f"declares entrypoint {item.entrypoint!r}, not a resource; "
                f"use loader.activate({item.pack!r}) to activate the pack"
            )
        return self.resource(item.pack, item.locator.path)

    def resolve(self, face: Face | str, name: str) -> Path:
        """Resolve the declared resource of the ``(face, name)`` stored item.

        This is the face/name convenience over :meth:`resource_for`; new code
        should pass a :class:`PackItem` directly.
        """
        return self.resource_for(self._pack_set.item(face, name))

    def robot_profile(self, pack: str, item_id: str) -> RobotProfile:
        """Load the complete robot profile of one ``kind: robot`` provider.

        A resource-backed provider reloads its declared ``unigym.robot/1``
        document and needs no pack activation.  An entrypoint-backed provider
        imports its factory through the pack's explicit ``python/`` boundary
        and calls it with no parameters.  Neither path registers a robot or
        mutates any registry; provenance stays with the pack/provider metadata.
        """
        from unigym.robots import load_robot_profile
        from unigym.robots.base import RobotProfile

        manifest = self._pack_set.pack(pack)
        items = tuple(
            item
            for item in manifest.items_for(face=Face.PROVIDERS, kind="robot")
            if item.id == item_id
        )
        if not items:
            known = sorted(
                item.id for item in manifest.items_for(face=Face.PROVIDERS, kind="robot")
            )
            raise PackError(
                f"pack {pack!r} has no robot id {item_id!r}; known robot ids "
                f"on {pack!r}: {known}"
            )
        item = items[0]
        where = f"pack {pack!r} provider id {item_id!r}"
        if item.resource is not None:
            try:
                profile = load_robot_profile(self.resource(pack, item.resource))
            except ValueError as err:
                raise PackError(
                    f"{where} resource {item.resource!r} failed to load: {err}"
                ) from err
        else:
            entrypoint = item.entrypoint
            assert entrypoint is not None  # schema guarantees exactly one locator
            python_dir = _import_boundary(manifest, entrypoint)
            _add_to_sys_path(python_dir)
            try:
                target = _resolve_entrypoint(entrypoint)
            except Exception as err:
                raise PackError(
                    f"{where} entrypoint {entrypoint!r} failed to import: {err}"
                ) from err
            try:
                profile = target()
            except Exception as err:
                raise PackError(
                    f"{where} entrypoint {entrypoint!r} failed to build a robot profile: {err}"
                ) from err
        if not isinstance(profile, RobotProfile):
            raise PackError(f"{where} must return a RobotProfile, got {type(profile).__name__}")
        if profile.name != item_id:
            raise PackError(
                f"{where} declares profile name {profile.name!r}; the profile "
                f"name must equal the provider id {item_id!r}"
            )
        return profile

    def is_activated(self, pack: str) -> bool:
        """Whether :meth:`activate` already completed for *pack*."""
        self._pack_set.pack(pack)
        return pack in self._activated

    def activate(self, pack: str) -> Pack:
        """Activate *pack* once and return its cached activated snapshot.

        A manifest-level entrypoint is imported normally and called with
        exactly one :class:`PackContext` argument; there is no zero-argument
        fallback.  After it (or without it), ``providers`` items with
        ``kind: actuator_law`` are loaded and registered, then ``kind:
        adapter`` items are imported and registered under their item id, then
        ``kind: robot`` items are registered through the robot registry, then
        ``kind: scene`` items are registered through the scene-provider
        registry.  A robot item is either an entrypoint factory or a resource
        pointing at one ``unigym.robot/1`` document; a resource-only robot list
        needs no ``python/`` directory and never mutates ``sys.path``, while a
        mixed list takes its import boundary from the first entrypoint item.
        Scene provider items are entrypoint-only; their manifest ``params``
        schema is authoritative and must not drift from a pack-code mirror.
        Every item set is validated before any registration.  Actuator
        implementations, asset generators and unknown provider kinds stay
        inert.  Any imported pack module can register through
        ``unigym.pack_api`` at import time, regardless of the kind that pulled
        it in, so the adapter, robot, scene-provider, content-filler,
        prop-template, termination, actuator-law and initializer registries are
        all snapshotted before the first import or provider registration.
        Failures are wrapped with the pack, item id and locator named; a
        failed activation restores all of those registries to their prior
        contents, including names and origins pack code registered itself.
        Manifest provider items write exact ``kind="manifest"`` origins; names
        a pack registered itself during this activation window are labeled
        ``kind="pack-code"`` with ``item_id=None``.

        The returned :class:`Pack` is a new immutable snapshot whose
        :class:`~unigym.packs.schema.PackItem` statuses carry the activation
        outcome.  Repeated calls return the same object from the per-pack
        cache; a failed activation caches nothing.

        Raises:
            PackError: The pack is unknown or activation failed.
        """
        cached = self._activated.get(pack)
        if cached is not None:
            return cached

        from unigym.registration import RegistrationPhase, at_least_phase

        at_least_phase(RegistrationPhase.ACTIVATE)
        manifest = self._pack_set.pack(pack)
        entrypoint = _pack_entrypoint(manifest)
        adapter_items = manifest.items_for(face=Face.PROVIDERS, kind="adapter")
        robot_items = manifest.items_for(face=Face.PROVIDERS, kind="robot")
        scene_items = manifest.items_for(face=Face.PROVIDERS, kind="scene")
        law_items = manifest.items_for(face=Face.PROVIDERS, kind="actuator_law")
        component_items = manifest.items_for(face=Face.PROVIDERS, kind="component")
        # Importing any pack module can register through ``unigym.pack_api``,
        # not only modules pulled in by their own provider kind: a scene item
        # import may register an adapter or robot.  Snapshot every registry
        # before the first import so a failed activation can restore all three.
        # The adapter registry lives in the torch-only adapters package, so
        # snapshot it only when activation can actually execute pack code
        # (an entrypoint, or an adapter / robot / scene provider entrypoint).
        # A resource-only robot pack imports nothing and stays engine-free.
        activation_surface = entrypoint is not None or bool(
            adapter_items or robot_items or scene_items or law_items or component_items
        )
        imports_pack_code = entrypoint is not None or any(
            item.entrypoint is not None
            for item in (
                *adapter_items,
                *robot_items,
                *scene_items,
                *law_items,
                *component_items,
            )
        )
        adapters_before: RegistrySnapshot[str, type[Adapter]] | None = None
        robots_before: RegistrySnapshot[str, Callable[..., RobotProfile]] | None = None
        scene_before: SceneProviderRegistrySnapshot | None = None
        content_before: SceneContentFillerRegistrySnapshot | None = None
        templates_before: PropTemplateRegistrySnapshot | None = None
        terminations_before: TerminationRegistrySnapshot | None = None
        laws_before: ActuatorLawSnapshot | None = None
        initializers_before: InitializerRegistrySnapshot | None = None
        components_before: ComponentRegistrySnapshot | None = None
        component_profiles_before: ComponentProfileRegistrySnapshot | None = None
        if activation_surface:
            if imports_pack_code:
                from unigym.adapters import snapshot_adapter_registry

                adapters_before = snapshot_adapter_registry()
            from unigym.props.templates import snapshot_prop_templates
            from unigym.robots import snapshot_robot_registry
            from unigym.scenes.pipeline import snapshot_scene_content_fillers
            from unigym.scenes.providers import snapshot_scene_providers
            from unigym.terminations import snapshot_termination_registry

            from unigym.actuator_law import snapshot_actuator_laws
            from unigym.initializers.base import snapshot_initializers

            robots_before = snapshot_robot_registry()
            scene_before = snapshot_scene_providers()
            content_before = snapshot_scene_content_fillers()
            templates_before = snapshot_prop_templates()
            terminations_before = snapshot_termination_registry()
            laws_before = snapshot_actuator_laws()
            initializers_before = snapshot_initializers()
            if imports_pack_code or component_items:
                from unigym.components.registry import (
                    snapshot_component_profiles,
                    snapshot_component_registry,
                )

                components_before = snapshot_component_registry()
                component_profiles_before = snapshot_component_profiles()

        def rollback_adapters() -> None:
            """Restore the adapter classes and origins a failed activation changed."""
            if adapters_before is None:
                return
            from unigym.adapters import restore_adapter_registry

            restore_adapter_registry(adapters_before)

        def rollback_robots() -> None:
            """Restore the robot factories and origins a failed activation changed."""
            if robots_before is None:
                return
            from unigym.robots import restore_robot_registry

            restore_robot_registry(robots_before)

        def rollback_scene_providers() -> None:
            """Restore the scene-provider registries a failed activation changed."""
            if scene_before is None:
                return
            from unigym.scenes.providers import restore_scene_providers

            restore_scene_providers(scene_before)

        def rollback_content_fillers() -> None:
            """Restore the content-filler factories and origins a failed activation changed."""
            if content_before is None:
                return
            from unigym.scenes.pipeline import restore_scene_content_fillers

            restore_scene_content_fillers(content_before)

        def rollback_prop_templates() -> None:
            """Restore the prop-template registries a failed activation changed."""
            if templates_before is None:
                return
            from unigym.props.templates import restore_prop_templates

            restore_prop_templates(templates_before)

        def rollback_terminations() -> None:
            """Restore the termination classes and origins a failed activation changed."""
            if terminations_before is None:
                return
            from unigym.terminations import restore_termination_registry

            restore_termination_registry(terminations_before)

        def rollback_actuator_laws() -> None:
            """Restore actuator law descriptors a failed activation changed."""
            if laws_before is None:
                return
            from unigym.actuator_law import restore_actuator_laws

            restore_actuator_laws(laws_before)

        def rollback_initializers() -> None:
            """Restore initializer registrations/origins a failed activation changed."""
            if initializers_before is None:
                return
            from unigym.initializers.base import restore_initializers

            restore_initializers(initializers_before)

        def rollback_components() -> None:
            """Restore component specs, profiles and origins a failed activation changed."""
            if components_before is None:
                return
            from unigym.components.registry import (
                restore_component_profiles,
                restore_component_registry,
            )

            restore_component_registry(components_before)
            if component_profiles_before is not None:
                restore_component_profiles(component_profiles_before)

        requires_unigym = manifest.requires.get("unigym")
        if requires_unigym is not None:
            from unigym._version_range import VersionRangeError, check_range
            from unigym.components.errors import ComponentVersionError

            try:
                check_range(requires_unigym, what=f"pack {pack!r}")
            except VersionRangeError as err:
                raise ComponentVersionError(str(err)) from err

        try:
            if entrypoint is not None:
                context = PackContext(pack=pack, root=manifest.root, _loader=self)
                python_dir = _import_boundary(manifest, entrypoint)
                _add_to_sys_path(python_dir)
                target = _resolve_entrypoint(entrypoint)
                target(context)

            window_names: frozenset[str] = frozenset()
            if scene_before is not None:
                from unigym.scenes.providers import registered_scene_providers

                window_names = frozenset(
                    set(registered_scene_providers()) - set(scene_before.providers)
                )

            if law_items:
                from unigym.packs.actuators import activate_actuator_law_providers

                activate_actuator_law_providers(manifest, self)
            _activate_adapter_providers(manifest, self)
            _activate_robot_providers(manifest, self)
            _activate_scene_provider_providers(manifest, self, window_names=window_names)
            _activate_component_providers(manifest, self)
            if adapters_before is not None:
                _attribute_pack_code_adapters(manifest, self, adapters_before)
            if robots_before is not None:
                _attribute_pack_code_robots(manifest, self, robots_before)
            if scene_before is not None:
                _attribute_pack_code_scene_providers(manifest, self, scene_before)
            if content_before is not None:
                _attribute_pack_code_content_fillers(manifest, self, content_before)
            if templates_before is not None:
                _attribute_pack_code_prop_templates(manifest, self, templates_before)
            if terminations_before is not None:
                _attribute_pack_code_terminations(manifest, self, terminations_before)
            if initializers_before is not None:
                _attribute_pack_code_initializers(manifest, self, initializers_before)
            if components_before is not None:
                _attribute_pack_code_components(manifest, self, components_before)
        except PackError:
            rollback_adapters()
            rollback_robots()
            rollback_scene_providers()
            rollback_content_fillers()
            rollback_prop_templates()
            rollback_terminations()
            rollback_actuator_laws()
            rollback_initializers()
            rollback_components()
            raise
        except Exception as err:
            rollback_adapters()
            rollback_robots()
            rollback_scene_providers()
            rollback_content_fillers()
            rollback_prop_templates()
            rollback_terminations()
            rollback_actuator_laws()
            rollback_initializers()
            rollback_components()
            if entrypoint is None:
                raise PackError(f"pack {pack!r} provider activation failed: {err}") from err
            raise PackError(
                f"pack {pack!r} entrypoint {entrypoint!r} failed to activate: {err}"
            ) from err

        adopted_scene_ids = frozenset(item.id for item in scene_items if item.id in window_names)
        activated = _activated_pack(manifest, adopted_scene_ids)
        self._activated[pack] = activated
        return activated

    def activate_all(self) -> tuple[Pack, ...]:
        """Activate every pack in pack-set order and return activated snapshots.

        Repeated calls return the same cached objects because each pack is
        activated at most once per loader.

        Raises:
            PackError: Any pack fails to activate.
        """
        return tuple(self.activate(pack.name) for pack in self._pack_set.packs())


def _env_pack_roots() -> list[Path]:
    """Roots named by ``UNIGYM_PACKS``, in declaration order.

    The variable is an ``os.pathsep``-separated list.  An empty entry is a
    declaration error, not a silent skip: it usually means a stray separator
    or an unset shell variable was substituted into the list.
    """
    value = os.environ.get(_PACKS_ENV_VAR)
    if value is None:
        return []
    roots: list[Path] = []
    for index, entry in enumerate(value.split(os.pathsep)):
        if not entry.strip():
            raise PackError(
                f"{_PACKS_ENV_VAR} entry {index} is empty; expected a "
                f"{os.pathsep!r}-separated list of pack roots"
            )
        roots.append(Path(entry))
    return roots


def _local_yaml_roots(path: Path) -> list[Path]:
    """Roots listed under ``packs:`` in one local overlay (or none).

    A missing file means the overlay declares nothing.  A file that exists but
    cannot be read, parsed or shaped fails: a malformed declaration must not
    silently disable configured discovery.  Relative entries resolve against
    the overlay's own directory.
    """
    if not path.is_file():
        return []
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError, yaml.YAMLError) as err:
        raise PackError(f"unreadable local pack config {path}: {err}") from err
    if not isinstance(document, Mapping):
        raise PackError(f"local pack config {path} must be a mapping")
    value = document.get(_PACKS_YAML_KEY)
    if value is None:
        return []
    if not isinstance(value, list):
        raise PackError(f"{path}: 'packs' must be a list of pack roots")
    roots: list[Path] = []
    for index, entry in enumerate(value):
        if not isinstance(entry, str) or not entry.strip():
            raise PackError(f"{path}: 'packs' entry {index} must be a non-empty path")
        candidate = Path(entry).expanduser()
        roots.append(candidate if candidate.is_absolute() else path.parent / candidate)
    return roots


def _deps_pack_roots() -> list[Path]:
    """Every directory under ``<UNIGYM_DEPS_ROOT>/unigym_packs``, sorted.

    An unset or empty ``UNIGYM_DEPS_ROOT``, or a missing deps/top directory,
    declares no packs.  A directory that does exist is a root and therefore
    still has to carry a manifest; that check belongs to :func:`discover`.
    """
    value = os.environ.get(_DEPS_ENV_VAR)
    if value is None or not value.strip():
        return []
    top = Path(value).expanduser() / _PACKS_TOP_DIR
    if not top.is_dir():
        return []
    return [child for child in sorted(top.iterdir()) if child.is_dir()]


def _entry_point_target(entry: importlib.metadata.EntryPoint) -> Path:
    """Resolve one entry point to the pack root it declares.

    The target is either a path string (``str`` or ``os.PathLike``) or a
    zero-argument callable returning one.  A load failure, a raising callable
    or a wrong type fails naming the entry point.
    """
    name = entry.name
    try:
        target = entry.load()
    except Exception as err:
        raise PackError(f"pack entry point {name!r} failed to load its target: {err}") from err
    if callable(target):
        try:
            target = target()
        except Exception as err:
            raise PackError(f"pack entry point {name!r} callable target failed: {err}") from err
    if not isinstance(target, (str, os.PathLike)):
        raise PackError(
            f"pack entry point {name!r} target must be a path string or a "
            f"zero-argument callable returning one, got {type(target).__name__}"
        )
    return Path(target)


def _entry_point_roots() -> list[tuple[Path, str]]:
    """Installed ``unigym.packs`` entry-point roots, sorted by entry-point name.

    Resolving an entry point loads and may import its declared target, so this
    helper is only called for opt-in configured discovery.  Default discovery
    never reads installed entry points.
    """
    selected = importlib.metadata.entry_points().select(group=_ENTRY_POINT_GROUP)
    roots: list[tuple[Path, str]] = []
    for entry in sorted(selected, key=lambda candidate: candidate.name):
        roots.append((_entry_point_target(entry), entry.name))
    return roots


def _configured_roots(
    config_path: str | Path | None, *, entry_points: bool
) -> tuple[list[Path], dict[Path, str], dict[Path, str]]:
    """Configured roots in source order, with discovery labels and entry-point names.

    Order: ``UNIGYM_PACKS``, the local overlay, installed ``unigym.packs``
    entry points (name-sorted) when opted in, then ``<UNIGYM_DEPS_ROOT>``
    packs.  The label map keys canonical roots to their discovery label for
    :class:`~unigym.provenance.ProviderOrigin.discovered_by`; the name
    map keys canonical entry-point roots to their entry-point name so a
    manifest failure can name the entry point.
    """
    local_yaml = (
        Path(config_path) if config_path is not None else Path(repo_root()) / _LOCAL_YAML_NAME
    )
    roots: list[Path] = []
    labels: dict[Path, str] = {}
    entry_names: dict[Path, str] = {}

    def add(root: Path, label: str) -> None:
        roots.append(root)
        labels.setdefault(root.resolve(), label)

    for root in _env_pack_roots():
        add(root, "env:UNIGYM_PACKS")
    for root in _local_yaml_roots(local_yaml):
        add(root, "local-yaml")
    if entry_points:
        for root, name in _entry_point_roots():
            add(root, "entry-point")
            entry_names.setdefault(root.resolve(), name)
    for root in _deps_pack_roots():
        add(root, "deps-root")
    return roots, labels, entry_names


def _discover_loader(
    loader_cls: type[PackLoader],
    roots: Iterable[str | Path] | None = None,
    *,
    config_path: str | Path | None = None,
    entry_points: bool = False,
) -> PackLoader:
    """Build one loader from explicit roots or the configured sources."""
    if roots is not None and entry_points:
        raise PackError(
            "discover(entry_points=True) only extends configured discovery; "
            "explicit roots must already name every pack root"
        )

    if roots is None:
        selected, labels, entry_names = _configured_roots(config_path, entry_points=entry_points)
        default_label = "unknown"
    else:
        selected, labels, entry_names = roots, {}, {}
        default_label = "explicit-root"

    manifests: list[Pack] = []
    root_by_pack: dict[str, Path] = {}
    origin_by_pack: dict[str, str] = {}
    seen: set[Path] = set()
    for raw in selected:
        root = Path(raw).resolve()
        if root in seen:
            continue
        seen.add(root)
        try:
            manifest = load_manifest_v1(root)
        except PackError as err:
            entry_name = entry_names.get(root)
            if entry_name is None:
                raise
            raise PackError(f"pack entry point {entry_name!r} resolved to {root}: {err}") from err
        label = labels.get(root, default_label)
        owner = root_by_pack.get(manifest.name)
        if owner is not None:
            raise PackError(
                f"duplicate pack name {manifest.name!r} discovered at roots "
                f"{owner} and {manifest.root} (discovered_by "
                f"{origin_by_pack[manifest.name]!r} and {label!r})"
            )
        root_by_pack[manifest.name] = manifest.root
        origin_by_pack[manifest.name] = label
        manifests.append(with_pack_origin(manifest, pack_origin(manifest, label)))
    return loader_cls(
        PackSet(tuple(manifests)),
        root_by_pack=root_by_pack,
        origins=origin_by_pack,
    )


def discover(
    roots: Iterable[str | Path] | None = None,
    *,
    config_path: str | Path | None = None,
    entry_points: bool = False,
) -> PackLoader:
    """Discover packs from explicit roots or the configured sources.

    A non-``None`` *roots* iterable is authoritative: only those roots are
    read, in order, and configured sources are ignored.  ``discover([])`` is
    therefore an explicit empty discovery.

    ``roots=None`` reads, in order, the ``UNIGYM_PACKS`` entries, the
    ``packs:`` entries of the local overlay (``<repo>/unigym.local.yaml`` by
    default), installed ``unigym.packs`` entry points when *entry_points* is
    true, and the sorted ``<UNIGYM_DEPS_ROOT>/unigym_packs/*`` directories.

    *config_path* overrides the local-overlay path for embedding and tests;
    ``None`` keeps the repository overlay.

    *entry_points* is an explicit opt-in that only affects configured
    discovery.  Passing it with explicit roots is a teaching error rather than
    a silent ignore.  Resolving an entry point loads and may import the target;
    default discovery never reads installed entry points.

    Canonical duplicate roots are visited once.  Every root must carry a valid
    ``unigym.pack.yaml``; duplicate pack names fail.  Default discovery reads
    manifests only and never imports pack Python.

    Raises:
        PackError: A configured declaration is malformed, a root has no valid
            manifest, two roots name the same pack, or *entry_points* is
            combined with explicit roots.
    """
    return PackLoader.discover(roots, config_path=config_path, entry_points=entry_points)


def discover_set(
    roots: Iterable[str | Path] | None = None,
    *,
    config_path: str | Path | None = None,
    entry_points: bool = False,
) -> PackSet:
    """Build the read-only pack set over explicit roots or configured discovery."""
    return discover(roots, config_path=config_path, entry_points=entry_points).pack_set


def installed() -> PackSet:
    """Enumerate every pack in the configured manifest-only discovery scope.

    Installed ``unigym.packs`` entry points are not resolved here: this scope
    never imports pack Python.  Use :func:`discover` for an activation-capable
    loader over the same pack set.
    """
    return discover().pack_set


def require(*names: str, entry_points: bool = True) -> PackSet:
    """Return the filtered pack set over exactly *names* in the installed scope.

    Requirement resolution is not performed: each name must be installed in
    the same configured discovery scope.  A missing name fails before any
    activation occurs and names the installed packs.

    Installed ``unigym.packs`` entry points are resolved by default (the UX
    for ``pip install``-ed packs such as ``unigym-robots``); pass
    ``entry_points=False`` for the manifest-only scope :func:`installed`
    exposes.
    """
    invalid = [name for name in names if not isinstance(name, str) or not name]
    if invalid:
        raise PackError(f"required pack names must be non-empty strings, got {invalid!r}")
    full = discover(entry_points=entry_points).pack_set
    available = {pack.name for pack in full.packs()}
    missing = [name for name in names if name not in available]
    if missing:
        raise PackError(
            f"pack {missing[0]!r} is not installed in this scope; "
            f"required/installed packs: {sorted(available)}"
        )
    selected = tuple(pack for pack in full.packs() if pack.name in names)
    return PackSet(selected)


__all__ = [
    "PackContext",
    "PackLoader",
    "discover",
    "discover_set",
    "installed",
    "require",
]
