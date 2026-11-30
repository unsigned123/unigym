"""Robot profile/asset/contact selection for run authoring.

This module consumes the run's :class:`~unigym.scenes.articulation.ArticulationConfig`
declarations and the neutral robot profile registry.  It stays in the run
authoring layer because it consumes scene vocabulary; ``unigym.robots`` keeps
its contract that robot data never imports scenes.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from unigym._typing import JsonValue
from unigym.assets.asset_ref import select_asset_format
from unigym.robots import build_robot_profile
from unigym.robots.assets import select_robot_asset
from unigym.robots.base import validate_body_bindings
from unigym.runtime.actions import OrderedActionConfig

if TYPE_CHECKING:
    from unigym.assets.plan import AssetResolver
    from unigym.backends.bindings import BackendBindings
    from unigym.capabilities.specs import BackendSpec
    from unigym.robots.base import CanonicalBodyId, RobotProfile
    from unigym.scenes.articulation import (
        ArticulationConfig,
        ContactSensorInventory,
    )

__all__ = [
    "ProfileBuild",
    "ProfileSeed",
    "build_profile",
    "contact_declarations",
    "control_profiles",
    "effective_profile",
    "prepare_articulation_models",
    "realize_profiles",
]


@dataclass(frozen=True)
class ProfileSeed:
    """One articulation's neutral profile before backend-format selection."""

    profile: RobotProfile
    params: dict[str, JsonValue]
    spec: ArticulationConfig


@dataclass(frozen=True)
class ProfileBuild:
    """One articulation's effective profile plus its selected asset format."""

    profile: RobotProfile
    params: dict[str, JsonValue]
    spec: ArticulationConfig
    asset_format: str


def _profile_section(art: ArticulationConfig) -> dict[str, JsonValue]:
    """Project one articulation into the profile-builder section."""
    section: dict[str, JsonValue] = {"name": art.name}
    if art.params:
        section["params"] = dict(art.params)
    return section


_REALIZER_PARAMS = (
    "prim_path",
    "spawn_options",
    "collision_group",
    "debug_vis",
    "soft_joint_pos_limit_factor",
)
"""Robot-section params owned by the backend realizer, never the profile."""


def build_profile(
    art: ArticulationConfig,
    injected: Mapping[str, RobotProfile] | None = None,
) -> ProfileSeed:
    """Build the neutral :class:`RobotProfile` of one robot articulation.

    An injected profile for ``art.name`` (the programmatic
    ``Run(robot=<RobotProfile>)`` path) is used as-is: no registry lookup, no
    pack lookup and no activation.  Otherwise ``params.profile`` is the
    reserved selector for runs whose articulation name is not the robot type
    (e.g. a second ``g1b`` articulation reuses the ``g1`` profile); it never
    reaches the profile factory.  The realizer-only params (``prim_path``,
    ``spawn_options``, ``collision_group``, ``debug_vis``,
    ``soft_joint_pos_limit_factor``) are split off before the neutral factory
    and returned for the backend robot realizer; they are never profile data.
    """
    if injected is not None:
        profile = injected.get(art.name)
        if profile is not None:
            return ProfileSeed(profile=profile, params={}, spec=art)
    section = _profile_section(art)
    raw_params = section.get("params")
    params: dict[str, JsonValue] = dict(raw_params) if isinstance(raw_params, dict) else {}
    selector = params.pop("profile", None)
    realizer_params = {key: params.pop(key) for key in _REALIZER_PARAMS if key in params}
    if selector is not None:
        section["name"] = str(selector)
    section["params"] = params
    return ProfileSeed(
        profile=build_robot_profile(section),
        params=realizer_params,
        spec=art,
    )


def _control_articulations(action_spec: OrderedActionConfig) -> list[str]:
    """The articulation names named by the run's action groups (declaration order)."""
    names: list[str] = []
    for group in action_spec.groups:
        if group.articulation not in names:
            names.append(group.articulation)
    return names


def _required_body_ids(
    profile: RobotProfile, inventory: ContactSensorInventory | None
) -> list[CanonicalBodyId]:
    """Every canonical body id the effective profile/contacts reference."""
    required: list[CanonicalBodyId] = []
    if profile.base_body is not None:
        required.append(profile.base_body)
    required.extend(profile.foot_bodies)
    for members in profile.body_sets.values():
        required.extend(members)
    if inventory is not None and inventory.mode == "declared":
        for group in inventory.groups:
            if group.body_set is not None:
                members = profile.body_sets.get(group.body_set)
                if members is None:
                    raise ValueError(
                        f"contact sensor group {group.name!r} body_set "
                        f"{group.body_set!r} is unknown; declared body sets "
                        f"are {sorted(profile.body_sets)}"
                    )
                required.extend(members)
            else:
                required.extend(group.bodies or ())
    unique: list[CanonicalBodyId] = []
    for body in required:
        if body not in unique:
            unique.append(body)
    return unique


def effective_profile(
    art: ArticulationConfig,
    profile: RobotProfile,
    backend: BackendSpec,
) -> tuple[RobotProfile, str]:
    """Apply run-level overrides and select one backend-compatible format.

    ``None`` fields inherit the profile; explicit empty values stay empty.
    Body-binding completeness is validated with the D1 validator
    (``formats=None`` -- a binding may legitimately carry several formats);
    the selected backend format is then required separately.

    With an effective ``AssetRef`` the selected format is the first declared
    backend-preferred format present on it that ``asset_backends`` allows for
    this backend (no fallback/conversion); restrictions/options for formats an
    inline ``model`` override does not declare are dropped from the effective
    copy.  A profile with no effective ``AssetRef`` is legal for backends whose
    provider/scene owns the asset (for example the MuJoCo-family scene MJCF);
    there is no asset format to select, so the run layer uses the backend's
    first declared format as the ``BodyBinding`` native-name key.
    """
    effective_assets = art.model if art.model is not None else profile.assets
    declared: set[str] = set(effective_assets.to_dict()) if effective_assets is not None else set()
    effective = replace(
        profile,
        assets=effective_assets,
        asset_backends={
            asset_format: backends
            for asset_format, backends in profile.asset_backends.items()
            if asset_format in declared
        },
        asset_options={
            asset_format: options
            for asset_format, options in profile.asset_options.items()
            if asset_format in declared
        },
        base_body=art.base_body if art.base_body is not None else profile.base_body,
        foot_bodies=(art.foot_bodies if art.foot_bodies is not None else profile.foot_bodies),
        body_sets=art.body_sets if art.body_sets is not None else profile.body_sets,
    )
    if effective.assets is None:
        asset_format = backend.asset_formats[0]
    else:
        asset_format, _ = select_robot_asset(
            effective, backend=backend.name, backend_formats=backend.asset_formats
        )
    required = _required_body_ids(effective, art.contacts)
    validate_body_bindings(effective.body_bindings, required_ids=required, formats=None)
    if art.contacts is not None:
        from unigym.scenes.articulation import validate_contact_sensor_inventory

        validate_contact_sensor_inventory(
            art.contacts,
            body_sets=effective.body_sets,
            bindings=effective.body_bindings,
            formats=(asset_format,),
        )
    missing = sorted(
        str(body)
        for body in set(required)
        if asset_format not in effective.body_bindings[body].names
    )
    if missing:
        raise ValueError(
            f"articulation {art.name!r}: body bindings lack the selected "
            f"asset format {asset_format!r} for ids {missing}"
        )
    return effective, asset_format


def prepare_articulation_models(
    articulations: Sequence[ArticulationConfig],
    backend: BackendSpec,
    asset_plan: AssetResolver | None,
    injected: Mapping[str, RobotProfile] | None = None,
) -> tuple[ArticulationConfig, ...]:
    """Select and resolve the backend's asset format for every articulation.

    Only the format the backend will actually load is resolved: a ``release:``
    reference in the selected format becomes an existing absolute path, a
    ``pack:``/relative reference resolves through the run's asset boundary
    when one exists, and every other declared format keeps its declaration (a
    MuJoCo build must not fail because an unused USD download is absent).  The
    spec itself stays pure authoring data; the build works on a replaced copy.

    A profile-backed config articulation (no inline ``model``) receives the
    selected profile asset as its inline model, so the backend composes the
    same asset the profile names; its selection goes through
    :func:`~unigym.robots.assets.select_robot_asset`, so ``asset_backends`` is
    enforced here as well.  An articulation whose declared formats do
    not intersect the backend's preference list keeps its declaration: control
    articulations re-select in :func:`effective_profile` and fail there with
    the teaching error, while a non-control declaration is simply not composed.
    """
    from unigym.assets.asset_ref import AssetRefError
    from unigym.assets.release import is_release_ref, resolve_release_ref

    injected = injected or {}
    prepared: list[ArticulationConfig] = []
    for art in articulations:
        assets = art.model
        if assets is not None:
            try:
                asset_format = select_asset_format(assets, backend.asset_formats)
            except AssetRefError:
                prepared.append(art)
                continue
        else:
            profile = injected.get(art.name)
            if profile is None or profile.assets is None:
                prepared.append(art)
                continue
            assets = profile.assets
            try:
                asset_format, _ = select_robot_asset(
                    profile, backend=backend.name, backend_formats=backend.asset_formats
                )
            except AssetRefError:
                prepared.append(art)
                continue
        reference = getattr(assets, asset_format)
        if is_release_ref(reference):
            selected = replace(assets, **{asset_format: resolve_release_ref(reference)})
        elif asset_plan is not None and not os.path.isabs(reference):
            selected = replace(assets, **{asset_format: asset_plan.resolve(reference)})
        else:
            selected = assets
        if art.model is not None and selected is assets:
            prepared.append(art)
            continue
        prepared.append(replace(art, model=selected))
    return tuple(prepared)


def _selected_asset_path(
    profile: RobotProfile, asset_format: str, asset_plan: AssetResolver | None
) -> str | None:
    """The effective profile's selected-format asset path, when resolvable."""
    assets = profile.assets
    if assets is None:
        return None
    value = getattr(assets, asset_format, None)
    if not value:
        return None
    if asset_plan is not None:
        return asset_plan.resolve(str(value))
    return str(value) if os.path.isabs(str(value)) else None


def _effective_contacts(build: ProfileBuild) -> ContactSensorInventory | None:
    """The articulation's explicitly declared contact inventory (or None)."""
    return build.spec.contacts


def contact_declarations(
    builds: Mapping[str, ProfileBuild],
    *,
    asset_plan: AssetResolver | None = None,
) -> tuple[dict[str, dict[str, tuple[str, ...]]], dict[str, str]]:
    """Per-articulation native body-set declarations for robot refs.

    Robot ``body_set`` refs resolve against the profile's ``body_sets`` plus
    the articulation's declared ``contacts`` groups (canonical body ids mapped
    through the selected per-articulation backend format).  The second return
    value keeps the resolved selected-asset paths available to backend
    inventories that walk a USD asset.

    Only this layer touches ``BodyBinding``.
    """
    body_sets: dict[str, dict[str, tuple[str, ...]]] = {}
    contact_assets: dict[str, str] = {}
    for name, build in builds.items():
        profile = build.profile
        asset_format = build.asset_format
        sets: dict[str, tuple[str, ...]] = {}
        for set_name, members in profile.body_sets.items():
            sets[set_name] = tuple(
                profile.body_bindings[body].names[asset_format]
                for body in members
                if body in profile.body_bindings
                and asset_format in profile.body_bindings[body].names
            )
        inventory = _effective_contacts(build)
        if inventory is not None and inventory.mode == "declared":
            for group in inventory.groups:
                bodies = (
                    group.bodies
                    if group.body_set is None
                    else profile.body_sets.get(group.body_set, ())
                )
                sets.setdefault(
                    group.name,
                    tuple(
                        profile.body_bindings[body].names[asset_format]
                        for body in (bodies or ())
                        if asset_format in profile.body_bindings[body].names
                    ),
                )
        if sets:
            body_sets[name] = sets
        asset_path = _selected_asset_path(profile, asset_format, asset_plan)
        if asset_path is not None:
            contact_assets[name] = asset_path
    return body_sets, contact_assets


def control_profiles(
    articulations: Sequence[ArticulationConfig],
    action_spec: OrderedActionConfig,
    backend: BackendSpec,
    injected: Mapping[str, RobotProfile] | None = None,
) -> dict[str, ProfileBuild]:
    """Build the effective profile of every profile-backed control articulation."""
    builds: dict[str, ProfileBuild] = {}
    by_name = {art.name: art for art in articulations}
    for art_name in _control_articulations(action_spec):
        art = by_name.get(art_name)
        if art is None:
            continue
        try:
            seed = build_profile(art, injected)
        except (AttributeError, KeyError, NotImplementedError, ValueError):
            # profile-less articulations are legal when every action group
            # declares its joints explicitly (the action surface has no
            # profile-set selector); the run still needs one profile-backed
            # robot articulation (checked by the caller).
            continue
        profile, asset_format = effective_profile(art, seed.profile, backend)
        spec_art = seed.spec
        if spec_art.actuation is None and profile.actuation:
            spec_art = replace(spec_art, actuation=profile.actuation)
        builds[art.name] = ProfileBuild(
            profile=profile,
            params=seed.params,
            spec=spec_art,
            asset_format=asset_format,
        )
    return builds


def realize_profiles(
    bindings: BackendBindings,
    builds: Mapping[str, ProfileBuild],
    asset_plan: AssetResolver | None,
) -> dict[str, object] | None:
    """Build every backend robot realization through the injected seam.

    ``None`` means the backend consumes the neutral profiles directly.
    """
    factory = bindings.robot_realizer
    if factory is None:
        return None
    realizer = factory()
    return {
        name: realizer(build.profile, spec=build.spec, params=build.params, asset_plan=asset_plan)
        for name, build in builds.items()
    }
