"""Robot, profile, prop and actuation construction for a live run."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue
from unigym.actuators.ir import (
    ResolvedActuationGroup,
    resolve_actuation_groups,
    validate_actuation_group,
)
from unigym.assets.asset_ref import select_asset_format
from unigym.backends.compose import backend_runtime
from unigym.robots import build_robot_profile
from unigym.robots.assets import select_robot_asset
from unigym.robots.base import validate_body_bindings
from unigym.runtime.actions import (
    OrderedActionGroup,
    OrderedActionSpec,
    resolve_control_dt,
)

from unigym.run._config import _config_dict

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.assets.plan import AssetPlan
    from unigym.backends.bindings import BackendBindings
    from unigym.backends.compose import BackendRuntime
    from unigym.capabilities.specs import BackendSpec
    from unigym.env.backends.base import EnvBackend
    from unigym.packs.loader import PackLoader
    from unigym.props.base import PropManager
    from unigym.robots.base import CanonicalBodyId, RobotProfile
    from unigym.runtime.controllers import ControlRuntime
    from unigym.scenes.articulation import (
        ArticulationSpec,
        ContactSensorInventory,
    )
    from unigym.run.spec import RunSpec


class _ProfileSeed(TypedDict):
    profile: RobotProfile
    params: dict[str, JsonValue]
    spec: ArticulationSpec


class _ProfileBuild(_ProfileSeed):
    asset_format: str


class _RobotBundle(TypedDict):
    profile: RobotProfile
    profiles: dict[str, RobotProfile]
    asset_formats: dict[str, str]
    robot_realizations: dict[str, object] | None
    terrain: object | None
    """Backend-built terrain object; opaque to the run layer."""
    prop_manager: PropManager | None
    adapter: Adapter
    generates_command: bool
    policy_dt: float
    articulation_body_sets: dict[str, dict[str, tuple[str, ...]]]
    contact_assets: dict[str, str]


def _effective_policy_dt(spec: RunSpec, adapter: Adapter) -> float:
    """The run's effective policy period (bindings win over the adapter).

    The single sync adapter owns the tick clock: every ``policies`` binding
    naming it may declare ``control_dt``, and that value is authoritative over
    ``adapter.control_dt`` (which is the explicit fallback when the binding
    omits it).  Conflicting binding values fail loud.
    """
    adapter_name = (
        spec.adapter_name or getattr(adapter, "_unigym_name", None) or type(adapter).__name__
    )
    return resolve_control_dt(
        spec.policies,
        str(adapter_name),
        getattr(adapter, "control_dt", None),
    )


def _body_controls(env: EnvBackend) -> list[ControlRuntime]:
    """The explicit body control groups (one per articulation)."""
    return [c for c in (env.controls or {}).values() if c.role == "body"]


def _body_control_for(env: EnvBackend, articulation: str) -> ControlRuntime:
    """The explicit body control group of one articulation (or its first)."""
    controls = list((env.controls or {}).values())
    for control in controls:
        if control.articulation == articulation and control.role == "body":
            return control
    for control in controls:
        if control.articulation == articulation:
            return control
    raise RuntimeError(f"articulation {articulation!r} has no control group")


def _build_adapter_groups(spec: RunSpec) -> dict[str, tuple[tuple[str, str], ...]]:
    """``{adapter_name: tuple[(articulation, group), ...]}`` from policies.

    This is the authoritative policy partition: the config's ``policies:``
    bindings name exactly which action group each adapter drives.  Group
    identity is ``(articulation, name)``.  One group cannot be claimed by two
    policies; profile-derived extra groups and articulated props are NOT
    implicitly added here (an adapter that emits them must have them declared
    as action groups and bound to a policy).
    """
    groups: dict[str, list[tuple[str, str]]] = {}
    owners: dict[tuple[str, str], str] = {}
    for binding in getattr(spec, "policies", ()) or ():
        for identity in binding.groups:
            prev = owners.get(identity)
            if prev is not None:
                raise ValueError(
                    f"action group {identity!r} is claimed by two policies: "
                    f"{prev!r} and {binding.adapter!r}"
                )
            owners[identity] = str(binding.adapter)
            groups.setdefault(str(binding.adapter), []).append(identity)
    return {owner: tuple(keys) for owner, keys in groups.items()}


def _control_rows(
    controls: Mapping[tuple[str, str], ControlRuntime] | Sequence[ControlRuntime] | None,
) -> list[ControlRuntime]:
    """The control rows of an ``env.controls`` mapping or an iterable."""
    if controls is None:
        return []
    if isinstance(controls, Mapping):
        return list(controls.values())
    return list(controls)


def _build_adapter_joint_targets(
    spec: RunSpec,
    *,
    controls: Mapping[tuple[str, str], ControlRuntime] | Sequence[ControlRuntime] | None = None,
) -> dict[str, dict[tuple[str, str], str]]:
    """``{adapter_name: {(articulation, joint): target_kind}}`` from policies.

    This is the authoring/validation partition: every joint driven by an
    action group bound to an adapter is owned by that adapter with the group's
    target kind.  When *controls* is supplied, every actuated prop control's
    joints join the emitting adapter's partition (the config's ``action_spec``
    cannot name backend-declared props).  Backend routing never reads it.
    """
    groups = {
        (group.articulation, group.name): group for group in getattr(spec, "action_spec").groups
    }
    targets: dict[str, dict[tuple[str, str], str]] = {}
    for binding in getattr(spec, "policies", ()) or ():
        owned = targets.setdefault(str(binding.adapter), {})
        for identity in binding.groups:
            group = groups.get(identity)
            if group is None:
                raise ValueError(
                    f"policy binding adapter {binding.adapter!r} references "
                    f"undeclared action group {identity!r}; declared groups: "
                    f"{sorted(groups)}"
                )
            for joint in group.joints:
                key = (group.articulation, joint)
                previous = owned.get(key)
                if previous is not None:
                    raise ValueError(
                        f"adapter {binding.adapter!r} joint target {key!r} is "
                        f"declared more than once"
                    )
                owned[key] = group.target
    emitting = getattr(spec, "adapter_name", None)
    if controls is None or not emitting:
        return targets
    owned = targets.setdefault(str(emitting), {})
    for control in _control_rows(controls):
        if not getattr(control, "prop", False):
            continue
        for joint in control.joint_names:
            key = (str(control.articulation), str(joint))
            if key in owned:
                raise ValueError(
                    f"prop control {control.name!r} declares joint {key!r}, which "
                    f"adapter {emitting!r} already owns"
                )
            owned[key] = str(control.target)
    return targets


def _build_effective_action_groups(
    spec: RunSpec,
    controls: Mapping[tuple[str, str], ControlRuntime] | Sequence[ControlRuntime] | None = None,
) -> tuple[OrderedActionGroup, ...]:
    """The consumer-side action table: authored groups + declared prop groups.

    Prop groups are backend-declared, so ``RunSpec.action_spec`` cannot name
    them.  They are appended explicitly to preserve the historical
    ``action_target/<prop>`` recording columns.  The result is authoring /
    metadata only -- no backend routes physics through it.  A prop control whose
    ``(articulation, name)`` identity collides with an authored group fails
    loud (the backend control tables already reject the same collision).
    """
    groups = list(getattr(spec, "action_spec").groups)
    seen = {(group.articulation, group.name) for group in groups}
    for control in _control_rows(controls):
        if not getattr(control, "prop", False):
            continue
        identity = (str(control.articulation), str(control.name))
        if identity in seen:
            raise ValueError(
                f"effective action group {identity!r} is declared twice "
                f"(authored action_spec vs backend prop control); action group "
                f"names must be unique per articulation"
            )
        seen.add(identity)
        groups.append(
            OrderedActionGroup(
                name=control.name,
                articulation=control.articulation,
                joints=tuple(control.joint_names),
                target=control.target,
                role="aux",
            )
        )
    return tuple(groups)


def _profile_section(art: ArticulationSpec) -> dict[str, JsonValue]:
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


def _profile_for(
    art: ArticulationSpec,
    injected: Mapping[str, RobotProfile] | None = None,
) -> _ProfileSeed:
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
            return {"profile": profile, "params": {}, "spec": art}
    section = _profile_section(art)
    raw_params = section.get("params")
    params: dict[str, JsonValue] = dict(raw_params) if isinstance(raw_params, dict) else {}
    selector = params.pop("profile", None)
    realizer_params = {key: params.pop(key) for key in _REALIZER_PARAMS if key in params}
    if selector is not None:
        section["name"] = str(selector)
    section["params"] = params
    return {
        "profile": build_robot_profile(section),
        "params": realizer_params,
        "spec": art,
    }


def _control_articulations(spec: RunSpec) -> list[ArticulationSpec]:
    """The articulation specs named by the run's action groups (declaration order)."""
    names: list[str] = []
    for group in spec.action_spec.groups:
        if group.articulation not in names:
            names.append(group.articulation)
    by_name = {art.name: art for art in spec.articulations}
    return [by_name[name] for name in names if name in by_name]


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


def _effective_profile(
    art: ArticulationSpec,
    profile: RobotProfile,
    spec: BackendSpec,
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
        asset_format = spec.asset_formats[0]
    else:
        asset_format, _ = select_robot_asset(
            effective, backend=spec.name, backend_formats=spec.asset_formats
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


def _prepare_articulation_models(
    spec: RunSpec, backend: BackendSpec, asset_plan: AssetPlan | None
) -> RunSpec:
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
    articulations re-select in :func:`_effective_profile` and fail there with
    the teaching error, while a non-control declaration is simply not composed.
    """
    from unigym.assets.asset_ref import AssetRefError
    from unigym.assets.release import is_release_ref, resolve_release_ref

    injected = spec.robot_profiles or {}
    prepared: list[ArticulationSpec] = []
    changed = False
    for art in spec.articulations:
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
        changed = True
    return replace(spec, articulations=tuple(prepared)) if changed else spec


def _selected_asset_path(
    profile: RobotProfile, asset_format: str, asset_plan: AssetPlan | None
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


def _effective_contacts(build: _ProfileBuild) -> ContactSensorInventory | None:
    """The articulation's explicitly declared contact inventory (or None)."""
    return build["spec"].contacts


def _contact_declarations(
    builds: dict[str, _ProfileBuild],
    *,
    asset_plan: AssetPlan | None = None,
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
        profile = build["profile"]
        asset_format = build["asset_format"]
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


def _control_profiles(spec: RunSpec, backend: BackendSpec) -> dict[str, _ProfileBuild]:
    """Build the effective profile of every profile-backed control articulation."""
    builds: dict[str, _ProfileBuild] = {}
    injected = spec.robot_profiles
    for art in _control_articulations(spec):
        try:
            seed = _profile_for(art, injected)
        except (AttributeError, KeyError, NotImplementedError, ValueError):
            # profile-less articulations are legal when every action group
            # declares its joints explicitly (the action surface has no
            # profile-set selector); the run still needs one profile-backed
            # robot articulation (checked by the caller).
            continue
        profile, asset_format = _effective_profile(art, seed["profile"], backend)
        spec_art = seed["spec"]
        if spec_art.actuation is None and profile.actuation:
            spec_art = replace(spec_art, actuation=profile.actuation)
        builds[art.name] = {
            "profile": profile,
            "params": seed["params"],
            "spec": spec_art,
            "asset_format": asset_format,
        }
    return builds


def _realize_profiles(
    bindings: BackendBindings,
    builds: dict[str, _ProfileBuild],
    asset_plan: AssetPlan | None,
) -> dict[str, object] | None:
    """Build every backend robot realization through the injected seam.

    ``None`` means the backend consumes the neutral profiles directly.
    """
    factory = bindings.robot_realizer
    if factory is None:
        return None
    realizer = factory()
    return {
        name: realizer(
            build["profile"], spec=build["spec"], params=build["params"], asset_plan=asset_plan
        )
        for name, build in builds.items()
    }


def _reject_removed_actuator_sources(cfg: dict[str, JsonValue]) -> None:
    """Reject the removed top-level actuator/gain config sources."""
    if "actuator" in cfg:
        raise ValueError(
            "run config declares the removed top-level `actuator:` override; "
            "declare explicit `ActuationGroup` records on each "
            "`articulations[].actuation` instead"
        )
    env_value = cfg.get("env")
    env_cfg = env_value if isinstance(env_value, dict) else {}
    params_value = env_cfg.get("params")
    params = params_value if isinstance(params_value, dict) else {}
    removed = sorted(
        key for key in ("actuators", "kp", "kd", "hand_kp", "hand_kd") if key in params
    )
    if removed:
        raise ValueError(
            f"env.params declares removed actuator/gain keys {removed}; declare "
            f"explicit `ActuationGroup` records on each "
            f"`articulations[].actuation` instead"
        )


def _build_actuation_plans(
    articulations: Sequence[ArticulationSpec],
    profiles: Mapping[str, RobotProfile],
    action_spec: OrderedActionSpec,
    backend: str,
) -> dict[str, tuple[ResolvedActuationGroup, ...]]:
    """Resolve each driven articulation's actuation plan (exactly-once).

    The coverage universe is the action-group driven joints of each
    articulation; passive joints are excluded and every driven joint must be
    covered by exactly one declared group.
    """
    driven_by_articulation: dict[str, list[str]] = {}
    for group in action_spec.groups:
        driven = driven_by_articulation.setdefault(group.articulation, [])
        for joint in group.joints:
            if joint not in driven:
                driven.append(joint)
    plans: dict[str, tuple[ResolvedActuationGroup, ...]] = {}
    for art in articulations:
        driven = driven_by_articulation.get(art.name, [])
        if not driven:
            continue
        profile = profiles.get(art.name)
        groups = art.actuation
        if groups is None and profile is not None and profile.actuation:
            groups = profile.actuation
        if groups is None or not groups:
            raise ValueError(
                f"articulation {art.name!r} declares driven joints but no "
                f"`actuation`; declare at least one ActuationGroup covering "
                f"the driven joints {driven} (there is no implicit default law)"
            )
        joint_sets = dict(profile.joint_sets) if profile is not None else None
        resolved = resolve_actuation_groups(
            groups,
            articulation=art.name,
            joints=tuple(driven),
            joint_sets=joint_sets,
            passive_joints=art.passive_joints,
        )
        for row in resolved:
            validate_actuation_group(row.group, backend=backend)
        plans[art.name] = resolved
    return plans


def _build_robot_and_props(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    runtime: BackendRuntime,
    device: str,
    num_envs: int,
    env_spacing: float,
    config_dir: str,
    asset_plan: AssetPlan | None,
) -> _RobotBundle:
    """Step 1: policy profile(s) + actuator/terrain/prop + adapter."""
    backend_label = runtime.spec.name
    # Every robot factory returns neutral data; backends that need an
    # engine object build it through their explicit robot realizer seam.
    builds = _control_profiles(spec, runtime.spec)
    if not builds:
        raise ValueError(
            "no profile-backed control articulation: declare an `action_spec:` "
            "group over a registered robot articulation (split authoring "
            "shape) | hint: e.g. action_spec: [{name: g1, articulation: g1, "
            "joints: [...], target: position, role: body}] plus a policies: "
            "binding {adapter: <name>, groups: [[g1, g1]]}"
        )
    first_name = next(iter(builds))
    profile = builds[first_name]["profile"]
    profiles = {name: build["profile"] for name, build in builds.items()}
    robot_realizations = _realize_profiles(runtime.bindings, builds, asset_plan)
    # terrain preset is a backend construction face; backends without one
    # serve their own ground (e.g. the floor geom of the MJ XML scene).  A
    # programmatic ``Run(world=World.terrain...)`` carries the native
    # Terrain IR on the spec and the backend builds the preset itself.
    terrain: object | None = None
    if runtime.bindings.build_terrain is not None:
        terrain_factory = runtime.bindings.build_terrain()
        terrain = terrain_factory(cfg, num_envs, env_spacing, spec.terrain)
    from unigym.adapters import build_adapter
    from unigym.props import build_prop_manager

    prop_manager = build_prop_manager(
        _config_dict(cfg.get("props")),
        num_envs=num_envs,
        env_spacing=env_spacing,
        device=device,
        base_dir=config_dir,
        backend=backend_label,
        asset_plan=asset_plan,
        prop_backend=runtime.bindings.prop_backend,
        mujoco_prop_backend=backend_runtime("mujoco").bindings.prop_backend,
    )
    if prop_manager is not None:
        print(f"[collect] props enabled: " f"{[s.name for s in prop_manager.specs]}", flush=True)
    adapter_section = _config_dict(cfg.get("adapter"))
    if adapter_section is None:
        raise TypeError("run config 'adapter' section must be a mapping")
    adapter = build_adapter(adapter_section, num_envs=num_envs, device=device)
    # hierarchical adapters generate their own command each step ->
    # no command sampler; the self-generated command is recorded instead.
    generates_command = bool(adapter.generates_command)
    articulation_body_sets, contact_assets = _contact_declarations(
        builds,
        asset_plan=asset_plan,
    )
    return {
        "profile": profile,
        "profiles": profiles,
        "asset_formats": {name: build["asset_format"] for name, build in builds.items()},
        "robot_realizations": robot_realizations,
        "terrain": terrain,
        "prop_manager": prop_manager,
        "adapter": adapter,
        "generates_command": generates_command,
        "policy_dt": _effective_policy_dt(spec, adapter),
        "articulation_body_sets": articulation_body_sets,
        "contact_assets": contact_assets,
    }


def _boundary_asset_plan(
    loader: PackLoader | None,
    env_cfg: Mapping[str, JsonValue],
) -> AssetPlan | None:
    """Resolve the run's one asset boundary.

    A pack loader owns every reference.  Without one, a routed scene provider
    still needs a boundary so absolute asset references resolve; an explicit
    empty discovery does that and fails ``pack:`` references honestly at
    resolution.  A run with neither has nothing to resolve, so the plan stays
    ``None``.

    Args:
        loader: The run's pack loader, or ``None``.
        env_cfg: The run's ``env`` config section.

    Returns:
        The boundary :class:`AssetPlan`, or ``None``.
    """
    from unigym.assets.plan import AssetPlan
    from unigym.packs.loader import discover

    if loader is not None:
        return AssetPlan(loader)
    params = env_cfg.get("params")
    if isinstance(params, dict) and params.get("scene_provider") is not None:
        return AssetPlan(discover([]))
    return None
