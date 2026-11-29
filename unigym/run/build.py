"""build_live: the ONE construction point for a run.

Turns a frozen :class:`~unigym.run.spec.RunSpec` into the live env, sync
runner and bridge -- robot profile + adapter, prop/camera/contact managers,
env compile, recorder/director/timeline/bridge, sink composition, rewind
providers and run metadata.  It never spawns processes, writes pid markers or
parses argv; the CLI/lifecycle owns those.

Construction order is the pre-split ``collect_cli.main`` order, moved
verbatim: prop -> adapter -> camera -> contact -> env ->
writer/logger -> director/timeline -> sinks -> replay -> bridge -> rewind
providers.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypeGuard, TypedDict, cast

import numpy as np

from unigym._typing import JsonValue, is_json_object
from unigym.assets.asset_ref import select_asset_format
from unigym.robots.assets import select_robot_asset
from unigym.actuators.ir import (
    ResolvedActuationGroup,
    resolve_actuation_groups,
    validate_actuation_group,
    validate_drive_law_matrix,
)
from unigym.backends.bindings import BackendBindings
from unigym.backends.compose import BackendRuntime, backend_runtime
from unigym.camera import CameraSet
from unigym.capabilities.selection import select_backend
from unigym.capabilities.specs import BackendSpec, backend_spec
from unigym.core.identity import RobotIdentity, RunIdentity
from unigym.env.backends import build_env_backend
from unigym.env.backends.base import BackendContractError
from unigym.logger import DataCollectLogger
from unigym.recorder import build_recorder
from unigym.robots import build_robot_profile
from unigym.robots.base import validate_body_bindings
from unigym.runtime.actions import OrderedActionGroup, OrderedActionSpec, resolve_control_dt
from unigym.runtime.controllers import (
    articulation_facts,
    build_control_plan,
    build_control_runtimes,
    control_key,
)
from unigym.sink import Sink, StoppingSink
from unigym.terminations import (
    TerminationGroup,
    build_termination_group,
)

from .sink import CollectSinkSpec, SinkSpec, effective_sink_name
from .spec import ReplaySpec, RunSpec

if TYPE_CHECKING:
    from typing import Protocol

    from unigym.adapters.base import Adapter
    from unigym.assets.plan import AssetPlan
    from unigym.cameras.manager import CameraManager
    from unigym.commands.base import CommandSampler
    from unigym.contacts.manager import ContactManager
    from unigym.director import Director
    from unigym.env.backends.base import EnvBackend
    from unigym.env.native import NativeHandle
    from unigym.env.obs import ObservationConfig
    from unigym.io.writer import ShardWriter
    from unigym.language.base import LanguageGenerator
    from unigym.packs.loader import PackLoader
    from unigym.props.base import PropManager
    from unigym.recorder import Recorder
    from unigym.robots.base import CanonicalBodyId, RobotProfile
    from unigym.runner.base import Runner
    from unigym.runtime.bridge import Bridge, MetricsSource
    from unigym.runtime.controllers import ControlRuntime
    from unigym.runtime.rewind_providers import RewindStateProvider
    from unigym.scenes.articulation import (
        ArticulationSpec,
        ContactSensorInventory,
    )
    from unigym.trace.replay import TraceReplay
    from unigym.values import ValuePublisher
    from unigym.watchers.timeline import EventLog, TimelineSink

    from .api import Run
    from .sink import SinkFactory

    class RunEnv(EnvBackend, Protocol):
        """Env backend plus the run-layer wiring and snapshot faces.

        ``adapter_groups`` (policy ownership) and ``adapter_joint_targets``
        (the joint -> kind validation partition) are stamped by
        :func:`build_live`; the snapshot/restore pair is the rewind face (all
        registered backends implement it, and rewind gates on the SNAPSHOT
        trait before use).  ``effective_action_groups`` is the consumer-side
        action table (authored groups + backend-declared prop groups); it is
        metadata for sinks/runners, never backend routing input.
        """

        adapter_groups: dict[str, tuple[tuple[str, str], ...]]
        adapter_joint_targets: dict[str, dict[tuple[str, str], str]]
        effective_action_groups: tuple[OrderedActionGroup, ...]
        declared_cameras: CameraSet

        def snapshot(self) -> object:
            """Capture the engine state for a rewind checkpoint."""
            ...

        def restore(self, state: object) -> None:
            """Restore a state captured by :meth:`snapshot`."""
            ...

        def native(self, backend: str) -> NativeHandle:
            """Return the backend's unstable native escape hatch."""
            ...


@dataclass(frozen=True)
class _LiveRun:
    """The live resources one build produces; ``Run`` adopts these fields.

    ``bridge`` is ``None`` for an external-only run: that runner owns no
    collect bridge, sink chain or output stack.
    """

    env: RunEnv
    runner: Runner
    bridge: Bridge | None
    artifacts_dir: Path | None
    out_dir: str | None


#: Backends whose explicit selection is verified against the live stack
#: before any env construction (missing stack/wrong major/newton extra ->
#: ``BackendSelectionError``).  The mujoco family keeps its historical build
#: path: a d0-style run must stay buildable without an engine probe.
_ISAACLAB_FAMILY_BACKENDS = frozenset({"isaaclab2", "isaaclab3_physx", "isaaclab3_newton"})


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


class _SensingBundle(TypedDict):
    camera_manager: CameraManager | None
    contact_manager: ContactManager | None
    effective_lighting: JsonValue
    director_cfg: dict[str, JsonValue] | None
    events_cfg: object | None
    """Backend-built DR events object; opaque to the run layer."""
    recorder: Recorder | None
    """The sync output recorder; ``None`` for an external-only build."""


class _EnvBundle(TypedDict):
    env: RunEnv
    artifacts_dir: Path | None
    out_dir: str
    sampler: CommandSampler | None
    command_dim: int
    policy_dt: float
    language_gen: LanguageGenerator | None
    lang_interval: int


class _SinkBundle(TypedDict):
    director: Director | None
    sink: Sink
    timeline: TimelineSink
    event_log: EventLog
    metrics_source: MetricsSource | None
    stop_when: Callable[[], bool] | None
    watch_specs: list[dict[str, JsonValue]] | None


class _WiringBundle(TypedDict):
    bridge: Bridge
    sink: Sink
    replay: TraceReplay | None
    rewind_providers: list[RewindStateProvider]
    stop_when: Callable[[], bool]


class _RunMeta(TypedDict, total=False):
    framework: str
    created: str
    run_name: str
    config_file: str
    config: dict[str, JsonValue]
    seed: int
    num_envs: int
    steps: int
    policy_dt: float | None
    sim_dt: float
    schema_version: int
    articulations: dict[str, dict[str, JsonValue]]
    command_dim: int
    obs_collect_overridden: bool
    language_generator: str | None
    language_interval_steps: int
    terminations: JsonValue
    init_pose: JsonValue
    camera_enabled: bool
    director_enabled: bool
    contacts: dict[str, dict[str, JsonValue]]
    watch_file: str | None
    overrides: list[dict[str, JsonValue]]
    label: str
    adapter_params: dict[str, JsonValue]
    adapter_overrides: list[str]
    observations: dict[str, JsonValue] | None


DATA_SCHEMA_VERSION = 6
"""The run data schema version (v6: typed observation schema)."""


def _config_int(value: JsonValue) -> int:
    """Narrow a config scalar to an int (bool/int/float/str only)."""
    if isinstance(value, bool) or isinstance(value, (int, float, str)):
        return int(value)
    raise TypeError(f"expected an integer config value, got {value!r}")


def _config_float(value: JsonValue) -> float:
    """Narrow a config scalar to a float (bool/int/float/str only)."""
    if isinstance(value, bool) or isinstance(value, (int, float, str)):
        return float(value)
    raise TypeError(f"expected a numeric config value, got {value!r}")


def _config_list(value: JsonValue) -> list[JsonValue] | None:
    """Narrow a config value to a list section (None when absent)."""
    return value if isinstance(value, list) else None


def _config_dict(value: JsonValue) -> dict[str, JsonValue] | None:
    """Narrow a config value to a mapping section (None when absent)."""
    return value if isinstance(value, dict) else None


def _config_str(value: JsonValue, default: str | None = None) -> str | None:
    """Narrow a config scalar to a string (default when absent/other)."""
    return value if isinstance(value, str) else default


def _config_bool(value: JsonValue, default: bool = False) -> bool:
    """Narrow a config scalar to a bool (default when absent/other)."""
    return value if isinstance(value, bool) else default


def _is_str_iterable(value: object) -> TypeGuard[Iterable[str]]:
    """True for a non-string iterable of names (catalog-style faces)."""
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes))


def _load_watch_specs(path: str) -> list[dict[str, JsonValue]]:
    """Load a watcher pack file as JSON-object specs (fail-fast upstream)."""
    from unigym.watchers import load_watch_yaml

    raw = load_watch_yaml(path)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if is_json_object(item)]


def _lighting_json(values: Mapping[str, float]) -> dict[str, JsonValue]:
    """Project a backend lighting default into the JSON config shape."""
    return {str(key): float(value) for key, value in values.items()}


def _policy_hz(policy_dt: float | None) -> float | None:
    """The wall render scheduler's clock (camera_contract §16).

    ``1 / policy_dt`` where ``policy_dt`` is the EFFECTIVE policy period
    (binding-declared or the adapter fallback); None when no positive period
    is declared (probe doubles).
    """
    dt = float(policy_dt or 0.0)
    return (1.0 / dt) if dt > 0 else None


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


def _adapter_self_command_dim(adapter: Adapter) -> int:
    """The adapter's self-generated command width (0 when undeclared)."""
    value = getattr(adapter, "self_command_dim", 0)
    return int(value) if isinstance(value, (int, float, str)) else 0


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


def _announce_artifacts(path: str | Path | None) -> None:
    """Print the run-artifact destination (or the off switch)."""
    if path is None:
        print("[collect] run artifacts: off", flush=True)
    else:
        print(f"[collect] run artifacts: {path}", flush=True)


def _build_replay(spec: ReplaySpec, num_envs: int) -> TraceReplay | None:
    """Trace replay source for --replay (toolkit B; fail-fast at bind)."""
    if not spec.path:
        return None
    from unigym.trace.replay import ReplayError, TraceReplay

    try:
        replay = TraceReplay(spec.path, mode=spec.mode, strict=spec.strict, key=spec.key)
        info: dict[str, JsonValue] = replay.bind(num_envs)
        if spec.freeze_rng:
            frozen: dict[str, JsonValue] = replay.freeze_rng()
            print(
                f"[replay] rng frozen: faces={frozen['faces']} " f"seed={frozen['seed']}",
                flush=True,
            )
        print(
            f"[replay] bound: mode={info['mode']} every={info['every']} "
            f"coverage={info['coverage']} ticks raw_key={info['raw_key']}",
            flush=True,
        )
        return replay
    except ReplayError as e:
        raise SystemExit(f"[replay] error: {e} | hint: {e.hint}") from e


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


def _fixture_prop_names(prop_manager: PropManager | None) -> set[str]:
    """Contact-owner fixture classification for the declared props.

    Anchored articulated props (``articulation`` / ``usd_articulation``) are
    fixtures; every free/rigid kind -- including ``free_articulation`` -- is an
    object.  A fixture ref for a free prop therefore fails inventory resolution
    with candidates instead of silently flipping ownership.
    """
    if prop_manager is None:
        return set()
    return {s.name for s in prop_manager.specs if s.type in ("articulation", "usd_articulation")}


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


def _camera_base_mount(
    cameras_cfg: JsonValue,
    profiles: Mapping[str, RobotProfile],
    asset_formats: Mapping[str, str],
) -> JsonValue:
    """Fill each body camera's explicit mount from the effective profile.

    The run layer owns the effective profile, so a ``body`` rig that declares
    neither ``attach`` nor an explicit ``prim_path`` receives the profile's
    ``base_body`` native name as its explicit ``attach``.  There is no
    implicit mount: a profile without a base body leaves the camera untouched
    and the backend boundary fails with the declared body names.
    """
    if not isinstance(cameras_cfg, list) or not cameras_cfg:
        return cameras_cfg
    profile_name, profile = next(iter(profiles.items()), (None, None))
    if profile is None or profile_name is None or profile.base_body is None:
        return cameras_cfg
    asset_format = asset_formats.get(profile_name)
    if not asset_format:
        return cameras_cfg
    native = profile.body_bindings[profile.base_body].names.get(asset_format)
    if not native:
        return cameras_cfg
    out: list[JsonValue] = []
    for entry in cameras_cfg:
        rig_value = entry.get("rig") if is_json_object(entry) else None
        if not is_json_object(entry) or not is_json_object(rig_value):
            out.append(entry)
            continue
        rig = dict(rig_value)
        rtype = str(rig.get("type", "")).strip().lower()
        if rtype != "body" or str(rig.get("attach") or "").strip():
            out.append(entry)
            continue
        if rig.get("prim_path") is not None:
            out.append(entry)
            continue
        rig["attach"] = native
        updated = dict(entry)
        updated["rig"] = rig
        out.append(updated)
    return out


def _build_sensing(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    runtime: BackendRuntime,
    device: str,
    num_envs: int,
    profiles: Mapping[str, RobotProfile],
    asset_formats: Mapping[str, str],
    articulation_body_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    contact_assets: Mapping[str, str],
    adapter: Adapter,
    policy_dt: float,
    prop_manager: PropManager | None,
    observations: ObservationConfig,
    *,
    with_recorder: bool,
) -> _SensingBundle:
    """Step 2: camera/contact managers + lighting/director/events/recorder.

    ``with_recorder`` is false only for an external-only build: the recorder is
    a sync output resource and must not be constructed there.
    """
    backend_label = runtime.spec.name
    # camera manager built from the declared cameras + observations.camera
    # (sensors must join the scene cfg prior to cloning; also feeds the
    # backend capability gate).  Requires --enable_cameras (kit camera
    # pipeline); depth alias obs keys are served only by an explicitly
    # declared ``depth`` camera.
    # An enabled recorder's camera_ref is passed as a ref so a video-only
    # rig (not consumed by the adapter) is instantiated too.
    from unigym.cameras import build_camera_manager
    from unigym.contacts import build_contact_manager

    rec_cfg = _config_dict(cfg.get("recorder")) or {}
    rec_ref = rec_cfg.get("camera_ref") if rec_cfg.get("enabled") else None
    cameras_cfg = _camera_base_mount(cfg.get("cameras"), profiles, asset_formats)
    camera_face = runtime.bindings.camera_backend
    rig_builder = camera_face() if camera_face is not None else None
    camera_manager = build_camera_manager(
        cameras_cfg,
        observations.camera,
        enable_cameras=spec.enable_cameras,
        refs=[rec_ref] if rec_ref else None,
        backend=backend_label,
        policy_hz=_policy_hz(policy_dt),
        num_envs=num_envs,
        rig_builder=rig_builder,
    )
    if camera_manager is not None:
        print(
            f"[collect] cameras enabled: {camera_manager.names} "
            f"(keys: {sorted(str(k) for k in camera_manager.camera_keys())})",
            flush=True,
        )
    # contact manager built from the declared contact groups, BEFORE the
    # env (its ContactSensorCfgs must join the scene cfg prior to cloning on
    # isaaclab; docs/contracts/contacts_contract.md).  No ``contacts:`` section ->
    # None -> zero code paths in the env (baseline protocol).
    # Every group body is an explicit typed {owner: ...} ref; the run layer
    # supplies the articulation order/body-set table and the declared prop
    # names, and the backend resolves refs against its native inventory.
    contact_manager = build_contact_manager(
        cfg.get("contacts"),
        backend=backend_label,
        device=device,
        articulation_names=tuple(art.name for art in spec.articulations),
        articulation_body_sets=articulation_body_sets,
        prop_names=([s.name for s in prop_manager.specs] if prop_manager is not None else None),
        articulated_props=(_fixture_prop_names(prop_manager) if prop_manager is not None else None),
        contact_assets=dict(contact_assets),
        contact_factory=runtime.bindings.contact_backend,
    )
    if contact_manager is not None and prop_manager is not None:
        # object props used as contact sensors must activate the physics
        # contact reporter before the scene spawn (IsaacLab2 spawner form).
        prop_manager.require_contact_sensors(contact_manager.referenced_prop_names())
    # default lights: a textured usd prop on isaaclab without scene
    # fill light renders as a black silhouette -- when the config declares
    # NO env.lighting and a usd prop is present, enable dome + distant by
    # default (an explicit env.lighting section always wins verbatim;
    # dome_intensity: 0 disables the fill light).
    env_section = _config_dict(cfg.get("env")) or {}
    effective_lighting: JsonValue = env_section.get("lighting")
    if (
        effective_lighting is None
        and runtime.spec.default_lighting is not None
        and prop_manager is not None
        and prop_manager.has_usd_props
    ):
        effective_lighting = _lighting_json(runtime.spec.default_lighting)
        print(
            "[collect] usd prop default lights: dome 600 + distant " "(override via env.lighting)",
            flush=True,
        )
    observations.validate(
        articulations=[art.name for art in spec.articulations],
        contacts=[spec.name for spec in (contact_manager.specs if contact_manager else ())],
        objects=(prop_manager.names if prop_manager is not None else ()),
        cameras=(camera_manager.names if camera_manager is not None else ()),
        sites=None,
    )
    if contact_manager is not None:
        print(
            f"[collect] contacts enabled: "
            f"{[s.name for s in contact_manager.specs]} "
            f"(keys: {sorted(contact_manager.keys())})",
            flush=True,
        )
    # director mode : the --direct flag is the ONLY opt-in face.
    # director_cfg rides into the env builders so the mujoco spec-side
    # injection (gripper mocap body + weld slots) happens pre-compile;
    # without --direct it stays None and the model is byte-identical.
    director_cfg: dict[str, JsonValue] | None = None
    if spec.direct:
        director_cfg = {"enabled": True}
        gripper = (_config_dict(cfg.get("director")) or {}).get("gripper")
        if gripper:
            director_cfg["gripper"] = gripper
        print(
            "[collect] director mode ON (--direct): direct.* commands "
            "enabled; episodes touched by commands are marked directed",
            flush=True,
        )
    events_cfg: object | None = None
    randomization = _config_dict(cfg.get("randomization")) or {}
    events_section = randomization.get("events")
    if events_section:
        if runtime.bindings.build_events is None:
            raise ValueError(
                f"the '{backend_label}' backend does not implement " "randomization.events"
            )
        events_factory = runtime.bindings.build_events()
        events_cfg = events_factory(events_section)
    # the recorder binds an explicitly declared in-scene camera
    # only (recorder.camera_ref REQUIRED; no self-built camera path).  The
    # camera_manager MUST be built before this call (above).  An external-only
    # build owns no recorder: the caller records output.
    recorder: Recorder | None = None
    if with_recorder:
        recorder = build_recorder(rec_cfg, num_envs=num_envs, camera_manager=camera_manager)
        if recorder.enabled:
            print(
                f"[collect] camera recording enabled "
                f"(ref {recorder.camera_ref}, env {recorder.record_env}, "
                f"interval {recorder.record_interval})",
                flush=True,
            )
    return {
        "camera_manager": camera_manager,
        "contact_manager": contact_manager,
        "effective_lighting": effective_lighting,
        "director_cfg": director_cfg,
        "events_cfg": events_cfg,
        "recorder": recorder,
    }


def _build_env_and_sampler(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    env_cfg: dict[str, JsonValue],
    runtime: BackendRuntime,
    device: str,
    num_envs: int,
    profile: RobotProfile,
    adapter: Adapter,
    prop_manager: PropManager | None,
    terrain: object | None,
    camera_manager: CameraManager | None,
    contact_manager: ContactManager | None,
    effective_lighting: JsonValue,
    director_cfg: dict[str, JsonValue] | None,
    events_cfg: object | None,
    recorder: Recorder | None,
    policy_dt: float | None = None,
    controls: Sequence[ControlRuntime] | None = None,
    profiles: Mapping[str, RobotProfile] | None = None,
    robot_realizations: Mapping[str, object] | None = None,
    asset_plan: AssetPlan | None = None,
    actuation_plans: Mapping[str, tuple[ResolvedActuationGroup, ...]] | None = None,
    observations: ObservationConfig | None = None,
) -> _EnvBundle:
    """Step 3: env compile + sampler/language wiring."""
    from unigym.registration import RegistrationPhase, at_least_phase

    at_least_phase(RegistrationPhase.BACKEND_BUILD)
    if runtime.spec.name not in _ISAACLAB_FAMILY_BACKENDS:
        _materialize_pack_actuators(spec, runtime.spec.name)
    # the run output dir resolves BEFORE the backend build: the recorded
    # scene artifacts are written during env construction
    # and land under <run output dir>/scene/.  The daemon drops the run.json
    # ledger (as run.json.pending-<mypid>) into out_dir BEFORE the worker
    # starts, so "exists"/"non-empty" is no longer the collision signal --
    # a dir holding ONLY our pending ledger is OURS (the daemon created it
    # moments ago for this very run); any real data (shards/meta/summary/
    # videos or a previous run's ledger) rotates to the timestamped sibling.
    # The pid tag means a shared-name spawn can never clobber the previous
    # run's ledger.
    out_dir = spec.output.out_dir
    if out_dir is None:
        raise RuntimeError("run output directory is unresolved")
    artifacts_dir = (
        Path(spec.output.artifacts_dir) if spec.output.artifacts_dir is not None else None
    )
    env_kwargs_factory = runtime.bindings.env_kwargs
    if env_kwargs_factory is None:
        raise TypeError(f"backend {runtime.spec.name!r} declares no env_kwargs factory")
    env_kwargs_builder = env_kwargs_factory()
    extra_kwargs = env_kwargs_builder(
        env_cfg,
        artifacts_dir,
        spec.world_base,
        spec,
        controls=controls,
        profiles=profiles,
        robot_realizations=robot_realizations,
        backend_options=spec.backend_options,
        actuation_plans=actuation_plans,
    )
    # The backend factory returns the structural EnvBackend contract; the run
    # layer stamps the RunEnv wiring face (groups/targets/snapshot) below.
    env: RunEnv = cast(
        "RunEnv",
        build_env_backend(
            runtime.spec.name,
            robot_profile=profile,
            adapter=adapter,
            terrain_cfg=terrain,
            num_envs=num_envs,
            env_spacing=_config_float(env_cfg.get("env_spacing", 4.0)),
            decimation=_config_int(env_cfg.get("decimation", 4)),
            sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
            events_cfg=events_cfg,
            recorder=recorder,
            prop_manager=prop_manager,
            lighting=effective_lighting,
            init_pose=cfg.get("init_pose"),
            camera_manager=camera_manager,
            contact_manager=contact_manager,
            director_cfg=director_cfg,
            observations=observations,
            device=device,
            asset_plan=asset_plan,
            # backend-specific params (yaml env.params; mujoco: spawn_height /
            # spawn_xy / spawn_yaw / kp / kd backend defaults).  The run-level
            # world_base is
            # an explicit kwarg, never an env.params key.  isaaclab's
            # IsaaclabEnv does not accept this key -> isaaclab-only parity.
            # The artifact dir is an explicit mujoco kwarg (not an
            # env.params key): it is run wiring, never scene configuration.
            **extra_kwargs,
        ),
    )
    _announce_artifacts(artifacts_dir)
    from unigym.commands import build_sampler
    from unigym.language import build_generator

    command_section = _config_dict(cfg.get("command"))
    if command_section is None:
        raise TypeError("run config 'command' section must be a mapping")
    sampler = (
        None
        if bool(adapter.generates_command)
        else build_sampler(command_section, num_envs=num_envs, device=device)
    )
    command_dim = sampler.dim if sampler is not None else _adapter_self_command_dim(adapter)
    if policy_dt is None:
        policy_dt = _effective_policy_dt(spec, adapter)
    language_section = _config_dict(cfg.get("language"))
    language_gen = build_generator(language_section)
    lang_interval = _config_int((language_section or {}).get("interval_steps", 1))
    if language_gen is not None:
        print(
            f"[collect] language generator: {type(language_gen).__name__} "
            f"(interval={lang_interval})",
            flush=True,
        )
    return {
        "env": env,
        "artifacts_dir": artifacts_dir,
        "out_dir": out_dir,
        "sampler": sampler,
        "command_dim": command_dim,
        "policy_dt": policy_dt,
        "language_gen": language_gen,
        "lang_interval": lang_interval,
    }


def _initializer_reset_seed(cfg: dict[str, JsonValue]) -> int | None:
    """Declared initializer seed (scene-preset or legacy reset block)."""
    env_section = _config_dict(cfg.get("env")) or {}
    params = _config_dict(env_section.get("params")) or {}
    init = params.get("initializer")
    if isinstance(init, dict):
        init_params = _config_dict(init.get("params")) or {}
        seed = init_params.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            return None
        return int(seed)
    legacy = params.get("reset")
    if isinstance(legacy, dict):
        seed = legacy.get("seed")
        if isinstance(seed, int) and not isinstance(seed, bool):
            return int(seed)
    return None


def _world_id(world_base: JsonValue) -> str | None:
    """Stable world identifier from the resolved world base declaration."""
    if isinstance(world_base, str) and world_base:
        return world_base
    if isinstance(world_base, dict):
        for key in ("name", "id", "type", "path", "mjcf", "urdf", "usd"):
            value = world_base.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _run_identity(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    env: RunEnv,
    num_envs: int,
    seed: int,
    policy_dt: float,
) -> RunIdentity:
    """Complete RunIdentity stamped on every built run."""
    env_cfg = _config_dict(cfg.get("env")) or {}
    sim_dt = _config_float(env_cfg.get("sim_dt", 0.005))
    articulations: list[RobotIdentity] = []
    for name, runtime in (env.articulations or {}).items():
        profile = runtime.profile
        profile_name = profile.name if profile is not None else str(name)
        articulations.append(RobotIdentity(name=str(name), profile=str(profile_name)))
    schema = getattr(getattr(env, "obs", None), "schema", None)
    return RunIdentity(
        backend=str(spec.backend),
        device=str(env.device),
        num_envs=int(num_envs),
        seed=int(seed),
        policy_dt=float(policy_dt),
        sim_dt=float(sim_dt),
        reset_seed=_initializer_reset_seed(cfg),
        world_id=_world_id(spec.world_base),
        articulations=tuple(articulations),
        observation_schema_version=int(getattr(schema, "version", 1) or 1),
        model_revision=int(getattr(env, "model_revision", 0) or 0),
    )


def _sink_stop_when(sink: Sink | None) -> Callable[[], bool] | None:
    """Return a sink's read-only stop predicate, or ``None`` when absent."""
    if isinstance(sink, StoppingSink) and callable(sink.stop_when):
        return sink.stop_when
    return None


def _combine_stop(
    first: Callable[[], bool] | None,
    second: Callable[[], bool] | None,
) -> Callable[[], bool] | None:
    """OR two optional stop predicates, preserving the single-predicate object.

    Polling is read-only and short-circuits in argument order, so the first
    predicate's stop decision wins without calling the second.
    """
    if first is None:
        return second
    if second is None:
        return first
    return lambda: bool(first() or second())


def _metrics_source_for(sink: Sink | None) -> MetricsSource | None:
    """Return the sink's bridge telemetry feed when it structurally declares one."""
    if sink is None:
        return None
    required = ("metrics_drain", "metrics_task", "metrics_progress")
    if not all(callable(getattr(sink, member, None)) for member in required):
        return None
    from unigym.runtime.bridge import MetricsSource

    if isinstance(sink, MetricsSource):
        return sink
    return None


def _build_collect_sink(
    *,
    env: RunEnv,
    writer: ShardWriter,
    logger: DataCollectLogger,
    language_gen: LanguageGenerator | None,
    lang_interval: int,
    recorder: Recorder,
    adapter: Adapter,
    num_envs: int,
    total_steps: int,
    device: str,
    policy_dt: float,
    out_dir: str,
    seed: int,
    command_dim: int,
    action_groups: Sequence[OrderedActionGroup] = (),
) -> Sink:
    """Construct the build-owned :class:`CollectSink` from existing resources.

    This is the one resolver target for ``kind: collect``.  The collect-only
    resources stay here in the build and never enter :class:`SinkContext`.
    """
    from unigym.runner.sinks import CollectSink

    # Read-only build-time facts: the collect sink keeps no live env, and a
    # zero-tick run still writes an honest per-articulation summary.  Body
    # controls key their facts by articulation; the historical last-write-wins
    # behavior for multiple body controls is preserved.
    control_snapshot = tuple(build_control_plan(_control_rows(env.controls)))
    articulation_snapshot = {
        control.articulation: articulation_facts(env.articulations[control.articulation], control)
        for control in _body_controls(env)
    }
    return CollectSink(
        writer=writer,
        logger=logger,
        language_gen=language_gen,
        lang_interval=lang_interval,
        recorder=recorder,
        adapter=adapter,
        controls=control_snapshot,
        articulation_facts=articulation_snapshot,
        num_envs=num_envs,
        total_steps=total_steps,
        device=device,
        policy_dt=policy_dt,
        out_dir=out_dir,
        seed=seed,
        command_dim=command_dim,
        action_groups=action_groups,
    )


#: Small build-side resolver table for core built-in sink kinds.  This is
#: deliberately not another ``mode`` branch: an entry here owns construction
#: with the build-private collect resources.
_BUILTIN_SINK_RESOLVERS: dict[str, Callable[..., Sink]] = {"collect": _build_collect_sink}


def _build_sinks(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    env: RunEnv,
    adapter: Adapter,
    writer: ShardWriter,
    logger: DataCollectLogger,
    language_gen: LanguageGenerator | None,
    lang_interval: int,
    recorder: Recorder,
    num_envs: int,
    total_steps: int,
    device: str,
    policy_dt: float,
    out_dir: str,
    seed: int,
    command_dim: int,
    contact_manager: ContactManager | None,
    values: ValuePublisher,
    action_groups: Sequence[OrderedActionGroup] = (),
    selections: Sequence[CollectSinkSpec | SinkSpec] = (),
    selected_sink_factories: Sequence[SinkFactory | None] = (),
) -> _SinkBundle:
    """Step 5: director + timeline + explicit sink composition.

    The caller normalizes ``sinks:`` / ``sink:`` / the absent default into one
    ordered ``selections`` list; this function builds exactly that chain.  The
    run identity is stamped on the env and handed to every custom sink,
    regardless of which sinks were selected.
    """
    from unigym.runner.sinks import FanOutSink

    # director (before the sinks so a directed run can label episodes):
    # status_fn wires in after the bridge exists
    director: Director | None = None
    if spec.direct:
        from unigym.director import Director

        director = Director(
            env=env,
            contact_manager=contact_manager,
            cfg=_config_dict(cfg.get("director")) or {},
            out_dir=out_dir,
            director_ops=backend_runtime(spec.backend).bindings.director_ops,
        )

    # timeline (§3): the unified events.jsonl stream + shared writer
    # (read-only observers -- zero perturbation of recording/physics)
    from unigym.watchers import EventLog, TimelineSink

    watch_specs: list[dict[str, JsonValue]] | None = None
    if spec.watch:
        watch_specs = _load_watch_specs(spec.watch)  # fail-fast, pre-mount
        print(
            f"[collect] watchers born-armed: {len(watch_specs)} " f"from {spec.watch}", flush=True
        )
    event_log = EventLog(out_dir)
    timeline = TimelineSink(
        event_log, contact_keys=(contact_manager.keys() if contact_manager is not None else [])
    )

    from .sink import SinkContext, build_custom_sink

    run_identity = _run_identity(spec, cfg, env, num_envs, seed, policy_dt)
    setattr(env, "run_identity", run_identity)
    collect_kwargs: dict[str, object] = {
        "env": env,
        "writer": writer,
        "logger": logger,
        "language_gen": language_gen,
        "lang_interval": lang_interval,
        "recorder": recorder,
        "adapter": adapter,
        "num_envs": num_envs,
        "total_steps": total_steps,
        "device": device,
        "policy_dt": policy_dt,
        "out_dir": out_dir,
        "seed": seed,
        "command_dim": command_dim,
        "action_groups": tuple(action_groups),
    }
    built_sinks: list[Sink] = []
    for declaration, factory in zip(selections, selected_sink_factories, strict=True):
        if isinstance(declaration, CollectSinkSpec):
            resolver = _BUILTIN_SINK_RESOLVERS.get(declaration.kind)
            if resolver is None:
                raise RuntimeError(f"no build resolver for core sink kind {declaration.kind!r}")
            built_sinks.append(resolver(**collect_kwargs))
            continue
        if factory is None:
            raise RuntimeError("custom sink factory resolved without a declaration")
        ctx = SinkContext(
            spec=spec,
            out_dir=out_dir,
            num_envs=num_envs,
            policy_dt=policy_dt,
            seed=seed,
            action_groups=tuple(action_groups),
            run_identity=run_identity,
            options=declaration.options,
            values=values,
        )
        built_sinks.append(build_custom_sink(factory, ctx))
    primary_sink: Sink
    if len(built_sinks) == 1:
        primary_sink = built_sinks[0]
    else:
        names: list[str] = []
        for declaration in selections:
            name = effective_sink_name(declaration)
            if name is None:
                raise RuntimeError(
                    "a multi-sink selection needs an explicit name for every declaration"
                )
            names.append(name)
        primary_sink = FanOutSink(named=tuple(zip(names, built_sinks, strict=True)))
    stop_when: Callable[[], bool] | None = None
    for child in built_sinks:
        stop_when = _combine_stop(stop_when, _sink_stop_when(child))
    sink = primary_sink
    # adapter-provided diagnostics sinks (generic hook, engine stays
    # adapter-agnostic): mounted AHEAD of the standard chain so extra keys
    # they write land before the standard sinks buffer the same step
    for extra_sink in adapter.extra_sinks(env, out_dir):
        sink = FanOutSink(extra_sink, sink)
    return {
        "director": director,
        "sink": sink,
        "timeline": timeline,
        "event_log": event_log,
        "metrics_source": next(
            (feed for child in built_sinks if (feed := _metrics_source_for(child)) is not None),
            None,
        ),
        "stop_when": stop_when,
        "watch_specs": watch_specs,
    }


def _build_bridge_and_wiring(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    backend_label: str,
    env: RunEnv,
    adapter: Adapter,
    camera_manager: CameraManager | None,
    out_dir: str,
    metrics_source: MetricsSource | None,
    sink: Sink,
    timeline: TimelineSink,
    director: Director | None,
    event_log: EventLog,
    watch_specs: list[dict[str, JsonValue]] | None,
    stop_when: Callable[[], bool] | None,
    num_envs: int,
    scene_ops_factory: Callable[[], object] | None = None,
) -> _WiringBundle:
    """Step 6: replay + bridge + runtime attach + rewind providers."""
    from unigym.runner.sinks import FanOutSink

    # trace replay source (toolkit B): fail-fast BEFORE the bridge/worker
    # mounts so a bad trace can never leak a zombie SHM segment
    replay = _build_replay(spec.replay, num_envs)
    # runtime worker (run-slimming): EVERY run mounts the SHM
    # worker (status + interval frame publish + command slot) -- engine
    # zero-change, shutdown arrives as bridge.shutdown_requested during
    # sink.on_step and is honoured through the engine's existing stop_when
    # seam (normal break -> on_run_end teardown, no exception plumbing).
    from unigym.runtime.bridge import Bridge, make_run_id
    from unigym.runtime.metrics import StepClock

    # Metrics read only the policy step period.  Narrow the live backend to
    # that capability at the composition boundary; an absent step_dt keeps
    # the metrics writer's historical "no sim time / no step count" behavior.
    step_clock = env if isinstance(env, StepClock) else None

    bridge = Bridge(
        make_run_id(spec.run_name),
        camera_manager,
        camera=_config_str(spec.bridges["serve_camera"]),
        frame_capacity=int(_config_float(spec.bridges["serve_frame_mb"]) * 1024 * 1024),
        config=os.path.abspath(spec.config_path),
        out_dir=out_dir,
        state_dir=_config_str(spec.bridges["serve_state_dir"]),
        observation_keys=env.obs.schema.record_keys(),
        paused=_config_bool(spec.bridges["serve_pause"]),
        log_path=_config_str(spec.bridges["run_log"]),
        # typed queries: effective config snapshot (startup
        # fail-fast on oversize) + sink telemetry feed (episode rings;
        # None when no sink declares a feed)
        config_doc=cfg,
        metrics_source=metrics_source,
        env=step_clock,
    )
    # runtime debug console: step/inspect/save_npz handlers on
    # the bridge dispatch table (docs/contracts/console_contract.md)
    from unigym.console import attach as attach_console

    attach_console(bridge, env=env, adapter=adapter, out_dir=out_dir)
    # scene face: cmd-16 typed query -- curated scene tree
    # (lazy cache) + live state (per-query sampling); zero engine writes
    from unigym.runtime.scene import attach as attach_scene

    robot_name = next(iter(getattr(env, "articulations", {}) or {}), None)
    if robot_name is None:
        raise RuntimeError(
            "scene face: the env exposes no articulation name; the run must "
            "declare at least one articulation (no implicit robot name)"
        )
    attach_scene(
        bridge,
        env,
        backend_label,
        robot_name=robot_name,
        scene_ops_factory=scene_ops_factory,
    )
    # watchers: cmd-15 handler + per-tick hook (before the step gate);
    # born-armed specs came from --watch (fail-fast parsed above).
    # watcher artifacts live under <runtime_dir>/watch/<run_id>/
    # (watch/ + watchers.json; design §2) -- events.jsonl stays in the
    # run's output dir (the daemon tail-face reads it there).
    from unigym import runtime_dirs
    from unigym.watchers import attach as attach_watchers

    watcher_engine = attach_watchers(
        bridge,
        adapter=adapter,
        out_dir=runtime_dirs.watch_dir(bridge.run_id),
        event_log=event_log,
        specs=watch_specs,
    )
    # director: command handler on cmd 14 + live status feed
    if director is not None:
        from unigym.director import attach as attach_director

        director.status_fn = bridge.read_status
        attach_director(bridge, director)
    else:
        # guard gate (contract §0.2/§6): no --direct -> every direct.*
        # command is rejected fail-fast (the attempt still lands in the
        # shared command log)
        from unigym.director import Rejector

        log = Path(out_dir) / "director" / "commands.jsonl" if out_dir else None
        bridge.register_command("direct", Rejector(log).handle)
    if director is not None:
        sink = FanOutSink(sink, director)  # sinks first, then director
    sink = FanOutSink(sink, timeline)  # timeline, then the bridge
    sink = FanOutSink(sink, bridge)
    base_stop = stop_when

    def _stop_when() -> bool:
        return bool(bridge.shutdown_requested) or (base_stop() if base_stop is not None else False)

    stop_when = _stop_when

    # rewind face: the providers are constructed here; the
    # controller attach needs the engine (built by the CLI after this).
    # providers: the sink facilities' open-episode state joins every
    # checkpoint payload and is restored fail-fast with the engine+adapter
    from unigym.runtime.rewind_providers import build_rewind_providers

    initializer: object | None = getattr(env, "_initializer", None)
    rewind_providers = build_rewind_providers(sink, initializer=initializer)
    # watcher specs + trigger state + window cache ride the checkpoint so a
    # hot-added/cleared watcher set is reverted with the rest of the branch.
    rewind_providers.append(watcher_engine)
    # freeze face (freeze paradigm): skill halt -> world freeze.
    # Engine-thread park hook for adapters that declare it (agent_g1);
    # a no-op mount for every other adapter.
    from unigym.runtime.freeze import attach as attach_freeze

    attach_freeze(bridge, adapter)
    # born-paused truth: a --serve_pause run parks via the gate at
    # construction -- adopt that park as the time proxy's command
    # truth so /health.paused is honest from tick 0
    set_paused: object = getattr(adapter, "set_time_truth_paused", None)
    if _config_bool(spec.bridges["serve_pause"]) and callable(set_paused):
        set_paused(True)
    return {
        "bridge": bridge,
        "sink": sink,
        "replay": replay,
        "rewind_providers": rewind_providers,
        "stop_when": stop_when,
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


def _core_termination_group(spec: RunSpec, cfg: dict[str, JsonValue]) -> TerminationGroup:
    """Build the core termination group for the run's termination mode.

    ``core`` (the default) constructs the group from the config
    ``terminations:`` section.  ``external`` returns an empty group that never
    fires: the task layer owns termination, so core must not mask any row.
    """
    if spec.termination_mode == "external":
        return TerminationGroup()
    return build_termination_group(_config_list(cfg.get("terminations")))


def _materialize_pack_actuators(spec: RunSpec, backend: str) -> None:
    """Materialize the pack actuator implementations for *backend*.

    The registration gate enforces the backend's legal phase, so this helper
    is called at ASSEMBLE for IsaacLab and at BACKEND_BUILD for the MuJoCo
    family.
    """
    from unigym.packs.actuators import materialize_actuator_implementations

    materialize_actuator_implementations(spec.pack_runtime, backend)


def _assert_env_ownership(env: RunEnv) -> None:
    """Fail fast when a Run-built env lacks the ownership surface.

    ``assert_backend_contract`` stays minimal so offline fakes that only
    satisfy the collection contract remain valid; this check runs only at the
    ``Run`` build boundary after the run layer stamped the plan/action-group/
    declaration fields.
    """
    data_attrs = (
        "profile",
        "model_set",
        "action_groups",
        "control_plan",
        "camera_manager",
        "prop_manager",
        "contact_manager",
        "declared_cameras",
    )
    missing = [name for name in data_attrs if not hasattr(env, name)]
    # Property-backed faces are checked on the class so a lazy property
    # (``query``) is not executed at build time.
    missing += [name for name in ("model", "query") if not hasattr(type(env), name)]
    if missing:
        raise BackendContractError(
            f"backend env {type(env).__name__} does not implement the Run "
            f"ownership surface; missing: {missing}"
        )


def build_live(spec: RunSpec) -> _LiveRun:
    """Construct every live resource of one run from ``spec`` (no driving)."""
    from unigym.registration import RegistrationPhase, at_least_phase, seal_runtime

    at_least_phase(RegistrationPhase.ASSEMBLE)
    from .spec import reject_external_outputs, require_runner_kind

    require_runner_kind(spec.runner_kind, spec.config_path)
    cfg = spec.cfg
    backend_label = spec.backend
    _reject_removed_actuator_sources(cfg)
    # Explicit selection is verified at the build boundary for the isaaclab
    # family: a missing stack / wrong major / missing newton extra raises
    # ``BackendSelectionError`` here instead of surfacing later as a
    # ``TypeError`` on ``env_kwargs is None``.  The returned canonical name is
    # re-resolved so downstream faces use the verified identity.
    spec_backend = backend_spec(backend_label)
    if spec_backend.name in _ISAACLAB_FAMILY_BACKENDS:
        canonical = select_backend(spec_backend.name)
        backend_label = canonical
        _materialize_pack_actuators(spec, canonical)
    runtime = backend_runtime(backend_label)
    loader = spec.pack_runtime
    # The runner kind is frozen in the spec.  Only a sync run owns the collect
    # output stack (sink/writer/logger/recorder/bridge); an external run leaves
    # every output to its caller and must not be configured to create one.
    output_enabled = spec.runner_kind == "sync"
    if not output_enabled:
        reject_external_outputs(
            runner_kind=spec.runner_kind,
            custom_sink=spec.custom_sink,
            sinks=spec.sinks,
            direct=spec.direct,
            bridges=spec.bridges,
            recorder=spec.recorder,
            config_path=spec.config_path,
        )
    # Normalize the one sink selection surface BEFORE any engine allocation:
    # an explicit ``sinks:`` list wins, a custom ``sink:`` shorthand is the sole
    # sink, and an absent selection keeps the historical single collect sink.
    selections: tuple[CollectSinkSpec | SinkSpec, ...]
    if not output_enabled:
        selections = ()
    elif spec.sinks is not None:
        selections = spec.sinks
    elif spec.custom_sink is not None:
        selections = (spec.custom_sink,)
    else:
        selections = (CollectSinkSpec(),)
    # Resolve configured sink factories before env construction: a bad import
    # path must fail here, never after a half-built backend.
    from .sink import resolve_sink_factory

    selected_sink_factories: tuple[SinkFactory | None, ...] = tuple(
        (
            resolve_sink_factory(declaration, spec.config_path)
            if isinstance(declaration, SinkSpec)
            else None
        )
        for declaration in selections
    )
    seed = spec.seed
    import torch

    from unigym.values import ValueStore

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = spec.device
    env_value = cfg["env"]
    env_cfg: dict[str, JsonValue] = env_value if isinstance(env_value, dict) else {}
    col_value = cfg["collect"]
    col_cfg: dict[str, JsonValue] = col_value if isinstance(col_value, dict) else {}
    num_envs = _config_int(env_cfg["num_envs"])
    total_steps = _config_int(col_cfg["steps"])
    # reset policy (docs/contracts/runner_contract.md §5): no clock due exists;
    # reset_on_termination merges terminated rows.  runner.reset_mask_fn is
    # a reserved key (not deserialized here; inject via SyncRunner).
    reset_on_termination = bool(spec.runner.get("reset_on_termination", False))
    env_spacing = _config_float(env_cfg.get("env_spacing", 4.0))
    config_dir = os.path.dirname(os.path.abspath(spec.config_path))

    asset_plan = _boundary_asset_plan(loader, env_cfg)
    spec = _prepare_articulation_models(spec, runtime.spec, asset_plan)

    robot = _build_robot_and_props(
        spec, cfg, runtime, device, num_envs, env_spacing, config_dir, asset_plan
    )
    profile = robot["profile"]
    profiles = robot["profiles"]
    robot_realizations = robot["robot_realizations"]
    adapter = robot["adapter"]
    prop_manager = robot["prop_manager"]
    policy_dt = robot["policy_dt"]
    # RunSpec.action_spec/policies are authoritative.  The actuation laws are
    # resolved first (they own the physical drive), then one ControlRuntime is
    # derived per action group from (group + policy binding + actuation law +
    # backend addresses).  The same resolved rows freeze into the plan.
    actuation_plans = _build_actuation_plans(
        spec.articulations,
        profiles,
        spec.action_spec,
        runtime.spec.name,
    )
    control_runtimes = build_control_runtimes(
        spec.action_spec,
        spec.policies,
        spec.articulations,
        profiles,
        actuation_plans,
        default_control_dt=policy_dt,
    )
    for art_name, plan in actuation_plans.items():
        validate_drive_law_matrix(plan, [c for c in control_runtimes if c.articulation == art_name])
    control_plan = build_control_plan(control_runtimes)
    sensing = _build_sensing(
        spec,
        cfg,
        runtime,
        device,
        num_envs,
        profiles,
        robot["asset_formats"],
        robot["articulation_body_sets"],
        robot["contact_assets"],
        adapter,
        policy_dt,
        prop_manager,
        spec.observations,
        with_recorder=output_enabled,
    )
    built = _build_env_and_sampler(
        spec,
        cfg,
        env_cfg,
        runtime,
        device,
        num_envs,
        profile,
        adapter,
        prop_manager,
        robot["terrain"],
        sensing["camera_manager"],
        sensing["contact_manager"],
        sensing["effective_lighting"],
        sensing["director_cfg"],
        sensing["events_cfg"],
        sensing["recorder"],
        policy_dt=policy_dt,
        controls=control_runtimes,
        profiles=profiles,
        robot_realizations=robot_realizations,
        asset_plan=asset_plan,
        actuation_plans=actuation_plans,
        observations=spec.observations,
    )
    env = built["env"]
    env.adapter_groups = _build_adapter_groups(spec)
    env.adapter_joint_targets = _build_adapter_joint_targets(spec, controls=env.controls)
    if spec.adapter_name:
        adapter._unigym_name = spec.adapter_name
        # articulated-prop action groups are declared by ``objects:`` sugar and
        # materialized by the backend as prop control runtimes; the emitting
        # adapter owns them (the config's action_spec cannot name them).  This
        # policy-ownership table is introspection metadata, not routing input.
        prop_groups = tuple(
            control_key(control) for control in (env.controls or {}).values() if control.prop
        )
        if prop_groups:
            owned = tuple(env.adapter_groups.get(spec.adapter_name, ()))
            env.adapter_groups[spec.adapter_name] = owned + prop_groups
    # consumer-side action table (authored groups + backend-declared prop
    # groups); collect/watchers/trace project onto it.  Never backend input.
    effective_groups = _build_effective_action_groups(spec, env.controls)
    env.control_plan = control_plan
    env.action_groups = effective_groups
    env.declared_cameras = CameraSet(spec.cameras or [])
    # one-release compatibility alias: consumers move to ``env.action_groups``
    env.effective_action_groups = effective_groups
    _assert_env_ownership(env)
    sampler = built["sampler"]
    policy_dt = built["policy_dt"]

    if not output_enabled:
        # External-only build: the caller owns the clock, command, termination
        # and every output.  No sink/writer/logger/recorder/values/replay/
        # bridge/rewind stack is allocated, and no collect output dir is
        # created; the env plus one standalone ExternalRunner is the whole run.
        from unigym.runner.external import ExternalRunner

        seal_runtime()
        return _LiveRun(
            env=env,
            runner=ExternalRunner(env),
            bridge=None,
            artifacts_dir=built["artifacts_dir"],
            out_dir=built["out_dir"],
        )

    recorder = sensing["recorder"]
    assert recorder is not None  # a sync build always constructs the recorder

    # unified termination checks (detection-only; a core termination or a
    # backend-owned due mask ends an episode).  In ``core`` mode the
    # ``terminations:`` section is the explicit source and no default fall
    # group is synthesised when it is omitted.  In ``termination_mode:
    # external`` the core group is empty and never fires: the RL task layer
    # owns terminated/truncated masks.
    term_group = _core_termination_group(spec, cfg)
    print(f"[collect] terminations: {term_group.names} " f"(mode={term_group.mode})", flush=True)

    # label single-writer: the run process stamps its OWN
    # ledger with the display label (pid-aware, no-op without a ledger
    # -- CLI runs keep the label in meta.json only); failures are
    # swallowed by the mutation face (bookkeeping never kills a run).
    if spec.label:
        from unigym.daemon import runrec as _runrec

        _runrec.set_label(built["out_dir"], os.getpid(), spec.label)
    from unigym.adapters.base import Adapter

    meta: _RunMeta = {
        "framework": "unigym",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "run_name": spec.run_name,
        "config_file": os.path.abspath(spec.config_path),
        "config": cfg,
        "seed": seed,
        "num_envs": num_envs,
        "steps": total_steps,
        "policy_dt": policy_dt,
        "sim_dt": _config_float(env_cfg.get("sim_dt", 0.005)),
        # v5 data schema: neutral per-articulation body/contact facts
        # (no body_parts, no foot_names, no foot-derived records).
        "schema_version": DATA_SCHEMA_VERSION,
        "articulations": {
            name: articulation_facts(art, control)
            for name, art in (env.articulations or {}).items()
            for control in [_body_control_for(env, name)]
        },
        "command_dim": built["command_dim"],
        "obs_collect_overridden": (
            type(adapter).compute_obs_collect is not Adapter.compute_obs_collect
        ),
        "language_generator": (
            type(built["language_gen"]).__name__ if built["language_gen"] is not None else None
        ),
        "language_interval_steps": built["lang_interval"],
    }
    # contact force-fact provenance: static owner/frame/unit/bodies metadata
    # lives in meta, never in per-step records.
    contact_manager = sensing["contact_manager"]
    if contact_manager is not None:
        meta["contacts"] = contact_manager.metadata()
    meta["terminations"] = cfg.get("terminations")
    meta["init_pose"] = cfg.get("init_pose")
    meta["camera_enabled"] = recorder.enabled
    # director: static startup face (live state lives in
    # director/status.json + commands.jsonl, contract §7)
    meta["director_enabled"] = bool(spec.direct)
    # watchers: the born-armed pack (reproducibility, §8.6)
    meta["watch_file"] = os.path.abspath(spec.watch) if spec.watch else None
    # effective diff (reproducibility; key ABSENT when no
    # --set so old runs' meta.json stays byte-identical)
    if spec.overrides:
        meta["overrides"] = list(spec.overrides)
    # display label (key ABSENT when no --label: old meta.json stays
    # byte-identical -- same convention as overrides/adapter_params)
    if spec.label:
        meta["label"] = spec.label
    # spawn adapter params bookkeeping (audit chain: which keys the
    # spawn overlay replaced/added and what the spawn carried; keys are
    # ABSENT when no --adapter-params was given)
    if spec.adapter_params:
        meta["adapter_params"] = spec.adapter_params
        meta["adapter_overrides"] = list(spec.adapter_overrides)
    # the run's observation schema snapshot (meta["observations"])
    registry: object = getattr(env, "obs", None)
    schema: object = getattr(registry, "schema", None)
    to_meta: object = getattr(schema, "to_meta", None)
    if isinstance(to_meta, Callable):
        meta["observations"] = to_meta()
    from unigym.io.writer import ShardWriter

    writer = ShardWriter(
        built["out_dir"], shard_steps=_config_int(col_cfg.get("shard_steps", 1000)), meta=dict(meta)
    )
    logger = DataCollectLogger(
        cfg,
        built["out_dir"],
        num_envs,
        total_steps=total_steps,
        policy_dt=policy_dt,
        log_interval=_config_int(col_cfg.get("log_interval", 500)),
    )
    print(f"[collect] output dir: {built['out_dir']}", flush=True)

    # The run's one value store exists BEFORE the sink build: a custom sink
    # receives its publisher as the write-only construction context, and the
    # store predates the bridge/wiring seam so it joins the rewind providers
    # exactly once.  Constructing it after either would leave a producer with
    # no transport.
    values = ValueStore(num_envs, device)
    sinks = _build_sinks(
        spec,
        cfg,
        env,
        adapter,
        writer,
        logger,
        built["language_gen"],
        built["lang_interval"],
        recorder,
        num_envs,
        total_steps,
        device,
        policy_dt,
        built["out_dir"],
        seed,
        built["command_dim"],
        sensing["contact_manager"],
        values.publisher("sink"),
        effective_groups,
        selections,
        selected_sink_factories,
    )
    wiring = _build_bridge_and_wiring(
        spec,
        cfg,
        backend_label,
        env,
        adapter,
        sensing["camera_manager"],
        built["out_dir"],
        sinks["metrics_source"],
        sinks["sink"],
        sinks["timeline"],
        sinks["director"],
        sinks["event_log"],
        sinks["watch_specs"],
        sinks["stop_when"],
        num_envs,
        scene_ops_factory=runtime.bindings.scene_ops,
    )

    seal_runtime()
    # Command-sampler lifecycle: this is the one live-instance construction
    # seam, so bind the env and the run's value store here exactly once per
    # built run -- before the runner exists.  A run constructs exactly one
    # runner kind, so there is no later selection that could rebind.
    if sampler is not None:
        sampler.bind_env(env)
        sampler.bind_values(values)
    # the store joins the checkpoint payload once (runner-owned provider);
    # its values persist until overwritten -- no automatic clear/reset.
    wiring["rewind_providers"].append(values)

    # The one default SyncRunner owns the policy output stack.  It receives
    # every constructed resource exactly once; the returned _LiveRun adopts
    # that same runner instead of storing a second copy.
    from unigym.runner.sync import SyncRunner, _adapter_joint_targets_for
    from unigym.runtime.rewind_providers import RunnerLifecycleProvider

    runner_cfg = spec.runner
    runner = SyncRunner.from_build(
        cfg,
        runner_cfg,
        env,
        adapter=adapter,
        sampler=sampler,
        termination=term_group,
        sink=wiring["sink"],
        writer=writer,
        logger=logger,
        recorder=recorder,
        replay=wiring["replay"],
        values=values,
        rewind_providers=wiring["rewind_providers"],
        stop_when=wiring["stop_when"],
        artifacts_dir=built["artifacts_dir"],
        out_dir=built["out_dir"],
        reset_on_termination=reset_on_termination,
        reset_mask_fn=runner_cfg.get("reset_mask_fn"),
        auto_reset=bool(runner_cfg.get("auto_reset", True)),
        adapter_joint_targets=_adapter_joint_targets_for(
            env,
            spec.adapter_name or getattr(adapter, "_unigym_name", None),
        ),
        action_groups=effective_groups,
        control_dt=policy_dt,
    )
    wiring["rewind_providers"].append(RunnerLifecycleProvider(runner))
    return _LiveRun(
        env=env,
        runner=runner,
        bridge=wiring["bridge"],
        artifacts_dir=built["artifacts_dir"],
        out_dir=built["out_dir"],
    )


def build_run(spec: RunSpec) -> Run:
    """Build one ``Run`` session around an already frozen *spec*.

    This is the CLI/test entry point that skips config parsing and returns the
    public :class:`~unigym.run.api.Run` with live resources attached.
    """
    from .api import Run

    return Run._from_spec(spec).build()
