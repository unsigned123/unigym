"""RunConfig: the pure-data construction intent of one run.

``build_spec(cfg, args)`` performs the pre-engine half of the old inline
``collect_cli.main`` path -- content-key normalization, scene-preset
resolution, placeholder expansion, label/override validation, the required
runner kind and the CLI overrides -- and freezes the result into a
:class:`RunConfig`.  It never
builds an engine object: profiles, adapters, managers, envs and the bridge
are all constructed by :func:`unigym.run._build.build_live`.

The input ``cfg`` dict is deep-copied first, so callers may reuse their
parsed yaml document.
"""

from __future__ import annotations

import copy
import json
from argparse import Namespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Literal, TypeAlias

from unigym._typing import (
    JsonValue,
    is_json_list,
    is_json_object,
    is_pair,
)
from unigym.capabilities.specs import backend_spec, validate_backend_options
from unigym.capabilities.traits import CANONICAL_BACKENDS, known_backends
from unigym.core.paths import expand_placeholders
from unigym.observation import ObservationConfig, ObsConfigError
from unigym.runtime.actions import (
    OrderedActionConfig,
    PolicyBinding,
)
from unigym.runtime.controllers import validate_policy_bindings
from unigym.runtime.controls import ControlError
from unigym.scenes.articulation import (
    ArticulationError,
    ArticulationConfig,
    normalize_articulations,
)
from unigym.scenes.recipe import normalize_content_keys
from unigym.scene_presets import (
    BackendBinding,
    apply_scene_preset,
    reject_legacy_scene_keys,
)

if TYPE_CHECKING:
    from unigym.robots.base import RobotProfile

#: Placeholder spellings that make a config an asset-bearing document.  They
#: are resolved (or rejected as removed) by ``expand_placeholders``; the
#: composition boundary must supply an explicit runtime/context for them.
_ASSET_REF_MARKERS = ("${UNIGYM_ASSET_ROOT}", "${UNIGYM_ASSET_PACK}")

#: Supported termination ownership modes.  ``core`` builds the termination
#: group from the config ``terminations:`` section (today's behavior);
#: ``external`` disables core terminations so an external task layer (the RL
#: TaskEnv) owns every terminated/truncated mask.
_TERMINATION_MODES = ("core", "external")

RunnerKind: TypeAlias = Literal["sync", "external"]
"""The required runner kinds a run may construct."""

RUNNER_KIND_NAMES: tuple[RunnerKind, ...] = ("sync", "external")
"""The canonical runner kinds, in declaration order."""

if TYPE_CHECKING:
    from unigym.packs.loader import PackLoader
    from unigym.scenes.terrain import Terrain


@dataclass(frozen=True)
class RunConfig:
    """Frozen construction intent: data only, no live engine resources."""

    cfg: dict[str, JsonValue]
    config_path: str
    run_name: str
    seed: int
    backend: str
    backend_params: dict[str, JsonValue]
    #: backend-private options selected from ``env.backend_options.<backend>``
    #: and validated against the registry's ``options_schema``.
    backend_options: dict[str, JsonValue]
    #: the normalized articulation list (the old ``robot:`` block
    #: was removed).  Articulations are pure authoring data (no control mode).
    articulations: tuple[ArticulationConfig, ...]
    #: the ordered action groups: every driven joint is covered by exactly
    #: one group; undriven joints are declared in passive_joints.
    action_spec: OrderedActionConfig
    #: the policy bindings: which adapter owns which ``(articulation, group)``
    #: action group, plus optional control_dt/agent metadata.
    policies: tuple[PolicyBinding, ...]
    adapter: dict[str, JsonValue]
    adapter_name: str | None
    adapter_params: dict[str, JsonValue]
    adapter_overrides: tuple[str, ...]
    #: the parsed ``observations:`` declaration (config-declared sources).
    observations: ObservationConfig
    recorder: dict[str, JsonValue]
    bridges: dict[str, JsonValue]
    #: termination ownership mode: ``core`` (default; the config's
    #: ``terminations:`` section is the source) or ``external`` (core builds an
    #: empty never-firing group and the task layer owns termination).
    termination_mode: str
    runner: dict[str, JsonValue]
    #: The required runner kind chosen at Run construction and frozen here.
    #: ``build_live`` constructs exactly this kind; it never selects one later.
    runner_kind: RunnerKind
    overrides: tuple[dict[str, JsonValue], ...]
    label: str | None
    num_envs: int
    total_steps: int
    device: str
    #: optional native terrain IR (programmatic ``Run(world=...)``);
    #: not serialized into the yaml config today.
    terrain: JsonValue | Terrain | None = None
    #: static primitive declarations (``World.add``, programmatic runs) the
    #: isaaclab backend maps to native static colliders; empty for
    #: config-backed runs.  Not serialized into the yaml config today.
    static_shapes: tuple[JsonValue, ...] = ()
    #: the caller's pack loader (non-serialized): scene/asset lookups and
    #: robot profile resolution read through it.  Never written to cfg/ledger.
    pack_runtime: PackLoader | None = None
    #: complete RobotProfile objects injected by the programmatic profile
    #: path, keyed by articulation name.  Non-serialized: these bypass the
    #: registry factory lookup only.
    robot_profiles: Mapping[str, RobotProfile] | None = None
    #: resolved external component selections (config names or profile
    #: expansion); core built-ins are always built and are not listed here.
    components: tuple[ComponentSelection, ...] = ()
    #: the selected component profile name, or ``None`` for explicit names.
    component_profile: str | None = None


@dataclass(frozen=True, slots=True)
class ComponentSelection:
    """One resolved external-component selection from config or a profile."""

    name: str
    options: Mapping[str, JsonValue] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        from unigym.components.spec import freeze_component_options
        from unigym.errors import ConfigError

        if not isinstance(self.name, str) or not self.name:
            raise ConfigError(
                f"component selection name must be a non-empty string, got {self.name!r}"
            )
        object.__setattr__(
            self,
            "options",
            freeze_component_options(
                self.options, field_name=f"component selection {self.name!r} options"
            ),
        )


_COMPONENT_SELECTION_KEYS = frozenset({"name", "options"})
_ILLEGAL_COMPONENT_SELECTION_KEYS = frozenset(
    {
        "factory",
        "entrypoint",
        "class",
        "phase",
        "priority",
        "requires",
        "api",
        "template",
        "components",
        "kind",
    }
)


def _component_selector_present(cfg: dict[str, JsonValue]) -> bool:
    """Whether a config carries a non-empty external-component selector."""
    if "component_profile" in cfg and cfg.get("component_profile") is not None:
        return True
    components = cfg.get("components")
    if components is None:
        return False
    if not isinstance(components, list):
        return True
    return bool(components)


def _selection(
    name: object,
    options: object,
    *,
    config_path: str,
) -> ComponentSelection | None:
    """Validate one selection; return ``None`` for a legal core built-in name."""
    from unigym.components.registry import COMPONENT_FACTORY_REGISTRY
    from unigym.components.spec import CORE_COMPONENT_NAMES
    from unigym.errors import ConfigError

    if not isinstance(name, str) or not name:
        raise ConfigError(
            f"{config_path}: component selection name must be a non-empty string, " f"got {name!r}"
        )
    if options is None:
        raw_options: dict[str, JsonValue] = {}
    else:
        from unigym.components.errors import ComponentRegistrationError
        from unigym.components.spec import freeze_component_options

        try:
            raw_options = dict(
                freeze_component_options(
                    options, field_name=f"component selection {name!r} options"
                )
            )
        except ComponentRegistrationError as err:
            raise ConfigError(f"{config_path}: {err}") from err
    if name in CORE_COMPONENT_NAMES:
        if raw_options:
            raise ConfigError(
                f"{config_path}: core built-in component {name!r} takes no options; "
                "it is always built and is legal only as a dependency target"
            )
        return None
    if name not in COMPONENT_FACTORY_REGISTRY:
        raise ConfigError(
            f"{config_path}: component {name!r} is not registered; known components "
            f"are {sorted(COMPONENT_FACTORY_REGISTRY)}"
        )
    return ComponentSelection(name=name, options=raw_options)


def _parse_component_selections(
    cfg: dict[str, JsonValue],
    config_path: str,
) -> tuple[tuple[ComponentSelection, ...], str | None]:
    """Resolve the config's component selector or profile into selections."""
    from unigym.components.registry import component_profile
    from unigym.errors import ConfigError

    has_components = "components" in cfg
    has_profile = "component_profile" in cfg
    if has_components and has_profile:
        raise ConfigError(
            f"{config_path}: `components` and `component_profile` are mutually "
            "exclusive; select explicit names OR one profile"
        )
    if has_components:
        raw = cfg.get("components")
        if not isinstance(raw, list):
            raise ConfigError(
                f"{config_path}: `components` must be a list of {{name, options}} "
                f"entries, got {type(raw).__name__}"
            )
        selections: list[ComponentSelection] = []
        seen: set[str] = set()
        for index, entry in enumerate(raw):
            if not isinstance(entry, Mapping):
                raise ConfigError(
                    f"{config_path}: components[{index}] must be a mapping, got "
                    f"{type(entry).__name__}"
                )
            illegal = sorted(str(key) for key in entry if key in _ILLEGAL_COMPONENT_SELECTION_KEYS)
            if illegal:
                raise ConfigError(
                    f"{config_path}: components[{index}] declares illegal key(s) "
                    f"{illegal}; component metadata lives in ComponentSpec. Legal "
                    f"fields: {sorted(_COMPONENT_SELECTION_KEYS)}"
                )
            unknown = sorted(str(key) for key in entry if key not in _COMPONENT_SELECTION_KEYS)
            if unknown:
                raise ConfigError(
                    f"{config_path}: components[{index}] declares unknown key(s) "
                    f"{unknown}; legal fields: {sorted(_COMPONENT_SELECTION_KEYS)}"
                )
            name = entry.get("name")
            if not isinstance(name, str) or not name:
                raise ConfigError(
                    f"{config_path}: components[{index}].name must be a non-empty "
                    f"string, got {name!r}"
                )
            if name in seen:
                raise ConfigError(f"{config_path}: component {name!r} is selected more than once")
            seen.add(name)
            selection = _selection(name, entry.get("options"), config_path=config_path)
            if selection is not None:
                selections.append(selection)
        _validate_component_dependencies(selections, config_path=config_path)
        return tuple(selections), None

    if has_profile:
        raw_profile = cfg.get("component_profile")
        if not isinstance(raw_profile, str) or not raw_profile:
            raise ConfigError(
                f"{config_path}: `component_profile` must be a non-empty string, "
                f"got {raw_profile!r}"
            )
        profile = component_profile(raw_profile)
        selections = []
        for component in profile.components:
            selection = _selection(
                component,
                profile.options.get(component),
                config_path=config_path,
            )
            if selection is not None:
                selections.append(selection)
        _validate_component_dependencies(selections, config_path=config_path)
        return tuple(selections), raw_profile

    return (), None


def _validate_component_dependencies(
    selections: Sequence[ComponentSelection],
    *,
    config_path: str,
) -> None:
    """Require every selected component's requires target to be selected."""
    from unigym.components.registry import COMPONENT_FACTORY_REGISTRY
    from unigym.components.spec import CORE_COMPONENT_NAMES
    from unigym.errors import ConfigError

    selected = {selection.name for selection in selections} | CORE_COMPONENT_NAMES
    for selection in selections:
        spec = COMPONENT_FACTORY_REGISTRY[selection.name]
        missing = [dependency for dependency in spec.requires if dependency not in selected]
        if missing:
            raise ConfigError(
                f"{config_path}: component {selection.name!r} requires {missing[0]!r}, "
                f"which is not selected; select every dependency explicitly "
                f"(selected: {sorted(selected)})"
            )


def _route_content(
    cfg: dict[str, JsonValue],
    env_cfg: dict[str, JsonValue],
    backend_label: str,
) -> None:
    """Reject the retired ``objects:`` content fill.

    The neutral MuJoCo path serves no runtime props/content fill in N1, so a
    config that still declares one fails closed before any env is constructed
    instead of being silently dropped.
    """
    from unigym.errors import ConfigError

    if cfg.get("content") is None:
        return
    params = env_cfg.get("params")
    scene_provider = params.get("scene_provider") if isinstance(params, dict) else None
    if scene_provider is None:
        raise ConfigError(
            "the 'objects:' content fill (filler/sets/demands) needs a composed "
            "scene | hint: declare 'scene_preset:' with a provider or drop the "
            "content keys (objects.filler)"
        )
    raise ConfigError(
        f"the 'objects:' content spec is not supported by the {backend_label!r} "
        f"backend | hint: the neutral MuJoCo path serves no runtime props in N1; "
        f"drop the content keys (objects.filler)"
    )


_STATIC_SHAPE_HINT = (
    "inline static shapes are mujoco-only; use dynamic=True (props path) "
    "or a static prop/terrain for isaaclab"
)


def _guard_scene_provider_support(
    env_cfg: dict[str, JsonValue],
    backend_label: str,
) -> None:
    """Fail fast when a run declares a scene provider its backend cannot consume."""
    if backend_spec(backend_label).scene_provider_consumer:
        return
    params = env_cfg.get("params")
    scene_name = params.get("scene_provider") if isinstance(params, dict) else None
    if scene_name is None:
        return
    from unigym.errors import ConfigError

    raise ConfigError(
        f"env.params.scene_provider={scene_name!r} is not supported by the "
        f"{backend_label!r} backend (no scene-provider consumer) | hint: "
        f"{_STATIC_SHAPE_HINT}"
    )


def _normalize_articulations(
    cfg: dict[str, JsonValue],
    source: str,
) -> tuple[ArticulationConfig, ...]:
    """Normalize ``cfg['articulations']`` and reject the removed ``robot:``.

    No compatibility alias.  A config still carrying
    the old top-level ``robot:`` block fails fast with the new shape; the
    ``articulations[]`` list is normalized into the frozen neutral IR.  The
    articulation-level ``control:`` block is rejected by the
    articulation normalizer (drives live in ``action_spec`` + ``policies``).
    """
    from unigym.errors import ConfigError

    if "robot" in cfg:
        raise ConfigError(
            "the top-level `robot:` block was removed in v101 A2; declare "
            "`articulations: [{name: <robot>, params: ...}]` plus top-level "
            "`action_spec:` groups and `policies:` bindings instead -- there "
            "is no alias"
        )
    try:
        return normalize_articulations(cfg.get("articulations"))
    except ArticulationError as exc:
        raise ConfigError(f"{source}: {exc}") from exc


def _normalize_action_authoring(
    cfg: dict[str, JsonValue],
    articulations: tuple[ArticulationConfig, ...],
    source: str,
) -> tuple[OrderedActionConfig, tuple[PolicyBinding, ...]]:
    """Normalize/validate ``cfg['action_spec']`` + ``cfg['policies']``.

    The split authoring surface is mandatory: ``action_spec`` declares every
    ordered action group (explicit joints) and ``policies`` binds those groups
    to the adapter that produces them.  The removed ``controls:`` block is
    rejected with a teaching error (no alias).  Every action group must name a
    declared articulation, every policy binding must reference a declared
    group, and no group may be owned by two policies.
    """
    from unigym.errors import ConfigError

    if "controls" in cfg:
        raise ConfigError(
            f"{source}: the top-level `controls:` block was removed; declare "
            f"`action_spec:` action groups (name/articulation/joints/target/"
            f"role) plus `policies:` bindings (adapter/groups[/control_dt/"
            f"agent]) instead -- there is no alias"
        )
    raw_spec = cfg.get("action_spec")
    if isinstance(raw_spec, OrderedActionConfig):
        action_spec = raw_spec
    else:
        if raw_spec is None or not isinstance(raw_spec, (list, tuple)) or not raw_spec:
            raise ConfigError(
                f"{source}: no action_spec declared; the authoring shape requires "
                f"a top-level `action_spec:` list, e.g. `action_spec: [{{name: "
                f"legs, articulation: go1, joints: [...], target: position, "
                f"role: body}}]`"
            )
        try:
            action_spec = OrderedActionConfig.from_mapping(raw_spec)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{source}: action_spec: {exc}") from exc
    declared_articulations = {art.name for art in articulations}
    for group in action_spec.groups:
        if group.articulation not in declared_articulations:
            raise ConfigError(
                f"{source}: action group {group.name!r} names articulation "
                f"{group.articulation!r}, which is not declared; declared "
                f"articulations: {sorted(declared_articulations)}"
            )
    raw_policies = cfg.get("policies")
    if raw_policies is None or not isinstance(raw_policies, (list, tuple)) or not raw_policies:
        raise ConfigError(
            f"{source}: no policies declared; the authoring shape requires a "
            f"top-level `policies:` list, e.g. `policies: [{{adapter: manual, "
            f"groups: [[go1, legs]]}}]`"
        )
    policies: list[PolicyBinding] = []
    for index, entry in enumerate(raw_policies):
        if isinstance(entry, PolicyBinding):
            policies.append(entry)
        elif isinstance(entry, Mapping):
            try:
                policies.append(PolicyBinding.from_mapping(entry))
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{source}: policies[{index}]: {exc}") from exc
        else:
            raise ConfigError(f"{source}: policies[{index}] must be a mapping, got {entry!r}")
    try:
        validate_policy_bindings(action_spec.groups, policies)
    except ControlError as exc:
        raise ConfigError(f"{source}: {exc}") from exc
    declared_adapter = _declared_adapter_name(cfg)
    if declared_adapter is not None:
        bound = sorted({binding.adapter for binding in policies})
        if declared_adapter not in bound:
            raise ConfigError(
                f"{source}: adapter name {declared_adapter!r} owns no policy "
                f"binding; policies name {bound} | hint: the single-adapter "
                f"contract requires `policies[*].adapter` to include "
                f"`adapter.name`"
            )
    return action_spec, tuple(policies)


def _contains_asset_ref(value: JsonValue) -> bool:
    """True when *value* carries a pack reference or a removed token.

    ``release:`` references are deliberately excluded: they are resolved by
    the ``unigym.asset_release`` provider (or the ``unigym_robots`` fallback)
    and never need a pack runtime.
    """
    if isinstance(value, str):
        return value.startswith("pack:") or any(marker in value for marker in _ASSET_REF_MARKERS)
    if isinstance(value, dict):
        return any(_contains_asset_ref(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_asset_ref(item) for item in value)
    return False


def _declares_prop_template(value: JsonValue) -> bool:
    """True when a content block selects a registered prop template."""
    if isinstance(value, dict):
        if isinstance(value.get("template"), str) and value["template"]:
            return True
        return any(_declares_prop_template(item) for item in value.values())
    if isinstance(value, list):
        return any(_declares_prop_template(item) for item in value)
    return False


def _scene_preset_needs_runtime(value: JsonValue) -> bool:
    """True when a ``scene_preset`` value needs a pack runtime to resolve."""
    if isinstance(value, str):
        return True
    if not isinstance(value, dict):
        return False
    if value.get("id") is not None:
        return True
    provider = value.get("provider")
    if not isinstance(provider, str) or not provider:
        return False
    if provider.startswith("_inline_"):
        return False
    from unigym.scenes.providers import registered_scene_providers

    return provider not in registered_scene_providers()


def _declared_adapter_name(cfg: dict[str, JsonValue]) -> str | None:
    """The adapter name declared by the config's ``adapter:`` mapping."""
    adapter = cfg.get("adapter")
    if not isinstance(adapter, Mapping):
        return None
    name = adapter.get("name")
    return name if isinstance(name, str) else None


def _declared_actuation_laws(cfg: dict[str, JsonValue]) -> tuple[str, ...]:
    """Every actuation law name a raw config's articulations declare."""
    arts = cfg.get("articulations")
    if not isinstance(arts, (list, tuple)):
        return ()
    laws: list[str] = []
    for art in arts:
        if not isinstance(art, Mapping):
            continue
        groups = art.get("actuation")
        if not isinstance(groups, (list, tuple)):
            continue
        for group in groups:
            if not isinstance(group, Mapping):
                continue
            law = group.get("law")
            if isinstance(law, str) and law:
                laws.append(law)
    return tuple(laws)


def _needs_actuator_law_runtime(cfg: dict[str, JsonValue]) -> bool:
    """True when a declared law is not a registered/core descriptor."""
    laws = _declared_actuation_laws(cfg)
    if not laws:
        return False
    from unigym.actuator_law import ACTUATOR_LAW_REGISTRY

    return any(law not in ACTUATOR_LAW_REGISTRY for law in laws)


def requires_pack_runtime(cfg: dict[str, JsonValue]) -> bool:
    """True when a run config needs an explicit runtime at its boundary.

    A catalog ``scene_preset`` (or an unregistered inline provider), an adapter
    other than the built-in ``manual``, a ``pack:`` reference (or asset
    placeholder token), or a prop-template selection needs the runtime.  A
    ``release:`` reference does not: it is resolved by the
    ``unigym.asset_release`` provider or the ``unigym_robots`` fallback.  Output
    selection is fixed core composition and never requires a runtime.  The helper is
    the one composition-boundary decision shared by ``Run`` and ``collect_cli``;
    it does not build or cache a runtime.
    """
    if _component_selector_present(cfg):
        return True
    if "scene_preset" in cfg and _scene_preset_needs_runtime(cfg.get("scene_preset")):
        return True
    adapter_name = _declared_adapter_name(cfg)
    if adapter_name is not None and adapter_name != "manual":
        return True
    for section in ("objects", "props"):
        block = cfg.get(section)
        if isinstance(block, dict) and _declares_prop_template(block.get("types")):
            return True
    if _needs_actuator_law_runtime(cfg):
        return True
    return _contains_asset_ref(cfg)


def _require_config(value: object, what: str) -> dict[str, JsonValue]:
    """Narrow a config boundary to a string-keyed JSON mapping."""
    from unigym.errors import ConfigError

    if not is_json_object(value):
        raise ConfigError(f"{what} must be a mapping, got {value!r}")
    return value


def require_backend_name(value: object, source: str, *, key: str = "env.backend") -> str:
    """Return *value* as a canonical backend name or raise ``ConfigError``.

    There is no default: a missing/empty/non-string value and any
    non-canonical spelling (including the removed ``isaaclab`` / ``isaaclab3``
    aliases) fail here with the five canonical names in the hint.
    """
    from unigym.errors import ConfigError

    canonical = ", ".join(CANONICAL_BACKENDS)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            f"{source}: {key} is required (got {value!r}); there is no "
            f"implicit backend default | hint: set {key} to exactly one of: "
            f"{canonical} (the 'isaaclab' / 'isaaclab3' aliases were removed)"
        )
    name = value.strip()
    if name not in CANONICAL_BACKENDS:
        raise ConfigError(
            f"{source}: {key}={value!r} is not a canonical backend | hint: "
            f"choose exactly one of: {canonical} (the 'isaaclab' / "
            "'isaaclab3' aliases were removed)"
        )
    return name


def require_backend(env: Mapping[str, JsonValue], source: str) -> str:
    """Return the explicitly declared canonical ``env.backend`` name."""
    return require_backend_name(env.get("backend"), source)


def _require_str(value: object, what: str) -> str:
    """Narrow a config scalar to a string."""
    from unigym.errors import ConfigError

    if not isinstance(value, str):
        raise ConfigError(f"{what} must be a string, got {value!r}")
    return value


def _as_int(value: object, what: str) -> int:
    """Coerce a config scalar to an int (bool is rejected)."""
    from unigym.errors import ConfigError

    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ConfigError(f"{what} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        raise ConfigError(f"{what} must be an integer, got {value!r}") from None


def _as_positive_int(value: object, what: str) -> int:
    """Coerce a config scalar to a strictly positive integer."""
    from unigym.errors import ConfigError

    number = _as_int(value, what)
    if number <= 0:
        raise ConfigError(f"{what} must be positive, got {number}")
    return number


def _override_result(
    value: object,
) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]]]:
    """Unpack the ``apply_overrides`` result at its untyped boundary."""
    from unigym.errors import ConfigError

    if is_pair(value):
        cfg_part, diffs_part = value
        if is_json_object(cfg_part) and is_json_list(diffs_part):
            diffs: list[dict[str, JsonValue]] = []
            for item in diffs_part:
                if is_json_object(item):
                    diffs.append(item)
            return cfg_part, diffs
    raise ConfigError(f"config overrides returned {type(value).__name__}")


def _adapter_params_result(
    value: object,
) -> tuple[dict[str, JsonValue], list[str]]:
    """Unpack the ``apply_spawn_params`` result at its untyped boundary."""
    from unigym.errors import ConfigError

    if is_pair(value):
        section_part, overrides_part = value
        if is_json_object(section_part) and is_json_list(overrides_part):
            overrides = [str(item) for item in overrides_part]
            return section_part, overrides
    raise ConfigError(f"adapter params returned {type(value).__name__}")


def _parse_termination_mode(
    cfg: dict[str, JsonValue],
    runner_cfg: dict[str, JsonValue],
    config_path: str,
) -> str:
    """Validate the run's termination ownership mode.

    ``core`` (the default) leaves today's behavior untouched: the core builds
    its termination group from ``terminations:``.  ``external`` disables core
    terminations for an RL task layer, so it rejects any core termination
    source and requires a caller-owned reset policy.
    """
    from unigym.errors import ConfigError

    value = cfg.get("termination_mode", "core")
    if not isinstance(value, str) or value not in _TERMINATION_MODES:
        raise ConfigError(
            f"{config_path}: termination_mode={value!r} is not supported "
            f"(one of: {' | '.join(_TERMINATION_MODES)}) | hint: omit the key "
            "for the default 'core' mode"
        )
    if value == "core":
        return value
    terminations = cfg.get("terminations")
    if terminations is not None and not (is_json_list(terminations) and not terminations):
        raise ConfigError(
            f"{config_path}: termination_mode: external owns termination in "
            f"the task layer; 'terminations:' must be absent or empty, got "
            f"{terminations!r} | hint: remove the core terminations or use "
            "termination_mode: core"
        )
    auto_reset = runner_cfg.get("auto_reset")
    if auto_reset is not False:
        raise ConfigError(
            f"{config_path}: termination_mode: external requires an explicit "
            "runner.auto_reset: false so core never resets a terminated row; "
            f"got runner.auto_reset={auto_reset!r} | hint: set "
            "runner.auto_reset: false"
        )
    reset_on_termination = runner_cfg.get("reset_on_termination", False)
    if reset_on_termination is not False:
        raise ConfigError(
            f"{config_path}: termination_mode: external requires "
            "runner.reset_on_termination: false (the caller owns terminated "
            f"row resets); got runner.reset_on_termination="
            f"{reset_on_termination!r}"
        )
    return value


def _reject_removed_runner_keys(
    runner_cfg: dict[str, JsonValue],
    config_path: str,
) -> None:
    """Reject removed runner keys at the config boundary.

    The runner no longer accepts a backend-due injection callback.  Conditions
    and the reset component own reset facts and state writes; a config that
    still declares ``runner.reset_mask_fn`` is a stale contract.
    """
    from unigym.errors import ConfigError

    if "reset_mask_fn" in runner_cfg:
        raise ConfigError(
            f"{config_path}: runner.reset_mask_fn was removed; conditions publish "
            "reset facts and ResetComponent owns the canonical backend reset "
            "| hint: delete runner.reset_mask_fn and use the condition/reset "
            "components"
        )


def _reject_removed_episode_clock(
    env_cfg: dict[str, JsonValue],
    config_path: str,
) -> None:
    """Reject the removed ``env.episode_length_s`` key.

    Core no longer owns an episode clock, so a config that still declares one
    is a stale contract rather than a tunable.  The env section has no closed
    schema, so this explicit check is the fail-fast boundary (otherwise the
    key would be silently ignored).
    """
    from unigym.errors import ConfigError

    if "episode_length_s" in env_cfg:
        raise ConfigError(
            f"{config_path}: env.episode_length_s was removed; core no longer "
            "owns an episode clock. Episode boundaries come only from an "
            "explicit runner.terminate(), an output-owned termination, or a backend-owned "
            "due mask | hint: delete env.episode_length_s and end episodes "
            "explicitly"
        )


def require_runner_kind(kind: str | None, where: str) -> RunnerKind:
    """Validate one required runner kind at a construction boundary."""
    from unigym.errors import ConfigError

    if kind == "sync":
        return "sync"
    if kind == "external":
        return "external"
    raise ConfigError(
        f"{where}: runner kind is required at construction "
        f"(known: {', '.join(RUNNER_KIND_NAMES)}); got {kind!r} | hint: pass "
        f"runner=... to Run()/Run.from_config()/load(), or --runner on the CLI"
    )


def _parse_runner_kind(args: Namespace | SimpleNamespace, config_path: str) -> RunnerKind:
    """Read the required runner kind from the construction arguments."""
    return require_runner_kind(getattr(args, "runner_kind", None), config_path)


def build_spec(
    cfg: dict[str, JsonValue],
    args: Namespace | SimpleNamespace,
    *,
    runtime: PackLoader | None = None,
    robot_profiles: Mapping[str, RobotProfile] | None = None,
) -> RunConfig:
    """Validate/normalize one run config + CLI overrides into a RunConfig.

    The run's ``scene_preset`` resolves through *runtime* after the backend is
    selected (its ``BackendBinding`` drives world-format and backend-param
    selection).  A ``pack:`` / asset reference expands through an
    :class:`~unigym.assets.plan.AssetResolver` built from the same runtime.
    The removed ``mode`` / ``benchmark`` config keys are rejected with teaching
    errors.  This function is session-only: the runner-owned output / replay
    grammar is parsed by :func:`unigym.runner.sync_config.parse_sync_config`,
    which first-party run builders call after this one.
    """
    from unigym.errors import ConfigError
    from unigym.registration import RegistrationPhase, at_least_phase

    at_least_phase(RegistrationPhase.SPEC)
    runner_kind = _parse_runner_kind(args, args.config)
    raw_cfg = copy.deepcopy(cfg)
    reject_legacy_scene_keys(raw_cfg, source=args.config)
    if "mode" in raw_cfg:
        raise ConfigError(
            f"{args.config}: top-level `mode:` was removed; the runner kind is "
            "fixed at construction (`runner='sync'` or `runner='external'`) and "
            "core always builds the built-in collect output component -- there "
            "is no compatibility alias"
        )
    if "benchmark" in raw_cfg:
        raise ConfigError(
            f"{args.config}: top-level `benchmark:` was removed with the built-in "
            "benchmark/evaluation path; core builds no benchmark output component "
            "-- there is no compatibility alias"
        )
    # The content key surface ('objects:') normalizes onto the internal name
    # BEFORE preset resolution; an ``objects.provider`` rejection is a config
    # error at this boundary.
    try:
        cfg = _require_config(normalize_content_keys(raw_cfg, source=args.config), "content keys")
    except ValueError as exc:
        raise ConfigError(f"{args.config}: {exc}") from exc
    early_env = _require_config(cfg.get("env"), "env")
    backend_label = require_backend(early_env, args.config)
    info = backend_spec(backend_label)
    binding = BackendBinding(
        name=info.name,
        asset_formats=info.asset_formats,
        backend_param_keys=info.backend_param_keys,
        known_backends=tuple(known_backends()),
    )
    # The preset resolves BEFORE placeholder expansion so the pack's
    # ${UNIGYM_REPO} tokens ride the same single expansion point as the run yaml.
    cfg = _require_config(
        apply_scene_preset(cfg, runtime=runtime, binding=binding, source=args.config),
        "scene preset",
    )
    context = None
    if runtime is not None:
        from unigym.assets.plan import AssetResolver

        context = AssetResolver(runtime)
    cfg = _require_config(expand_placeholders(cfg, context), "placeholders")
    # run label (display metadata): fail-fast teaching gate BEFORE any
    # build work -- the same rule RunConfig validates at construction.
    from unigym.core.run_ops import check_label

    label_err = check_label(getattr(args, "label", None))
    if label_err:
        raise SystemExit(
            f"[collect] error: --label rejected: {label_err} "
            f"| hint: shorten the label -- it is display "
            f"metadata, never a path component"
        )
    # -s key=val overrides (before any engine-side read so the
    # whole tree sees the effective config; diff -> meta.json)
    from unigym.scripts.config_overrides import apply_overrides, diff_lines, parse_set_args

    overrides = parse_set_args(getattr(args, "set", None))
    cfg, override_diffs = _override_result(apply_overrides(cfg, overrides))
    for line in diff_lines(override_diffs):
        print(f"[collect] {line}", flush=True)
    # spawn adapter params (most specific layer of the adapter section:
    # defaults < config yaml < spawn adapter_params).  The overlay merges
    # into cfg["adapter"] ONLY -- env/cameras are structurally
    # out of its reach.
    from unigym.adapters import AdapterParamsError, apply_spawn_params

    adapter_params: dict[str, JsonValue] = {}
    adapter_overrides: list[str] = []
    raw_params_arg = getattr(args, "adapter_params", None)
    if raw_params_arg:
        try:
            raw_params = json.loads(raw_params_arg)
        except ValueError as e:
            raise SystemExit(
                "[collect] error: --adapter-params is not valid JSON: "
                f"{e} | hint: pass a JSON object of scalar / scalar-list "
                'values, e.g. \'{"name": "manual", '
                '"control_dt": 0.02}\''
            ) from e
        try:
            adapter_section, adapter_overrides = _adapter_params_result(
                apply_spawn_params(_require_config(cfg.get("adapter") or {}, "adapter"), raw_params)
            )
        except AdapterParamsError as e:
            raise SystemExit(
                f"[collect] error: --adapter-params rejected: {e} | "
                f"details: {json.dumps(e.doc, ensure_ascii=False)}"
            ) from e
        cfg["adapter"] = adapter_section
        adapter_params = _require_config(raw_params, "adapter params")
        if adapter_overrides:
            print(f"[collect] adapter params override: " f"{adapter_overrides}", flush=True)
    if "camera_depth" in cfg:
        raise ConfigError(
            f"{args.config}: top-level `camera_depth:` was removed; depth is "
            "served only by an explicitly declared `cameras:` entry named "
            "'depth' (declare the camera geometry explicitly -- the classic "
            "depth-encoder recipe lives in docs/pack_api.md)"
        )
    if "filters" in cfg:
        raise ConfigError(
            f"{args.config}: top-level `filters:` is no longer supported; "
            "episode filtering was removed from the collect pipeline and "
            "episodes are now written directly, one step at a time | hint: "
            "delete the `filters:` section; if you need offline episode "
            "selection, filter the recorded shards after the run"
        )
    env_cfg = _require_config(cfg.get("env"), "env")
    col_cfg = _require_config(cfg.get("collect"), "collect")
    adapter_cfg = _require_config(cfg.get("adapter") or {}, "adapter")
    if getattr(args, "num_envs", None) is not None:
        env_cfg["num_envs"] = args.num_envs
    if getattr(args, "steps", None) is not None:
        col_cfg["steps"] = args.steps
    if getattr(args, "ckpt_dir", None) is not None:
        adapter_cfg["ckpt_dir"] = args.ckpt_dir
        cfg["adapter"] = adapter_cfg
    if getattr(args, "instruction", None) is not None:
        adapter_cfg["instruction"] = args.instruction
        cfg["adapter"] = adapter_cfg
    seed_value = args.seed if getattr(args, "seed", None) is not None else cfg.get("seed", 0)
    seed = _as_int(seed_value, "seed")

    # torch device follows --device (AppLauncher); the env backend also sets
    # cfg.sim.device so SimulationContext lands on the same GPU.
    device = args.device if getattr(args, "device", "cpu") != "cpu" else "cpu"
    # The run's content spec rides env.params into a backend with a content
    # router; the scene provider keys were routed by apply_scene_preset.
    env_cfg = _require_config(cfg.get("env"), "env")

    raw_backend_options = env_cfg.get("backend_options")
    if raw_backend_options is not None and not is_json_object(raw_backend_options):
        raise ConfigError(f"{args.config}: env.backend_options must be a mapping")
    try:
        backend_options = _require_config(
            validate_backend_options(backend_label, raw_backend_options), "backend options"
        )
    except ValueError as exc:
        raise ConfigError(f"{args.config}: {exc}") from exc
    _guard_scene_provider_support(env_cfg, backend_label)
    _route_content(cfg, env_cfg, backend_label)
    articulations = _normalize_articulations(cfg, args.config)
    try:
        observations = ObservationConfig.from_mapping(cfg.get("observations"))
    except ObsConfigError as exc:
        raise ConfigError(f"{args.config}: {exc}") from exc
    action_spec, policies = _normalize_action_authoring(cfg, articulations, args.config)
    num_envs = _as_positive_int(env_cfg.get("num_envs"), "env.num_envs")
    total_steps = _as_positive_int(col_cfg.get("steps"), "collect.steps")
    # reset policy (docs/contracts/runner_contract.md §5): condition due facts
    # drive the reset; reset_on_termination merges terminated rows.
    runner_cfg = _require_config(cfg.get("runner") or {}, "runner")
    _reject_removed_runner_keys(runner_cfg, args.config)
    termination_mode = _parse_termination_mode(cfg, runner_cfg, args.config)
    _reject_removed_episode_clock(env_cfg, args.config)
    run_name = _require_str(cfg.get("run_name"), "run_name")
    recorder_cfg = _require_config(cfg.get("recorder") or {}, "recorder")
    bridges: dict[str, JsonValue] = {
        "serve_camera": getattr(args, "serve_camera", None),
        "serve_frame_mb": getattr(args, "serve_frame_mb", 4.0),
        "serve_state_dir": getattr(args, "serve_state_dir", None),
        "run_log": getattr(args, "run_log", None),
        "serve_pause": bool(getattr(args, "serve_pause", False)),
    }
    adapter_name_value = adapter_cfg.get("name")
    adapter_name = None if adapter_name_value is None else str(adapter_name_value)
    component_selections, component_profile_name = _parse_component_selections(cfg, args.config)
    return RunConfig(
        cfg=cfg,
        config_path=args.config,
        run_name=run_name,
        seed=seed,
        backend=backend_label,
        backend_params=_require_config(env_cfg.get("params") or {}, "env.params"),
        backend_options=backend_options,
        articulations=articulations,
        action_spec=action_spec,
        policies=policies,
        adapter=adapter_cfg,
        adapter_name=adapter_name,
        adapter_params=adapter_params,
        adapter_overrides=tuple(adapter_overrides),
        observations=observations,
        recorder=recorder_cfg,
        bridges=bridges,
        termination_mode=termination_mode,
        runner=runner_cfg,
        runner_kind=runner_kind,
        overrides=tuple(override_diffs),
        label=getattr(args, "label", None),
        num_envs=num_envs,
        total_steps=total_steps,
        device=device,
        pack_runtime=runtime,
        robot_profiles=robot_profiles,
        components=component_selections,
        component_profile=component_profile_name,
    )
