"""Programmatic authoring -> raw run config JSON.

This module turns the public ``Run`` builder arguments (world/cameras/adapter/
robot/action specs) into the same schema a run yaml declares.  It is pure data
assembly: no spec freeze, no backend, no engine import.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, TypeAlias

from unigym._typing import JsonValue
from unigym.camera import CameraSet
from unigym.run.passive import declare_passive_joints
from unigym.runner.sinks.declarations import (
    CollectSinkSpec,
    SinkSpec,
    validate_sink_declarations,
)
from unigym.run.spec import require_backend_name

from ._shared import _json_list, _list_section, _section

if TYPE_CHECKING:
    from unigym.robots.base import RobotProfile
    from unigym.runner.sinks.declarations import SinkContext, SinkDeclaration
    from unigym.runtime.actions import OrderedActionSpec, PolicyBinding
    from unigym.sink import Sink
    from unigym.world import World

    SinkInput: TypeAlias = SinkSpec | str | Callable[[SinkContext], Sink] | None
    ActionSpecInput: TypeAlias = OrderedActionSpec | Sequence[Mapping[str, JsonValue]]
    PolicyInput: TypeAlias = Sequence[PolicyBinding | Mapping[str, JsonValue]]


_DEFAULT_STEPS = 10


def _coerce_sink_spec(sink: SinkInput) -> SinkSpec | None:
    """Normalize the ``Run(sink=...)`` input to one inert :class:`SinkSpec`.

    A callable factory is kept as-is; a string is validated as a
    ``module:callable`` path.  Neither form is imported or invoked here: the
    builder resolves the factory after the spec boundary.
    """
    if sink is None or isinstance(sink, SinkSpec):
        return sink
    if isinstance(sink, str) or callable(sink):
        return SinkSpec(factory=sink)
    raise TypeError(
        "Run(sink=...) accepts a SinkSpec, a 'module:callable' string or a "
        f"callable factory, got {type(sink).__name__}"
    )


def _coerce_sink_specs(
    sinks: Sequence[CollectSinkSpec | SinkSpec] | None,
) -> tuple[SinkDeclaration, ...] | None:
    """Normalize the explicit ``Run(sinks=...)`` sequence to inert declarations.

    Only declaration data is accepted: a live sink, a live factory callable or
    a bare string belongs to the ``sink=`` single shorthand.  Names and the
    multi-entry uniqueness rule are checked at the same boundary as config.
    """
    from unigym.errors import ConfigError

    if sinks is None:
        return None
    if isinstance(sinks, (str, bytes)) or not isinstance(sinks, Sequence):
        raise TypeError(
            "Run(sinks=...) accepts a sequence of CollectSinkSpec / SinkSpec, "
            f"got {type(sinks).__name__}"
        )
    declarations = tuple(sinks)
    if not declarations:
        raise ConfigError("Run(sinks=...) requires at least one sink declaration")
    for index, declaration in enumerate(declarations):
        if not isinstance(declaration, (CollectSinkSpec, SinkSpec)):
            raise TypeError(
                f"Run(sinks=...)[{index}] must be a CollectSinkSpec or SinkSpec, "
                f"got {type(declaration).__name__}"
            )
    validate_sink_declarations(declarations, "Run(sinks=...)")
    return declarations


def _adapter_section(adapter: JsonValue) -> dict[str, JsonValue]:
    """Normalize an adapter declaration into the existing ``adapter:`` dict."""
    if adapter is None:
        return {"name": "manual"}
    if isinstance(adapter, str):
        return {"name": adapter}
    if isinstance(adapter, dict):
        return copy.deepcopy(adapter)
    raise NotImplementedError(
        "an adapter INSTANCE is not representable in the current config "
        "schema (adapter is a {name, params} declaration built by "
        "build_adapter). Pass adapter='<registered name>' or None "
        "(ManualAdapter) instead, or register the class under a name"
    )


def _robot_profile(value: object) -> RobotProfile | None:
    """Return *value* when it is a complete RobotProfile, else ``None``."""
    from unigym.robots.base import RobotProfile

    return value if isinstance(value, RobotProfile) else None


def _articulation_entry(
    robot: JsonValue,
    spawn: Mapping[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """Builder convenience: one ``articulations[]`` entry.

    The public ``Run(robot=...)`` knob is a builder convenience, not a
    config alias: it emits the same authoring shape a yaml file declares
    (``{name, params?, actuation?}`` -- no articulation-level control).  A
    complete :class:`~unigym.robots.base.RobotProfile` contributes its name
    only: its assets/actuation/topology ride on the profile itself.  A
    declaration dict passes ``actuation`` through verbatim; the bare string
    form carries no actuation, so a live build fails under the hard cut.
    ``spawn`` is the run-owned root spawn mapping (``pos`` required, plus
    exactly one of ``yaw`` / ``quat_wxyz``); it never lives on a
    :class:`~unigym.world.World`.
    """
    entry: dict[str, JsonValue]
    profile = _robot_profile(robot)
    if profile is not None:
        entry = {"name": profile.name}
        if profile.assets is not None:
            entry["model"] = dict(profile.assets.to_dict())
    elif isinstance(robot, str):
        entry = {"name": robot}
    elif isinstance(robot, dict):
        entry = copy.deepcopy(robot)
        entry.pop("control", None)
    else:
        raise NotImplementedError(
            "Run(robot=...) expects a RobotProfile, a registered robot name, "
            f"or a robot declaration mapping, got {type(robot).__name__}"
        )
    if spawn is not None:
        if not isinstance(spawn, Mapping):
            raise TypeError(
                f"spawn= expects a mapping {{pos, yaw? | quat_wxyz?}}, "
                f"got {type(spawn).__name__}"
            )
        declared = copy.deepcopy(dict(spawn))
        raw_pos = declared.get("pos")
        if isinstance(raw_pos, (list, tuple)):
            declared["pos"] = _float_list(raw_pos)
        raw_quat = declared.get("quat_wxyz")
        if isinstance(raw_quat, (list, tuple)):
            declared["quat_wxyz"] = _float_list(raw_quat)
        entry["spawn"] = declared
    return entry


def _float_list(values: Iterable[object]) -> list[JsonValue]:
    """Convert a spawn-coordinate sequence to a JSON float list."""
    out: list[JsonValue] = []
    for value in values:
        if isinstance(value, (str, int, float)):
            out.append(float(value))
        else:
            raise TypeError(f"spawn coordinates must be numeric, got {type(value).__name__}")
    return out


def _action_spec_payload(value: ActionSpecInput) -> list[JsonValue]:
    """Materialize an ``OrderedActionSpec`` or sequence as a JSON group list."""
    from unigym.runtime.actions import OrderedActionSpec

    if isinstance(value, OrderedActionSpec):
        return [
            {
                "name": group.name,
                "articulation": group.articulation,
                "joints": [joint for joint in group.joints],
                "target": group.target,
                "role": group.role,
            }
            for group in value.groups
        ]
    payload: list[JsonValue] = []
    for entry in value:
        payload.append(copy.deepcopy(dict(entry)))
    return payload


def _policy_payload(value: PolicyInput) -> list[JsonValue]:
    """Materialize ``PolicyBinding`` objects or mappings as a JSON binding list."""
    from unigym.runtime.actions import PolicyBinding

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            f"policies expects a sequence of PolicyBinding or mappings, got {type(value).__name__}"
        )
    payload: list[JsonValue] = []
    for binding in value:
        if isinstance(binding, PolicyBinding):
            entry: dict[str, JsonValue] = {
                "adapter": binding.adapter,
                "groups": [[articulation, group] for articulation, group in binding.groups],
            }
            if binding.control_dt is not None:
                entry["control_dt"] = binding.control_dt
            if binding.agent is not None:
                entry["agent"] = binding.agent
            payload.append(entry)
        elif isinstance(binding, Mapping):
            payload.append(copy.deepcopy(dict(binding)))
        else:
            raise TypeError(
                "policies entries must be PolicyBinding or mappings, "
                f"got {type(binding).__name__}"
            )
    return payload


def _explicit_action_authoring(
    action_spec: ActionSpecInput | None,
    policies: PolicyInput | None,
) -> tuple[ActionSpecInput, PolicyInput]:
    """Validate the explicit action/policy pair the profile path requires."""
    if action_spec is None or policies is None:
        raise NotImplementedError(
            "Run(robot=<RobotProfile>) requires explicit action_spec= and "
            "policies=; the profile path never derives an action layout from "
            "the body joint set (declare an OrderedActionSpec and PolicyBinding "
            "tuple, or use the legacy string/mapping robot form)"
        )
    return action_spec, policies


def _action_entries(
    robot: JsonValue,
    adapter: JsonValue,
) -> tuple[list[dict[str, JsonValue]], list[dict[str, JsonValue]]]:
    """Builder convenience: the top-level ``action_spec`` groups + policy.

    The body group is named after the articulation (``role: body``) and uses
    the profile's ``body`` joint set explicitly.  Profile-declared extra
    action sets (``hand`` / ``right_hand`` / ...) become ``role: aux`` groups
    with their explicit ordered joints.  One policy binding names the adapter
    that owns every emitted group.
    """
    entry = _articulation_entry(robot)
    name = str(entry["name"])
    adapter_name = str(_adapter_section(adapter).get("name") or "manual")
    profile: RobotProfile | None = _robot_profile(robot)
    if profile is None:
        try:
            from unigym.robots import build_robot_profile

            profile = build_robot_profile(entry)
        except (AttributeError, KeyError, NotImplementedError, ValueError):
            profile = None
    if profile is None:
        raise NotImplementedError(
            f"Run(robot={robot!r}) cannot derive explicit action joints: the "
            f"robot has no registered profile | hint: pass a registered "
            f"robot name, or declare `articulations:` + `action_spec:` + "
            f"`policies:` explicitly in a config"
        )
    body_joints = [str(joint) for joint in profile.joint_sets.get("body", ())]
    if not body_joints:
        raise NotImplementedError(
            f"Run(robot={robot!r}): the profile declares no `body` joint set; "
            f"declare an explicit action_spec group"
        )
    body_joints_json: list[JsonValue] = [str(joint) for joint in body_joints]
    groups: list[dict[str, JsonValue]] = [
        {
            "name": name,
            "articulation": name,
            "joints": body_joints_json,
            "target": "position",
            "role": "body",
        }
    ]
    # Only profile-declared extra action sets are emitted here: an adapter
    # that emits a group the profile does not declare must get it from its
    # config's action_spec -- the partition is the single authority.
    for action_set, set_joints in (profile.extra_action_sets or {}).items():
        groups.append(
            {
                "name": str(action_set),
                "articulation": name,
                "joints": [str(joint) for joint in set_joints],
                "target": "position",
                "role": "aux",
            }
        )
    policies: list[dict[str, JsonValue]] = [
        {
            "adapter": adapter_name,
            "groups": [[name, str(group["name"])] for group in groups],
        }
    ]
    return groups, policies


def _minimal_cfg(
    *,
    run_name: str,
    seed: int,
    articulations: list[dict[str, JsonValue]],
    action_spec: ActionSpecInput,
    policies: PolicyInput,
    backend: str,
    num_envs: int,
    adapter: dict[str, JsonValue],
    steps: int,
) -> dict[str, JsonValue]:
    """The programmatic base config (existing schema only; no YAML).

    The world asset is NOT injected here: callers pass it explicitly via
    ``world_base`` / a :class:`~unigym.world.World` declaration.  Core owns no
    episode clock, so the env section carries no duration.
    """
    env_section: dict[str, JsonValue] = {
        "backend": backend,
        "num_envs": int(num_envs),
        "decimation": 4,
        "sim_dt": 0.005,
        "params": {},
    }
    command_section: dict[str, JsonValue] = {"name": "fixed", "dim": 0, "values": []}
    collect_section: dict[str, JsonValue] = {"steps": int(steps), "shard_steps": 1000}
    config: dict[str, JsonValue] = {
        "run_name": run_name,
        "output_root": "data_out",
        "seed": int(seed),
        "adapter": copy.deepcopy(adapter),
        "articulations": _json_list(copy.deepcopy(articulations)),
        "action_spec": _action_spec_payload(copy.deepcopy(action_spec)),
        "policies": _policy_payload(copy.deepcopy(policies)),
        "env": env_section,
        "command": command_section,
        "collect": collect_section,
    }
    return config


def _world_base_section(world_base: JsonValue) -> dict[str, JsonValue]:
    """Normalize a ``world_base=`` constructor value into the config shape.

    The string convenience is normalized to ``{"mjcf": <path>}``; a mapping
    carries the format-neutral ``mjcf`` / ``urdf`` / ``usd`` keys the spec
    validates.  A bare path in a yaml document is rejected by the spec.
    """
    if isinstance(world_base, str):
        return {"mjcf": world_base}
    if isinstance(world_base, dict):
        return copy.deepcopy(world_base)
    raise TypeError(
        "world_base= expects a path string or a mapping {mjcf|urdf|usd: <path>}, "
        f"got {type(world_base).__name__}"
    )


def _camera_entries(
    cameras: CameraSet | JsonValue,
) -> list[dict[str, JsonValue]]:
    """Normalize the ``cameras=`` constructor form to a list of entries."""
    if cameras is None:
        return []
    if isinstance(cameras, CameraSet):
        raw_entries = cameras.to_list()
        entries: list[dict[str, JsonValue]] = []
        for entry in raw_entries:
            if isinstance(entry, dict):
                entries.append(copy.deepcopy(entry))
            else:
                raise TypeError(f"CameraSet.to_list() yielded {type(entry).__name__}")
        return entries
    if isinstance(cameras, dict):
        return [copy.deepcopy(cameras)]
    if isinstance(cameras, (list, tuple)):
        entries = []
        for entry in cameras:
            if isinstance(entry, dict):
                entries.append(copy.deepcopy(entry))
            else:
                raise TypeError(f"cameras= entries must be dicts, got " f"{type(entry).__name__}")
        return entries
    raise TypeError(
        f"cameras= expects a camera dict / list / CameraSet, got " f"{type(cameras).__name__}"
    )


def _observation_section(value: JsonValue) -> JsonValue:
    """Normalize an ``observations=`` constructor value to a config mapping."""
    from unigym.env.obs import ObservationConfig

    if isinstance(value, ObservationConfig):
        return value.to_mapping()
    return copy.deepcopy(value)


def assemble_minimal(
    *,
    world: World | None,
    cameras: CameraSet | JsonValue,
    observations: JsonValue,
    adapter: JsonValue,
    robot: JsonValue,
    spawn: Mapping[str, JsonValue] | None,
    action_spec: ActionSpecInput | None,
    policies: PolicyInput | None,
    backend: str | None,
    num_envs: int | None,
    seed: int | None,
    steps: int | None,
) -> dict[str, JsonValue]:
    """The programmatic base config (existing schema; no world asset)."""
    articulation_entry = _articulation_entry(robot, spawn)
    adapter_section = _adapter_section(adapter)
    backend_label = require_backend_name(backend, "<memory>", key="backend")
    profile = _robot_profile(robot)
    if profile is not None:
        minimal_action_spec, minimal_policies = _explicit_action_authoring(action_spec, policies)
    else:
        minimal_action_spec, minimal_policies = _action_entries(robot, adapter_section)
    declare_passive_joints(articulation_entry, minimal_action_spec, profile=profile)
    raw = _minimal_cfg(
        run_name="minimal_run",
        seed=0 if seed is None else int(seed),
        articulations=[articulation_entry],
        action_spec=minimal_action_spec,
        policies=minimal_policies,
        backend=backend_label,
        num_envs=1 if num_envs is None else int(num_envs),
        adapter=adapter_section,
        steps=_DEFAULT_STEPS if steps is None else int(steps),
    )
    if world is not None:
        world.apply(raw)
    if cameras is not None:
        raw["cameras"] = _json_list(_camera_entries(cameras))
    if observations is not None:
        raw["observations"] = _observation_section(observations)
    return raw


def assemble_from_cfg(
    cfg: dict[str, JsonValue],
    *,
    world: World | None,
    world_base: JsonValue,
    backend_options: dict[str, JsonValue] | None,
    cameras: CameraSet | JsonValue,
    observations: JsonValue,
    adapter: JsonValue,
    robot: JsonValue | None,
    spawn: Mapping[str, JsonValue] | None,
    action_spec: ActionSpecInput | None,
    policies: PolicyInput | None,
) -> dict[str, JsonValue]:
    """Apply the builder overrides to an existing ``Run(cfg, ...)`` config."""
    raw = copy.deepcopy(cfg)
    if world is not None:
        world.apply(raw)
    if world_base is not None:
        raw["world_base"] = _world_base_section(world_base)
    if backend_options is not None:
        _section(raw, "env")["backend_options"] = copy.deepcopy(backend_options)
    if cameras is not None:
        raw["cameras"] = _json_list(_camera_entries(cameras))
    if observations is not None:
        raw["observations"] = _observation_section(observations)
    if adapter is not None:
        raw["adapter"] = _adapter_section(adapter)
    if robot is not None:
        entry = _articulation_entry(robot, spawn)
        profile = _robot_profile(robot)
        if profile is not None:
            cfg_action_spec, cfg_policies = _explicit_action_authoring(action_spec, policies)
        else:
            cfg_action_spec, cfg_policies = _action_entries(
                robot, adapter if adapter is not None else raw.get("adapter")
            )
        declare_passive_joints(entry, cfg_action_spec, profile=profile)
        arts = _list_section(raw, "articulations")
        if arts:
            arts[0] = entry
        else:
            arts.append(entry)
        raw["action_spec"] = _action_spec_payload(cfg_action_spec)
        raw["policies"] = _policy_payload(cfg_policies)
    elif action_spec is not None or policies is not None:
        if action_spec is None or policies is None:
            raise NotImplementedError(
                "Run(action_spec=..., policies=...) requires both; a run "
                "config supplies them through cfg"
            )
        raw["action_spec"] = _action_spec_payload(action_spec)
        raw["policies"] = _policy_payload(policies)
    return raw
