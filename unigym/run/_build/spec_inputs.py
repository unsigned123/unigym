"""Construction inputs -> frozen :class:`~unigym.run.spec.RunSpec`.

``_RunInputs`` is the one private snapshot of the construction knobs a ``Run``
collects before its spec freezes.  ``freeze_spec`` runs the single existing
normalization path (``build_spec``) and marks the world built at that cut.
"""

from __future__ import annotations

import copy
import json
import os
from argparse import Namespace
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypedDict

import yaml

from unigym._typing import JsonValue, is_json_object
from unigym.capabilities.specs import backend_spec
from unigym.capabilities.traits import Trait
from unigym.run.spec import (
    RunSpec,
    RunnerKind,
    build_spec,
    require_backend,
    requires_pack_runtime,
)
from unigym.runner.sync_config import SyncConfig, reject_external_outputs

from ._shared import _existing_section, _section

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from unigym.packs.loader import PackLoader
    from unigym.robots.base import RobotProfile
    from unigym.runner.sinks.declarations import (
        CollectSinkSpec,
        SinkContext,
        SinkDeclaration,
        SinkSpec,
    )
    from unigym.sink import Sink
    from unigym.world import World

    SinkInput = SinkSpec | str | Callable[[SinkContext], Sink] | None


class _FromConfigKwargs(TypedDict, total=False):
    """Override knobs shared by :meth:`Run.from_config` and :func:`load`."""

    num_envs: int | None
    seed: int | None
    backend: str | None
    device: str | None
    steps: int | None
    output_dir: str | None
    label: str | None
    set: Sequence[str]
    adapter_params: dict[str, JsonValue] | None
    no_artifacts: bool
    inspect: bool
    pack_runtime: PackLoader | None
    discover_runtime: bool
    sink: SinkInput
    sinks: Sequence[CollectSinkSpec | SinkSpec] | None


@dataclass(frozen=True, slots=True)
class _RunInputs:
    """The construction knob snapshot a ``Run`` freezes into its spec once."""

    raw_cfg: dict[str, JsonValue]
    config_path: str
    runner_kind: RunnerKind
    num_envs: int | None
    seed: int | None
    backend: str | None
    device: str | None
    steps: int | None
    output_dir: str | None
    label: str | None
    set: tuple[str, ...]
    adapter_params: dict[str, JsonValue] | None
    no_artifacts: bool
    pack_runtime: PackLoader | None
    robot_profiles: Mapping[str, RobotProfile] | None
    discover_runtime: bool
    sink_spec: SinkSpec | None
    sink_specs: tuple[SinkDeclaration, ...] | None
    world: World | None


def load_config_mapping(
    path: str | os.PathLike[str],
) -> tuple[dict[str, JsonValue], str]:
    """Load a run yaml mapping and its absolute path (single parser)."""
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not is_json_object(cfg):
        raise ValueError(
            f"run config {path!r} must be a yaml mapping, got " f"{type(cfg).__name__}"
        )
    return cfg, os.path.abspath(os.fspath(path))


def _args(inputs: _RunInputs) -> Namespace:
    """Build the minimal collector-CLI namespace ``build_spec`` reads."""
    adapter_params = inputs.adapter_params
    if isinstance(adapter_params, dict):
        adapter_params = json.dumps(adapter_params)
    return Namespace(
        config=inputs.config_path,
        runner_kind=inputs.runner_kind,
        num_envs=inputs.num_envs,
        steps=inputs.steps,
        output_dir=inputs.output_dir,
        no_artifacts=inputs.no_artifacts,
        ckpt_dir=None,
        instruction=None,
        seed=inputs.seed,
        set=list(inputs.set) or None,
        adapter_params=adapter_params,
        label=inputs.label,
        serve_camera=None,
        serve_frame_mb=4.0,
        serve_state_dir=None,
        run_log=None,
        serve_pause=False,
        replay=None,
        replay_mode="action",
        replay_key=None,
        replay_strict=False,
        replay_freeze_rng=False,
        direct=False,
        watch=None,
        enable_cameras=False,
        device=inputs.device or "cpu",
    )


def _pack_robot_profiles(
    spec: RunSpec,
    runtime: PackLoader,
) -> dict[str, RobotProfile]:
    """Load pack robot profiles for config selectors the registry does not own.

    A config's ``params.profile`` selector (or articulation name) stays a
    registry lookup for registered robots; an unregistered selector falls back
    to the loader's declared ``kind: robot`` providers.  An articulation
    that already has an explicitly injected profile is skipped entirely: the
    injected profile is used as-is, never replaced by a pack lookup.  The
    returned mapping is keyed by articulation name, the profile-injection
    identity; several articulations may share one selector and each receives
    the same resolved profile.  The cross-pack lookup goes through the
    loader's :class:`~unigym.packs.packset.PackSet`, so a robot id declared by
    more than one pack fails with the shared ambiguity error instead of
    silently taking the first manifest.
    """
    from unigym.robots import ROBOT_REGISTRY

    injected = spec.robot_profiles or {}
    wanted: dict[str, list[str]] = {}
    for art in spec.articulations:
        if art.name in injected:
            continue
        raw = art.params.get("profile") if art.params else None
        selector = raw if isinstance(raw, str) and raw else art.name
        if selector not in ROBOT_REGISTRY:
            wanted.setdefault(selector, []).append(art.name)
    if not wanted:
        return {}
    available = {item.name for item in runtime.pack_set.providers("robot")}
    resolved: dict[str, RobotProfile] = {}
    for selector, art_names in wanted.items():
        if selector not in available:
            continue
        item = runtime.provider("robot", selector)
        profile = runtime.robot_profile(item.pack, item.name)
        for art_name in art_names:
            resolved[art_name] = profile
    return resolved


def _flat_ground_world_base() -> dict[str, JsonValue]:
    """The packaged MuJoCo flat-ground MJCF a ``World.flat()`` resolves to.

    The declaration lives in ``unigym.assets`` (neutral package data), so the
    run layer needs no backend import.  ``World.flat()`` owns no asset itself;
    only a backend that *consumes* ``world_base`` receives this resolution.
    The packaged asset declares no ``<option>``: the composition engine
    inherits a single articulation's explicitly authored solver/contact
    options, so the robot asset stays the source of those values.
    """
    from importlib.resources import files

    resource = files("unigym.assets").joinpath("worlds", "flat_ground.xml")
    if not resource.is_file():  # pragma: no cover - packaging defect
        from unigym.errors import ConfigError

        raise ConfigError(
            "World.flat(): the packaged flat-ground asset is missing from "
            "unigym.assets/worlds/flat_ground.xml"
        )
    return {"mjcf": str(resource)}


def freeze_spec(inputs: _RunInputs) -> RunSpec:
    """Run the one existing normalization path and freeze the construction cut."""
    from unigym.registration import RegistrationPhase, at_least_phase

    at_least_phase(RegistrationPhase.MANIFEST)
    cfg = inputs.raw_cfg
    if inputs.backend is not None:
        cfg = copy.deepcopy(cfg)
        _section(cfg, "env")["backend"] = inputs.backend
    backend = require_backend(_existing_section(cfg, "env"), inputs.config_path)
    info = backend_spec(backend)
    world = inputs.world
    if (
        world is not None
        and world.is_flat
        and "world_base" not in cfg
        and "scene_preset" not in cfg
    ):
        # World.flat() is backend-neutral: the run layer resolves it to
        # the backend's own ground.  The MuJoCo family consumes an MJCF
        # world_base; a backend with a native flat terrain preset (e.g.
        # IsaacLab2) receives that declaration instead.
        if info.world_base_consumer:
            cfg = copy.deepcopy(cfg)
            cfg["world_base"] = _flat_ground_world_base()
        elif "terrain" not in cfg and Trait.TERRAIN in info.traits:
            cfg = copy.deepcopy(cfg)
            cfg["terrain"] = {"name": "flat", "params": {}}
        else:
            # A backend with neither a world_base consumer nor a flat
            # terrain would silently simulate nothing; fail at the spec
            # boundary instead (e.g. the isaaclab3_* stubs).
            from unigym.errors import ConfigError

            raise ConfigError(
                f"World.flat(): backend {backend!r} has no flat-ground "
                "resolution (it consumes neither `world_base` nor a flat "
                "`terrain` preset); declare an explicit world asset "
                "(`World.base(...)` or `World.from_preset(...)`) instead"
            )
    static_shapes: tuple[JsonValue, ...] = ()
    if world is not None and not backend_spec(backend).scene_provider_consumer:
        if not world.unmapped_static_scene:
            static_shapes = tuple(world.static_declarations())
            if static_shapes:
                # The inline world scene is the scene-provider fill of these
                # SAME primitives.  A backend without a scene-provider
                # consumer receives them as native static colliders instead
                # (no silent drop).
                cfg = copy.deepcopy(cfg)
                # This world's inline scene_preset is the source of the
                # SAME primitives now mapped as static colliders, so the
                # preset is dropped before build_spec resolves it.  (The
                # scene_provider* routing keys do not exist yet: only
                # apply_scene_preset writes them.)
                cfg.pop("scene_preset", None)
    runtime: PackLoader | None = inputs.pack_runtime
    needs_runtime = requires_pack_runtime(cfg)

    if runtime is None and needs_runtime:
        if not inputs.discover_runtime:
            from unigym.errors import ConfigError

            raise ConfigError(
                "this run config needs a pack runtime (a scene_preset, pack or "
                "asset reference) but none was supplied and ambient discovery "
                "is disabled (discover_runtime=False); pass an explicit "
                "pack_set= / pack_runtime= runtime at the facade boundary"
            )
        from unigym.pack_api import discover

        runtime = discover(entry_points=True)
        runtime.activate_all()
    elif runtime is not None and needs_runtime:
        # An explicitly injected runtime is activated here too: a config
        # that needs a pack must not reach SPEC with an inert runtime.
        runtime.activate_all()
    from unigym.backends.compose import backend_runtime

    spec = build_spec(
        cfg,
        _args(inputs),
        runtime=runtime,
        robot_profiles=inputs.robot_profiles,
        content_router=backend_runtime(backend).bindings.content_router,
    )
    if runtime is not None:
        resolved = _pack_robot_profiles(spec, runtime)
        if resolved:
            merged = dict(resolved)
            merged.update(spec.robot_profiles or {})
            spec = replace(spec, robot_profiles=merged)
    if world is not None:
        terrain = world.terrain_value()
        if terrain is not None:
            spec = replace(spec, terrain=terrain)
        if static_shapes:
            spec = replace(spec, static_shapes=static_shapes)
    if inputs.sink_specs is not None:
        spec = replace(spec, sinks=inputs.sink_specs, custom_sink=None)
    elif inputs.sink_spec is not None:
        spec = replace(spec, custom_sink=inputs.sink_spec, sinks=None)
    reject_external_outputs(
        runner_kind=spec.runner_kind,
        sync=SyncConfig(
            output=spec.output,
            replay=spec.replay,
            sinks=spec.sinks,
            custom_sink=spec.custom_sink,
        ),
        direct=spec.direct,
        bridges=spec.bridges,
        recorder=spec.recorder,
        config_path=spec.config_path,
    )
    if world is not None:
        world._mark_built()
    return spec
