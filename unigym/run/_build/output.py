"""Writer, logger, values and sink composition for a live run."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue, is_json_object
from unigym.core.identity import RobotIdentity, RunIdentity
from unigym.sink import Sink, StoppingSink

from unigym.runner.sinks.declarations import (
    CollectSinkSpec,
    SinkSpec,
    effective_sink_name,
)
from unigym.run._config import _config_dict, _config_float
from unigym.runtime.controllers import body_controls, control_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from unigym.adapters.base import Adapter
    from unigym.contacts.manager import ContactManager
    from unigym.director import Director
    from unigym.director.config import DirectorConfig
    from unigym.io.writer import ShardWriter
    from unigym.language.base import LanguageGenerator
    from unigym.logger import DataCollectLogger
    from unigym.recorder import Recorder
    from unigym.runner.sinks.declarations import SinkFactory
    from unigym.run.spec import RunSpec
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.bridge import MetricsSource
    from unigym.values import ValuePublisher
    from unigym.watchers.timeline import EventLog, TimelineSink

    from ._shared import RunEnv


class _SinkBundle(TypedDict):
    director: Director | None
    sink: Sink
    timeline: TimelineSink
    event_log: EventLog
    metrics_source: MetricsSource | None
    stop_when: Callable[[], bool] | None
    watch_specs: list[dict[str, JsonValue]] | None


def _load_watch_specs(path: str) -> list[dict[str, JsonValue]]:
    """Load a watcher pack file as JSON-object specs (fail-fast upstream)."""
    from unigym.watchers import load_watch_yaml

    raw = load_watch_yaml(path)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if is_json_object(item)]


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
    from unigym.runtime.controllers import articulation_facts, build_control_plan

    # Read-only build-time facts: the collect sink keeps no live env, and a
    # zero-tick run still writes an honest per-articulation summary.  Body
    # controls key their facts by articulation; the historical last-write-wins
    # behavior for multiple body controls is preserved.
    control_snapshot = tuple(build_control_plan(control_rows(env.controls)))
    articulation_snapshot = {
        control.articulation: articulation_facts(env.articulations[control.articulation], control)
        for control in body_controls(env)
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
    director_config: DirectorConfig | None,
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
    from unigym.backends.compose import backend_runtime
    from unigym.runner.sinks import FanOutSink

    # director (before the sinks so a directed run can label episodes):
    # status_fn wires in after the bridge exists
    director: Director | None = None
    if director_config is not None:
        from unigym.director import Director

        director = Director(
            env=env,
            contact_manager=contact_manager,
            config=director_config,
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

    from unigym.runner.sinks.declarations import SinkContext, build_custom_sink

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
