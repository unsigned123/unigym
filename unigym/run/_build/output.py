"""Writer, logger, values and sink composition for a live run."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue
from unigym.core.identity import (
    build_run_identity,
    initializer_reset_seed,
    world_id,
)
from unigym.runner.sinks.collect import build_collect_sink
from unigym.runner.sinks.declarations import (
    CollectSinkConfig,
    SinkChain,
    effective_sink_name,
)
from unigym.runner.sinks.selection import (
    combine_stop,
    metrics_source_for,
    sink_stop_when,
)
from unigym.sink import Sink
from unigym.watchers.config import load_watch_specs

from unigym.run._config import _config_dict, _config_float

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
    from unigym.run.spec import RunConfig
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


def _build_sinks(
    spec: RunConfig,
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
    sink_plan: SinkChain,
    action_groups: Sequence[OrderedActionGroup] = (),
) -> _SinkBundle:
    """Step 5: director + timeline + explicit sink composition.

    The caller normalizes ``sinks:`` / ``sink:`` / the absent default into one
    ordered :class:`SinkChain`; this function builds exactly that chain.  The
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
        watch_specs = load_watch_specs(spec.watch)  # fail-fast, pre-mount
        print(
            f"[collect] watchers born-armed: {len(watch_specs)} " f"from {spec.watch}", flush=True
        )
    event_log = EventLog(out_dir)
    timeline = TimelineSink(
        event_log, contact_keys=(contact_manager.keys() if contact_manager is not None else [])
    )

    from unigym.runner.sinks.declarations import SinkContext, build_custom_sink

    env_cfg = _config_dict(cfg.get("env")) or {}
    articulations: list[tuple[str, str]] = []
    for name, runtime in (env.articulations or {}).items():
        profile = runtime.profile
        profile_name = profile.name if profile is not None else str(name)
        articulations.append((str(name), str(profile_name)))
    schema = getattr(getattr(env, "obs", None), "schema", None)
    run_identity = build_run_identity(
        backend=str(spec.backend),
        device=str(env.device),
        num_envs=num_envs,
        seed=seed,
        policy_dt=policy_dt,
        sim_dt=_config_float(env_cfg.get("sim_dt", 0.005)),
        reset_seed=initializer_reset_seed(env_cfg),
        world_id=world_id(spec.world_base),
        articulations=tuple(articulations),
        observation_schema_version=int(getattr(schema, "version", 1) or 1),
        model_revision=int(getattr(env, "model_revision", 0) or 0),
    )
    setattr(env, "run_identity", run_identity)
    built_sinks: list[Sink] = []
    for declaration, factory in zip(sink_plan.selections, sink_plan.factories, strict=True):
        if isinstance(declaration, CollectSinkConfig):
            built_sinks.append(
                build_collect_sink(
                    env=env,
                    writer=writer,
                    logger=logger,
                    language_gen=language_gen,
                    lang_interval=lang_interval,
                    recorder=recorder,
                    adapter=adapter,
                    num_envs=num_envs,
                    total_steps=total_steps,
                    device=device,
                    policy_dt=policy_dt,
                    out_dir=out_dir,
                    seed=seed,
                    command_dim=command_dim,
                    action_groups=tuple(action_groups),
                )
            )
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
        for declaration in sink_plan.selections:
            name = effective_sink_name(declaration)
            if name is None:
                raise RuntimeError(
                    "a multi-sink selection needs an explicit name for every declaration"
                )
            names.append(name)
        primary_sink = FanOutSink(named=tuple(zip(names, built_sinks, strict=True)))
    stop_when: Callable[[], bool] | None = None
    for child in built_sinks:
        stop_when = combine_stop(stop_when, sink_stop_when(child))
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
            (feed for child in built_sinks if (feed := metrics_source_for(child)) is not None),
            None,
        ),
        "stop_when": stop_when,
        "watch_specs": watch_specs,
    }
