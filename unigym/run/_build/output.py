"""Writer, logger and explicit sink composition for a live run."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue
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

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from unigym.adapters.base import Adapter, AdapterEnv
    from unigym.core.identity import RunIdentity
    from unigym.io.writer import ShardWriter
    from unigym.language.base import LanguageGenerator
    from unigym.logger import DataCollectLogger
    from unigym.run.spec import RunConfig
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.bridge import MetricsSource
    from unigym.runtime.controllers import ResolvedControl
    from unigym.values import ValuePublisher


class _SinkBundle(TypedDict):
    sink: Sink
    metrics_source: MetricsSource | None
    stop_when: Callable[[], bool] | None


def _build_sinks(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    controls: Sequence[ResolvedControl],
    articulation_facts: Mapping[str, Mapping[str, JsonValue]],
    adapter: Adapter,
    adapter_env: AdapterEnv | None,
    writer: ShardWriter,
    logger: DataCollectLogger,
    language_gen: LanguageGenerator | None,
    lang_interval: int,
    recorder: object | None,
    num_envs: int,
    total_steps: int,
    device: str,
    policy_dt: float,
    out_dir: str,
    seed: int,
    command_dim: int,
    values: ValuePublisher,
    sink_plan: SinkChain,
    run_identity: RunIdentity,
    action_groups: Sequence[OrderedActionGroup] = (),
) -> _SinkBundle:
    """Build exactly the declared sink chain."""
    del cfg

    from unigym.runner.sinks import FanOutSink
    from unigym.runner.sinks.declarations import SinkContext, build_custom_sink

    built_sinks: list[Sink] = []
    for declaration, factory in zip(sink_plan.selections, sink_plan.factories, strict=True):
        if isinstance(declaration, CollectSinkConfig):
            built_sinks.append(
                build_collect_sink(
                    controls=controls,
                    articulation_facts=articulation_facts,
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
    if adapter_env is not None:
        for extra_sink in adapter.extra_sinks(adapter_env, out_dir):
            sink = FanOutSink(extra_sink, sink)
    return {
        "sink": sink,
        "metrics_source": next(
            (feed for child in built_sinks if (feed := metrics_source_for(child)) is not None),
            None,
        ),
        "stop_when": stop_when,
    }
