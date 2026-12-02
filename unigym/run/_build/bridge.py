"""Bridge, replay and runtime wiring construction for a live run."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym.runtime.bridge_config import BridgeConfig, build_bridge

if TYPE_CHECKING:
    from collections.abc import Callable

    from unigym._typing import JsonValue
    from unigym.adapters.base import Adapter
    from unigym.sink import Sink
    from unigym.run.spec import RunConfig
    from unigym.runner.sync_config import SyncConfig
    from unigym.runtime.bridge import Bridge, MetricsSource, _CameraManagerFace

    from ._shared import RunEnv


class _WiringBundle(TypedDict):
    bridge: Bridge
    sink: Sink
    rewind_providers: list[object]
    stop_when: Callable[[], bool]


def _build_bridge_and_wiring(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    bridge_config: BridgeConfig,
    backend_label: str,
    env: RunEnv,
    adapter: Adapter,
    camera_manager: _CameraManagerFace | None,
    out_dir: str,
    metrics_source: MetricsSource | None,
    sink: Sink,
    stop_when: Callable[[], bool] | None,
    num_envs: int,
    sync: SyncConfig,
    scene_ops_factory: Callable[[], object] | None = None,
) -> _WiringBundle:
    """Step 6: replay + bridge + runtime attach (no rewind/director/watchers)."""
    del backend_label, scene_ops_factory, sync, num_envs
    from unigym.runner.sinks import FanOutSink

    from unigym.runtime.metrics import StepClock

    step_clock = env if isinstance(env, StepClock) else None
    bridge = build_bridge(
        bridge_config,
        run_name=spec.run_name,
        config_path=spec.config_path,
        out_dir=out_dir,
        camera_manager=camera_manager,
        observation_keys=env.obs.schema.record_keys(),
        config_doc=cfg,
        metrics_source=metrics_source,
        env=step_clock,
    )
    from unigym.console import attach as attach_console

    attach_console(bridge, env=env, adapter=adapter, out_dir=out_dir)
    from unigym.runtime.freeze import attach as attach_freeze

    attach_freeze(bridge, adapter)
    set_paused: object = getattr(adapter, "set_time_truth_paused", None)
    if bridge_config.paused and callable(set_paused):
        set_paused(True)
    sink = FanOutSink(sink, bridge)
    base_stop = stop_when

    def _stop_when() -> bool:
        return bool(bridge.shutdown_requested) or (base_stop() if base_stop is not None else False)

    return {
        "bridge": bridge,
        "sink": sink,
        "rewind_providers": [],
        "stop_when": _stop_when,
    }
