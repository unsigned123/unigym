"""Bridge, replay and runtime wiring construction for a live run."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from unigym.run._config import _config_bool, _config_float, _config_str

if TYPE_CHECKING:
    from collections.abc import Callable

    from unigym._typing import JsonValue
    from unigym.adapters.base import Adapter
    from unigym.cameras.manager import CameraManager
    from unigym.director import Director
    from unigym.sink import Sink
    from unigym.run.spec import RunSpec
    from unigym.runner.sync_config import SyncReplaySpec
    from unigym.runtime.bridge import Bridge, MetricsSource
    from unigym.runtime.rewind_providers import RewindStateProvider
    from unigym.trace.replay import TraceReplay
    from unigym.watchers.timeline import EventLog, TimelineSink

    from ._shared import RunEnv


class _WiringBundle(TypedDict):
    bridge: Bridge
    sink: Sink
    replay: TraceReplay | None
    rewind_providers: list[RewindStateProvider]
    stop_when: Callable[[], bool]


def _build_replay(spec: SyncReplaySpec, num_envs: int) -> TraceReplay | None:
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
    replay_spec: SyncReplaySpec,
    scene_ops_factory: Callable[[], object] | None = None,
) -> _WiringBundle:
    """Step 6: replay + bridge + runtime attach + rewind providers."""
    from unigym.runner.sinks import FanOutSink

    # trace replay source (toolkit B): fail-fast BEFORE the bridge/worker
    # mounts so a bad trace can never leak a zombie SHM segment
    replay = _build_replay(replay_spec, num_envs)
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
