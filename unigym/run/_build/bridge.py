"""Bridge and runtime wiring construction for a live run."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym.runtime.bridge_config import BridgeConfig, build_bridge

if TYPE_CHECKING:
    from collections.abc import Callable

    from unigym._typing import JsonValue
    from unigym.adapters.base import Adapter
    from unigym.backend_contract import Backend
    from unigym.run.spec import RunConfig
    from unigym.runtime.bridge import Bridge

__all__ = ["_WiringBundle", "_build_bridge_and_wiring"]


class _WiringBundle(TypedDict):
    bridge: Bridge
    stop_when: Callable[[], bool]


class _BackendStepClock:
    """The narrow metrics step clock over a neutral backend."""

    def __init__(self, step_dt: float) -> None:
        self.step_dt = float(step_dt)


def _build_bridge_and_wiring(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    bridge_config: BridgeConfig,
    backend_label: str,
    backend: Backend | None,
    adapter: Adapter,
    out_dir: str,
    num_envs: int,
    *,
    observation_keys: tuple[str, ...] = (),
    step_dt: float | None = None,
) -> _WiringBundle:
    """Build the runtime bridge and its runner stop predicate."""
    del backend_label, num_envs
    step_clock = None if step_dt is None else _BackendStepClock(step_dt=step_dt)
    bridge = build_bridge(
        bridge_config,
        run_name=spec.run_name,
        config_path=spec.config_path,
        out_dir=out_dir,
        observation_keys=observation_keys,
        config_doc=cfg,
        env=step_clock,
    )
    from unigym.console import attach as attach_console

    attach_console(bridge, env=backend, adapter=adapter, out_dir=out_dir)
    from unigym.runtime.freeze import attach as attach_freeze

    attach_freeze(bridge, adapter)
    set_paused: object = getattr(adapter, "set_time_truth_paused", None)
    if bridge_config.paused and callable(set_paused):
        set_paused(True)

    def _stop_when() -> bool:
        return bool(bridge.shutdown_requested)

    return {
        "bridge": bridge,
        "stop_when": _stop_when,
    }
