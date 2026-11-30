"""Trace replay construction for the sync runner (toolkit B).

The runner owns the replay source.  This module keeps the fail-fast
``ReplayError -> SystemExit`` teaching behavior; it takes the five explicit
fields rather than the runner's ``SyncConfig`` replay fields so the runner
config type never reaches the trace layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from unigym._typing import JsonValue

if TYPE_CHECKING:
    from unigym.trace.replay import TraceReplay

__all__ = ["build_trace_replay"]


def build_trace_replay(
    *,
    path: str | None,
    mode: str,
    key: str | None,
    strict: bool,
    freeze_rng: bool,
    num_envs: int,
) -> TraceReplay | None:
    """Build and bind the trace replay source (``None`` without a path)."""
    if not path:
        return None
    from unigym.trace.replay import ReplayError, TraceReplay

    try:
        replay = TraceReplay(path, mode=mode, strict=strict, key=key)
        info: dict[str, JsonValue] = replay.bind(num_envs)
        if freeze_rng:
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
