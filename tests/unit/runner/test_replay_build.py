"""Runner-owned trace replay construction and its fail-fast teaching path."""

from __future__ import annotations

import pytest

from unigym.runner.replay import build_trace_replay


def test_no_path_builds_no_replay():
    """An unconfigured replay request yields ``None``."""
    assert (
        build_trace_replay(
            path=None, mode="action", key=None, strict=False, freeze_rng=False, num_envs=1
        )
        is None
    )


def test_invalid_mode_exits_with_the_teaching_hint():
    """A bad replay mode is a ReplayError surfaced as a teaching SystemExit."""
    with pytest.raises(SystemExit, match="replay mode 'bogus' unknown"):
        build_trace_replay(
            path="trace",
            mode="bogus",
            key=None,
            strict=False,
            freeze_rng=False,
            num_envs=1,
        )
