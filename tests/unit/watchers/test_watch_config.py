"""Watcher pack file loading for the born-armed ``--watch`` entry."""

from __future__ import annotations

import yaml

from unigym.watchers.config import load_watch_specs


def test_bare_list_is_loaded_as_specs(tmp_path):
    """A bare watcher list is returned as JSON-object specs."""
    path = tmp_path / "watchers.yaml"
    path.write_text(yaml.safe_dump([{"name": "w", "when": "tick"}]), encoding="utf-8")

    assert load_watch_specs(str(path)) == [{"name": "w", "when": "tick"}]


def test_non_object_entries_are_filtered_out(tmp_path):
    """Only JSON-object entries become born-armed specs."""
    path = tmp_path / "watchers.yaml"
    path.write_text(
        yaml.safe_dump([{"name": "w", "when": "tick"}, "not-a-mapping"]),
        encoding="utf-8",
    )

    assert load_watch_specs(str(path)) == [{"name": "w", "when": "tick"}]
