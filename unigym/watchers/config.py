"""Watcher pack loading (the born-armed ``--watch`` entry)."""

from __future__ import annotations

from unigym._typing import JsonValue, is_json_object

__all__ = ["load_watch_specs"]


def load_watch_specs(path: str) -> list[dict[str, JsonValue]]:
    """Load a watcher pack file as JSON-object specs (fail-fast upstream)."""
    from unigym.watchers import load_watch_yaml

    raw = load_watch_yaml(path)
    if not isinstance(raw, list):
        return []
    return [item for item in raw if is_json_object(item)]
