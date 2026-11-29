"""``randomization.events`` parsing and the backend factory gate."""

from __future__ import annotations

import pytest

from unigym.errors import ConfigError
from unigym.runtime.randomization import (
    EventsConfig,
    build_events,
    parse_events_config,
)


def test_absent_or_empty_events_returns_none():
    """No randomization section / no events means no event construction."""
    assert parse_events_config(None, config_path="run.yaml") is None
    assert parse_events_config({"events": []}, config_path="run.yaml") is None


def test_events_list_is_parsed():
    """The event terms are captured in declaration order."""
    config = parse_events_config({"events": [{"type": "a"}, {"type": "b"}]}, config_path="run.yaml")

    assert config == EventsConfig(events=({"type": "a"}, {"type": "b"}))


def test_non_list_events_is_rejected():
    """``events`` must be a list."""
    with pytest.raises(ConfigError, match="randomization.events must be a list"):
        parse_events_config({"events": {"type": "a"}}, config_path="run.yaml")


def test_missing_backend_events_face_fails_fast():
    """A backend without an events face raises the teaching ConfigError."""
    with pytest.raises(ConfigError, match="does not implement randomization.events"):
        build_events(EventsConfig(events=()), backend="mujoco", factory=None)
