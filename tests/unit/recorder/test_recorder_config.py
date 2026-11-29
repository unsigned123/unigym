"""``recorder:`` parsing defaults, closed keys and the factory ref rule."""

from __future__ import annotations

import pytest

from unigym.recorder import build_recorder
from unigym.recorder.config import RecorderConfig, parse_recorder_config


def test_absent_section_is_disabled_with_defaults():
    """An absent recorder section is a disabled default config."""
    assert parse_recorder_config(None, config_path="run.yaml") == RecorderConfig()


def test_section_values_are_parsed():
    """Every recorder knob maps to its typed field."""
    config = parse_recorder_config(
        {"enabled": True, "camera_ref": "cam", "record_env": 1, "record_interval": 3},
        config_path="run.yaml",
    )

    assert config == RecorderConfig(enabled=True, camera_ref="cam", record_env=1, record_interval=3)


def test_unknown_key_is_rejected():
    """The recorder key set is closed."""
    with pytest.raises(ValueError, match="recorder.bogus is not supported"):
        parse_recorder_config({"bogus": 1}, config_path="run.yaml")


def test_enabled_without_camera_ref_is_a_factory_error():
    """The camera_ref requirement stays in the factory, not the parser."""
    config = parse_recorder_config({"enabled": True}, config_path="run.yaml")

    with pytest.raises(ValueError, match="camera_ref is REQUIRED"):
        build_recorder(config, num_envs=1)
