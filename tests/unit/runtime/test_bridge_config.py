"""Bridge request parsing owns the closed ``--serve-*`` / ``--run-log`` set."""

from __future__ import annotations

import pytest

from unigym.errors import ConfigError
from unigym.runtime.bridge_config import BridgeConfig, parse_bridge_config


def test_empty_section_uses_the_documented_defaults():
    """An absent request yields the default capacity and no optional faces."""
    assert parse_bridge_config({}, config_path="run.yaml") == BridgeConfig()


def test_key_mapping_and_frame_megabytes_become_bytes():
    """Every supported bridge knob maps to its field; frame MB becomes bytes."""
    config = parse_bridge_config(
        {
            "serve_frame_mb": 2.5,
            "serve_state_dir": "/tmp/state",
            "run_log": "/tmp/run.log",
            "serve_pause": True,
        },
        config_path="run.yaml",
    )

    assert config == BridgeConfig(
        camera=None,
        frame_capacity=int(2.5 * 1024 * 1024),
        state_dir="/tmp/state",
        paused=True,
        log_path="/tmp/run.log",
    )


def test_serve_camera_is_rejected_with_a_teaching_error():
    """The neutral path serves no cameras, so a camera request fails fast."""
    with pytest.raises(ConfigError, match="serve_camera is not supported") as info:
        parse_bridge_config({"serve_camera": "fpv"}, config_path="run.yaml")

    assert "--serve_camera" in str(info.value)


def test_unknown_key_is_rejected_with_the_allowed_set():
    """The bridge key set is closed; an unknown key fails fast."""
    with pytest.raises(ConfigError, match="bridges.serve_bogus is not supported"):
        parse_bridge_config({"serve_bogus": 1}, config_path="run.yaml")


def test_wrong_scalar_types_fall_back_to_defaults():
    """Non-string/bool values narrow to the documented defaults."""
    config = parse_bridge_config(
        {"serve_camera": 3, "serve_pause": "yes", "run_log": {"x": 1}},
        config_path="run.yaml",
    )

    assert config.camera is None
    assert config.paused is False
    assert config.log_path is None
