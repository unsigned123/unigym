"""Removed actuator/gain config sources fail with teaching errors."""

from __future__ import annotations

import pytest

from unigym.actuators.config import reject_removed_actuator_sources


def test_removed_top_level_actuator_source_is_rejected():
    """The removed top-level ``actuator:`` override fails fast."""
    with pytest.raises(ValueError, match="removed top-level `actuator:`"):
        reject_removed_actuator_sources({"actuator": {"kp": 1.0}})


@pytest.mark.parametrize("key", ["actuators", "kp", "kd", "hand_kp", "hand_kd"])
def test_removed_env_params_gain_sources_are_rejected(key):
    """Every removed ``env.params`` gain/actuator key fails fast."""
    with pytest.raises(ValueError, match="removed actuator/gain keys"):
        reject_removed_actuator_sources({"env": {"params": {key: 1.0}}})


def test_current_config_sources_pass():
    """A config with articulation-level actuation is accepted."""
    reject_removed_actuator_sources({"env": {"params": {"spawn_height": 0.8}}, "articulations": []})
