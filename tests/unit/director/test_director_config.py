"""``director:`` opt-in parsing and its backend spec-side face."""

from __future__ import annotations

import pytest

from unigym.director.config import DirectorConfig, parse_director_config


def test_absent_direct_flag_ignores_the_section():
    """Without ``--direct`` the section is ignored entirely."""
    assert parse_director_config({"gripper": {}}, direct=False, config_path="run.yaml") is None


def test_direct_without_section_is_an_empty_config():
    """``--direct`` alone enables the director with no gripper."""
    assert parse_director_config(None, direct=True, config_path="run.yaml") == DirectorConfig()


def test_gripper_is_validated():
    """An unknown gripper key fails at parse time."""
    with pytest.raises(ValueError, match="unknown key"):
        parse_director_config({"gripper": {"bogus": 1}}, direct=True, config_path="run.yaml")


def test_to_env_cfg_projects_the_backend_face():
    """The spec-side face is enabled plus the raw gripper declaration."""
    config = DirectorConfig(gripper={"name": "grip"})

    assert config.to_env_cfg() == {"enabled": True, "gripper": {"name": "grip"}}
