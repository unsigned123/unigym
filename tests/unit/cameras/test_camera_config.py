"""Camera section parsing: declarations, selection, refs and body mounts."""

from __future__ import annotations

import pytest

from unigym.cameras.config import parse_camera_config

_CAMERAS = [
    {"name": "cam", "rig": {"type": "world", "pos": [1.0, 0.0, 1.0], "lookat": [0.0, 0.0, 0.0]}},
    {"name": "eye", "rig": {"type": "body", "attach": "base"}},
]


def _parse(cameras=_CAMERAS, **overrides):
    kwargs = {
        "obs_cameras": ("cam",),
        "enable_cameras": False,
        "recorder_ref": None,
        "policy_hz": None,
        "config_path": "run.yaml",
    }
    kwargs.update(overrides)
    return parse_camera_config(cameras, **kwargs)


def test_empty_section_declares_no_cameras():
    """An absent cameras section is an empty declaration, not an error."""
    config = _parse(None, obs_cameras=())

    assert config.declared == ()
    assert config.obs_names == frozenset()
    assert config.refs == frozenset()


def test_declarations_selection_and_refs_are_captured():
    """The parser keeps declarations plus the obs/recorder selections."""
    config = _parse(obs_cameras=("cam",), recorder_ref="eye")

    assert [spec.name for spec in config.declared] == ["cam", "eye"]
    assert config.obs_names == frozenset({"cam"})
    assert config.refs == frozenset({"eye"})


def test_duplicate_declared_names_are_rejected():
    """Duplicate camera names fail fast before any manager exists."""
    with pytest.raises(ValueError, match="duplicate camera names"):
        _parse([_CAMERAS[0], _CAMERAS[0]])


def test_unknown_observation_camera_is_rejected():
    """observations.camera must name a declared camera."""
    with pytest.raises(ValueError, match="unknown cameras \\['ghost'\\]"):
        _parse(obs_cameras=("ghost",))


def test_enable_flag_is_preserved_for_the_backend_gate():
    """The parser preserves the flag; the backend gate stays in the factory."""
    config = _parse(enable_cameras=True)

    assert config.enable_cameras is True
