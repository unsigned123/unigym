"""Contact section parsing: list grammar, duplicates and fixture classification."""

from __future__ import annotations

import pytest

from unigym.contacts.config import fixture_prop_names, parse_contact_config

_GROUP = {
    "name": "feet",
    "frame": "world",
    "sensor_refs": [{"owner": "robot", "body": "left_foot"}],
}


def test_missing_or_empty_section_returns_none():
    """No contacts section means no manager (zero code paths)."""
    assert parse_contact_config(None, config_path="run.yaml") is None
    assert parse_contact_config([], config_path="run.yaml") is None


def test_list_grammar_is_parsed_into_group_specs():
    """Each list entry becomes a typed contact group spec."""
    config = parse_contact_config([_GROUP], config_path="run.yaml")

    assert config is not None
    assert [group.name for group in config.groups] == ["feet"]


def test_non_list_section_is_rejected():
    """A non-list contacts section fails fast with the field name."""
    with pytest.raises(ValueError, match="contacts must be a list"):
        parse_contact_config({"name": "feet"}, config_path="run.yaml")


def test_duplicate_group_names_are_rejected():
    """Two groups with one name fail fast before the factory."""
    with pytest.raises(ValueError, match="duplicate contact group names"):
        parse_contact_config([_GROUP, _GROUP], config_path="run.yaml")


def test_fixture_prop_names_only_anchors_articulated_props():
    """Only articulation-backed prop kinds are contact fixtures."""

    class _Spec:
        def __init__(self, name, kind):
            self.name = name
            self.type = kind

    class _Manager:
        specs = [_Spec("door", "articulation"), _Spec("crate", "rigid")]

    assert fixture_prop_names(_Manager()) == frozenset({"door"})
    assert fixture_prop_names(None) == frozenset()
