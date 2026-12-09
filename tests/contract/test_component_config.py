"""Run-config contract for external component selectors and profiles."""

from __future__ import annotations

from argparse import Namespace

import pytest

from unigym.components import ComponentProfile, ComponentSpec
from unigym.components.registry import (
    register_component,
    register_component_profile,
    restore_component_profiles,
    restore_component_registry,
    snapshot_component_profiles,
    snapshot_component_registry,
)
from unigym.errors import ConfigError
from unigym.registration import RegistrationPhase, enter_phase
from unigym.run.spec import build_spec, requires_pack_runtime


@pytest.fixture(autouse=True)
def _isolate_component_registries():
    """Restore registered specs and profiles after every selector test."""
    specs = snapshot_component_registry()
    profiles = snapshot_component_profiles()
    enter_phase(RegistrationPhase.ACTIVATE)

    def base(ctx):
        return None

    def reward(ctx):
        return None

    register_component(
        ComponentSpec(pack="acme", name="acme.base", phase="after_step", priority=0, factory=base)
    )
    register_component(
        ComponentSpec(
            pack="acme",
            name="acme.reward",
            phase="after_step",
            priority=10,
            factory=reward,
            requires=("acme.base",),
        )
    )
    register_component_profile(
        ComponentProfile(
            pack="acme",
            name="acme.stack",
            components=("acme.reward", "acme.base"),
            options={"acme.reward": {"weight": 0.5}},
        )
    )
    try:
        yield
    finally:
        restore_component_registry(specs)
        restore_component_profiles(profiles)


def _cfg(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "run_name": "r",
        "seed": 7,
        "env": {"backend": "mujoco", "num_envs": 2},
        "collect": {"steps": 100},
        "articulations": [
            {"name": "arm", "joints": [{"name": "shoulder"}, {"name": "elbow"}]},
        ],
        "action_spec": [
            {
                "name": "arm",
                "articulation": "arm",
                "joints": ["shoulder", "elbow"],
                "target": "position",
                "role": "body",
            },
        ],
        "policies": [{"adapter": "manual", "groups": [["arm", "arm"]]}],
        "observations": {"robot": ["arm"]},
    }
    cfg.update(overrides)
    return cfg


def _args() -> Namespace:
    return Namespace(config="run.yaml", runner_kind="sync")


def test_explicit_component_names_resolve_with_options() -> None:
    """Explicit names resolve to frozen selections and options are data."""
    spec = build_spec(
        _cfg(
            components=[
                {"name": "acme.reward", "options": {"weight": 0.25}},
                {"name": "acme.base"},
            ]
        ),
        _args(),
    )

    assert [selection.name for selection in spec.components] == [
        "acme.reward",
        "acme.base",
    ]
    assert spec.components[0].options == {"weight": 0.25}
    assert spec.component_profile is None


def test_component_profile_expands_without_serializing_the_list() -> None:
    """A profile expands at SPEC; the config keeps only the profile name."""
    cfg = _cfg(component_profile="acme.stack")

    spec = build_spec(cfg, _args())

    assert spec.component_profile == "acme.stack"
    assert [selection.name for selection in spec.components] == [
        "acme.reward",
        "acme.base",
    ]
    assert spec.components[0].options == {"weight": 0.5}
    assert cfg["component_profile"] == "acme.stack"
    assert "components" not in cfg


def test_components_and_profile_are_mutually_exclusive() -> None:
    """A config selects explicit names OR one profile, never both."""
    with pytest.raises(ConfigError, match="mutually exclusive"):
        build_spec(
            _cfg(components=[{"name": "acme.reward"}], component_profile="acme.stack"),
            _args(),
        )


@pytest.mark.parametrize(
    "key",
    ["factory", "template", "phase", "priority", "requires", "api", "components"],
)
def test_component_metadata_keys_are_illegal_in_config(key: str) -> None:
    """Component metadata lives in ComponentSpec, not YAML."""
    with pytest.raises(ConfigError, match="illegal"):
        build_spec(_cfg(components=[{"name": "acme.reward", key: "x"}]), _args())


def test_unknown_selection_key_is_rejected() -> None:
    """Only name and options are legal selection fields."""
    with pytest.raises(ConfigError, match="unknown key"):
        build_spec(_cfg(components=[{"name": "acme.reward", "extra": 1}]), _args())


def test_unknown_component_name_is_rejected_with_known_names() -> None:
    """An unregistered name fails at SPEC with the known component list."""
    with pytest.raises(ConfigError, match="acme.missing"):
        build_spec(_cfg(components=[{"name": "acme.missing"}]), _args())


def test_duplicate_selection_is_rejected() -> None:
    """A component may be selected at most once."""
    with pytest.raises(ConfigError, match="more than once"):
        build_spec(
            _cfg(components=[{"name": "acme.base"}, {"name": "acme.base"}]),
            _args(),
        )


def test_missing_dependency_is_rejected() -> None:
    """Selections must include every requires target explicitly."""
    with pytest.raises(ConfigError, match="requires 'acme.base'"):
        build_spec(_cfg(components=[{"name": "acme.reward"}]), _args())


def test_core_builtin_selection_is_legal_but_takes_no_options() -> None:
    """A core name is always built and is only a dependency/assertion target."""
    spec = build_spec(_cfg(components=[{"name": "action"}]), _args())
    assert spec.components == ()

    with pytest.raises(ConfigError, match="core built-in"):
        build_spec(_cfg(components=[{"name": "action", "options": {"x": 1}}]), _args())


def test_requires_pack_runtime_tracks_the_selectors() -> None:
    """A non-empty selector needs a pack runtime; omission and empties do not."""
    assert requires_pack_runtime(_cfg()) is False
    assert requires_pack_runtime(_cfg(components=[])) is False
    assert requires_pack_runtime(_cfg(components=[{"name": "acme.reward"}])) is True
    assert requires_pack_runtime(_cfg(component_profile="acme.stack")) is True


def test_build_spec_resolves_a_callback_spec_without_invoking_it() -> None:
    """A selected spec may carry a callback; resolving the spec never runs it."""
    calls: list[object] = []

    def configure(build: object) -> None:
        calls.append(build)

    def factory(ctx: object) -> object:
        return ctx

    register_component(
        ComponentSpec(
            pack="acme",
            name="acme.callback",
            phase="after_step",
            priority=0,
            factory=factory,
            configure_backend=configure,
        )
    )

    spec = build_spec(_cfg(components=[{"name": "acme.callback"}]), _args())

    assert [selection.name for selection in spec.components] == ["acme.callback"]
    assert calls == []
