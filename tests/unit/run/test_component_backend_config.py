"""Unit: the build-time component backend configuration pass and merge."""

from __future__ import annotations

import operator

import pytest
import torch

from unigym.components import ComponentSpec
from unigym.components.backend_config import BackendConfigurator
from unigym.components.registry import (
    register_component,
    restore_component_registry,
    snapshot_component_registry,
)
from unigym.contact_contract import BackendContactConfig
from unigym.errors import ConfigError
from unigym.registration import RegistrationPhase, enter_phase
from unigym.run._build.backend_config import configure_component_backends
from unigym.run.spec import ComponentSelection


@pytest.fixture(autouse=True)
def _isolate_component_registry():
    snapshot = snapshot_component_registry()
    enter_phase(RegistrationPhase.ACTIVATE)
    try:
        yield
    finally:
        restore_component_registry(snapshot)


def _register(name: str, callback) -> None:
    pack = name.split(".", 1)[0]

    def factory(context: object) -> object:
        return context

    register_component(
        ComponentSpec(
            pack=pack,
            name=name,
            phase="after_step",
            priority=0,
            factory=factory,
            configure_backend=callback,
        )
    )


def _run(selections: tuple[ComponentSelection, ...]) -> BackendContactConfig | None:
    return configure_component_backends(
        selections=selections,
        num_envs=2,
        device=torch.device("cpu"),
        policy_dt=0.02,
        config_path="run.yaml",
    )


def test_callback_receives_identity_clock_and_frozen_options() -> None:
    """The face carries the selected identity, clock facts and frozen options."""
    seen: list[tuple[object, ...]] = []
    options_seen: list[object] = []

    def callback(build: BackendConfigurator) -> None:
        seen.append((build.pack, build.name, build.num_envs, build.device, build.policy_dt))
        options_seen.append(build.options)

    _register("acme.reward", callback)

    _run((ComponentSelection("acme.reward", {"weight": 0.5}),))

    assert seen == [("acme", "acme.reward", 2, torch.device("cpu"), 0.02)]
    assert options_seen == [{"weight": 0.5}]
    with pytest.raises(TypeError):
        operator.setitem(options_seen[0], "weight", 1.0)


@pytest.mark.parametrize(
    "attribute",
    [
        "backend",
        "scene",
        "value_store",
        "runner",
        "writer",
        "logger",
        "action_writer",
        "control_requests",
        "env_ids",
        "output_dir",
        "run_dir",
    ],
)
def test_face_exposes_no_runtime_or_allocation_handle(attribute: str) -> None:
    """The face has no engine, scene, transport, runner, output or path handle."""
    leaked: list[bool] = []

    def callback(build: BackendConfigurator) -> None:
        leaked.append(hasattr(build, attribute))

    _register("acme.reward", callback)
    _run((ComponentSelection("acme.reward"),))

    assert leaked == [False]


def test_each_selected_callback_runs_once_in_selection_order_skipping_core() -> None:
    """Callbacks run once per selected external component in selection order."""
    calls: list[str] = []

    _register("acme.a", lambda build: calls.append("acme.a"))
    _register("acme.b", lambda build: calls.append("acme.b"))

    _run(
        (
            ComponentSelection("acme.a"),
            ComponentSelection("action"),
            ComponentSelection("acme.b"),
        )
    )

    assert calls == ["acme.a", "acme.b"]


def test_registration_does_not_invoke_the_callback() -> None:
    """Registering a spec is metadata-only; the callback stays inert."""
    calls: list[object] = []
    _register("acme.reward", lambda build: calls.append(build))

    assert calls == []


def test_callback_exception_becomes_config_error_and_stops_later_callbacks() -> None:
    """A raising callback fails the pass naming the component; later ones skip."""
    later: list[str] = []

    def _boom(build: BackendConfigurator) -> None:
        raise RuntimeError("boom")

    _register("acme.a", _boom)
    _register("acme.b", lambda build: later.append("acme.b"))

    with pytest.raises(ConfigError, match="acme.a"):
        _run((ComponentSelection("acme.a"), ComponentSelection("acme.b")))

    assert later == []


def test_non_none_return_becomes_config_error() -> None:
    """A callback must return None; any other value fails the build."""

    def _returns_object(build: BackendConfigurator) -> object:
        return {"requirements": True}

    _register("acme.reward", _returns_object)

    with pytest.raises(ConfigError, match="must return None"):
        _run((ComponentSelection("acme.reward"),))


def test_retained_face_is_sealed_after_the_callback_returns() -> None:
    """A retained face rejects requests once its callback has returned."""
    retained: list[BackendConfigurator] = []

    _register("acme.reward", lambda build: retained.append(build))
    _run((ComponentSelection("acme.reward"),))

    with pytest.raises(RuntimeError, match="sealed"):
        retained[0].request_contact_capture(body_info=True)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (
            {"body_info": True},
            {"point_info": True},
            BackendContactConfig(body_info=True, point_info=True),
        ),
        (
            {"body_info": True, "bodies": ("x", "y")},
            {"body_info": True, "bodies": ("y", "z")},
            BackendContactConfig(body_info=True, bodies=("x", "y", "z")),
        ),
        (
            {"body_info": True, "bodies": ("x",)},
            {"point_info": True},
            BackendContactConfig(body_info=True, point_info=True),
        ),
        (
            {"point_info": True, "max_points": None},
            {"point_info": True, "max_points": 5},
            BackendContactConfig(point_info=True),
        ),
        (
            {"point_info": True, "max_points": 3},
            {"point_info": True, "max_points": 5},
            BackendContactConfig(point_info=True, max_points=5),
        ),
        (
            {"point_info": True, "point_detail": True},
            {"point_info": True, "max_points": 4},
            BackendContactConfig(point_info=True, point_detail=True),
        ),
    ],
)
def test_contact_requests_merge_into_a_superset(
    first: dict[str, object],
    second: dict[str, object],
    expected: BackendContactConfig,
) -> None:
    """Flags OR, bodies form an ordered union and max_points is a superset cap."""
    _register("acme.a", lambda build: build.request_contact_capture(**first))
    _register("acme.b", lambda build: build.request_contact_capture(**second))

    assert _run((ComponentSelection("acme.a"), ComponentSelection("acme.b"))) == expected


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"point_detail": True},
        {"max_points": 4},
        {"bodies": ("x",)},
        {"body_info": True, "bodies": "not-a-sequence"},
    ],
)
def test_malformed_standalone_request_fails_with_the_component_name(
    request_kwargs: dict[str, object],
) -> None:
    """A malformed request fails at its callback with the component named."""
    _register("acme.reward", lambda build: build.request_contact_capture(**request_kwargs))

    with pytest.raises(ConfigError, match="acme.reward"):
        _run((ComponentSelection("acme.reward"),))


def test_noop_request_does_not_widen_a_sibling_body_filter() -> None:
    """A callback that requests nothing does not turn a sibling filter into all bodies."""
    _register("acme.a", lambda build: build.request_contact_capture())
    _register(
        "acme.b",
        lambda build: build.request_contact_capture(body_info=True, bodies=("x",)),
    )

    assert _run((ComponentSelection("acme.a"), ComponentSelection("acme.b"))) == (
        BackendContactConfig(body_info=True, bodies=("x",))
    )


def test_no_contact_request_returns_none() -> None:
    """A pass with no contact request (or no callback) yields no backend config."""
    _register("acme.reward", lambda build: None)
    _register("acme.silent", None)

    assert _run((ComponentSelection("acme.reward"), ComponentSelection("acme.silent"))) is None


def test_unregistered_selection_fails_before_any_backend_allocation() -> None:
    """A selected name that is no longer registered is a teaching ConfigError."""

    with pytest.raises(ConfigError, match="acme.missing"):
        _run((ComponentSelection("acme.missing"),))
