"""External component spec, build context and version-range validation."""

from __future__ import annotations

import math

import pytest
import torch

from unigym._version_range import VersionRangeError, check_range, compare_versions
from unigym.components import (
    COMPONENT_API,
    CORE_COMPONENT_NAMES,
    ComponentBuildContext,
    ComponentRegistrationError,
    ComponentSpec,
    ComponentValueScope,
    ComponentVersionError,
)
from unigym.values import ValueStore

from tests._support.control import bound_control_requests


class _Component:
    name = "acme.reward"
    phase = "before_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def on_tick(self, ctx):
        return None

    def after_reset(self, ctx):
        return None

    def on_close(self, ctx):
        return None


def _factory(ctx: ComponentBuildContext) -> _Component:
    return _Component()


def _spec(**overrides: object) -> ComponentSpec:
    fields: dict[str, object] = {
        "pack": "acme",
        "name": "acme.reward",
        "phase": "before_step",
        "priority": 0,
        "factory": _factory,
    }
    fields.update(overrides)
    return ComponentSpec(**fields)


def test_valid_spec_carries_the_registration_identity() -> None:
    """A valid spec freezes its typed identity and dependency tuple."""
    spec = _spec(priority=-5, requires=["acme.base", "action"])

    assert spec.pack == "acme"
    assert spec.name == "acme.reward"
    assert spec.phase == "before_step"
    assert spec.priority == -5
    assert spec.requires == ("acme.base", "action")
    assert spec.api == COMPONENT_API
    assert spec.requires_unigym is None


@pytest.mark.parametrize("pack", ["Acme", "9acme", "", "acme-pack"])
def test_pack_name_grammar_is_enforced(pack: str) -> None:
    """The pack segment is lowercase snake_case."""
    with pytest.raises(ComponentRegistrationError, match="pack"):
        _spec(pack=pack, name="acme.reward")


@pytest.mark.parametrize("name", ["acme", "other.reward", "acme.Reward", "acme.re-ward", ""])
def test_component_name_grammar_and_prefix_are_enforced(name: str) -> None:
    """An external name is ``<declaring pack>.<local>``."""
    with pytest.raises(ComponentRegistrationError, match="name"):
        _spec(name=name)


def test_core_component_names_are_reserved_vocabulary() -> None:
    """Core names stay reserved and cannot look like an external name."""
    assert "action" in CORE_COMPONENT_NAMES
    assert "output:collect" in CORE_COMPONENT_NAMES
    # A prefixed local segment is legal; the bare core name is not a valid name.
    assert _spec(name="acme.action").name == "acme.action"
    with pytest.raises(ComponentRegistrationError, match="name"):
        _spec(name="action")


def test_negative_priority_is_allowed_but_bool_and_non_int_are_not() -> None:
    """Priorities are signed ints; bool and float are rejected."""
    assert _spec(priority=-3).priority == -3
    for bad in (True, 1.0, "1", None):
        with pytest.raises(ComponentRegistrationError, match="priority"):
            _spec(priority=bad)


@pytest.mark.parametrize(
    "requires",
    ["acme.base", ("acme.reward",), ("acme.base", "acme.base"), ("",)],
)
def test_requires_shape_is_validated(requires: object) -> None:
    """requires is a duplicate-free, self-free tuple of non-empty names."""
    with pytest.raises(ComponentRegistrationError, match="requires"):
        _spec(requires=requires)


def test_requires_normalizes_a_list_to_a_tuple() -> None:
    """A list input is normalized to the frozen tuple."""
    assert _spec(requires=["acme.a"]).requires == ("acme.a",)


def test_component_api_mismatch_is_a_version_error() -> None:
    """A declared component API must equal the supported API."""
    assert COMPONENT_API == 2
    for api in (COMPONENT_API + 1, 1):
        with pytest.raises(ComponentVersionError, match="api"):
            _spec(api=api)


def test_non_callable_factory_is_rejected() -> None:
    """A factory must be callable."""
    with pytest.raises(ComponentRegistrationError, match="factory"):
        _spec(factory=object())


def test_configure_backend_defaults_to_none() -> None:
    """A spec carries no build-time backend callback unless it declares one."""
    assert _spec().configure_backend is None


def test_configure_backend_callable_is_stored_unchanged() -> None:
    """A declared build-time callback is stored as the exact callable object."""

    def callback(build: object) -> None:
        return None

    assert _spec(configure_backend=callback).configure_backend is callback


@pytest.mark.parametrize("value", [object(), 5, "callback"])
def test_non_callable_configure_backend_is_rejected(value: object) -> None:
    """A present but non-callable ``configure_backend`` fails at construction."""
    with pytest.raises(ComponentRegistrationError, match="configure_backend"):
        _spec(configure_backend=value)


@pytest.mark.parametrize("value", [">=0.111,<0.112", "<99", "==0.111.0"])
def test_requires_unigym_accepts_restricted_grammar(value: str) -> None:
    """Well-formed restricted ranges are stored verbatim."""
    assert _spec(requires_unigym=value).requires_unigym == value


@pytest.mark.parametrize("value", ["", ">=1.0,", "!=1.0", "1.2.*", ">=", "1..2"])
def test_malformed_requires_unigym_is_a_version_error(value: str) -> None:
    """An unsupported operator or malformed version fails fast."""
    with pytest.raises(ComponentVersionError, match="requires_unigym"):
        _spec(requires_unigym=value)


def test_requires_unigym_comparison_uses_dotted_integers() -> None:
    """Comparison is numeric, segment by segment, with missing segments zero."""
    assert compare_versions("0.111.0", "0.111") == 0
    assert compare_versions("0.112", "0.111.9") > 0
    _spec(requires_unigym=">=0.111,<0.112").check_unigym(version="0.111.0")
    with pytest.raises(ComponentVersionError, match=r">=0.999"):
        _spec(requires_unigym=">=0.999").check_unigym(version="0.111.0")


def test_check_range_names_the_failing_clause() -> None:
    """A failed explicit check names the requirement, version and clause."""
    with pytest.raises(VersionRangeError) as info:
        check_range("<0.1", what="pack 'acme'", version="0.111.0")
    message = str(info.value)
    assert "acme" in message
    assert "0.111.0" in message
    assert "<0.1" in message


def _scope() -> tuple[ComponentValueScope, ValueStore]:
    store = ValueStore(num_envs=2, device="cpu")
    return ComponentValueScope(store, "acme.reward"), store


def test_build_context_freezes_options_and_validates_fields() -> None:
    """The build context is frozen and deep-freezes its JSON options."""
    scope, store = _scope()
    context = ComponentBuildContext(
        pack="acme",
        name="acme.reward",
        num_envs=2,
        device=torch.device("cpu"),
        policy_dt=0.02,
        options={"weight": 0.5, "nested": {"enabled": True}},
        values=scope,
        requests=bound_control_requests(store, component="acme.reward"),
        output_dir="/tmp/out",
        run_dir="/tmp/run",
    )

    assert context.options == {"weight": 0.5, "nested": {"enabled": True}}
    with pytest.raises(TypeError):
        context.options["weight"] = 1.0  # type: ignore[index]
    assert context.values is scope
    assert context.output_dir == "/tmp/out"
    assert context.run_dir == "/tmp/run"
    assert store.num_envs == 2


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("num_envs", 0, ValueError),
        ("num_envs", True, ValueError),
        ("device", "cpu", TypeError),
        ("policy_dt", 0.0, ValueError),
        ("policy_dt", math.inf, ValueError),
        ("policy_dt", True, ValueError),
        ("options", [], ComponentRegistrationError),
        ("values", object(), TypeError),
        ("requests", object(), TypeError),
        ("output_dir", "", ValueError),
        ("run_dir", 1, ValueError),
    ],
)
def test_build_context_rejects_invalid_fields(
    field: str, value: object, error: type[Exception]
) -> None:
    """Every build-context field is validated with a teaching error."""
    scope, store = _scope()
    fields: dict[str, object] = {
        "pack": "acme",
        "name": "acme.reward",
        "num_envs": 2,
        "device": torch.device("cpu"),
        "policy_dt": 0.02,
        "options": {"weight": 0.5},
        "values": scope,
        "requests": bound_control_requests(store, component="acme.reward"),
        "output_dir": None,
        "run_dir": None,
    }
    fields[field] = value
    with pytest.raises(error, match=field):
        ComponentBuildContext(**fields)


def test_value_scope_publishes_emits_and_clears_under_the_namespace() -> None:
    """Every write is prefixed with ``component/<name>/``."""
    scope, store = _scope()
    store.begin_tick(0)
    try:
        scope.publish("count", torch.zeros(2))
        scope.emit("event", {"ok": True})
        assert "component/acme.reward/count" in store
        assert "component/acme.reward/event" in store
        assert [event.name for event in store.events()] == ["component/acme.reward/event"]
    finally:
        store.end_tick()
    scope.clear("count")
    assert "component/acme.reward/count" not in store


@pytest.mark.parametrize(
    "name",
    ["action/raw", "obs/value", "runtime/reset_due", "condition/due", "Bad", "a//b", "/a", "a/"],
)
def test_value_scope_rejects_core_namespaces_and_bad_paths(name: str) -> None:
    """Local names may not claim a core root or break the path grammar."""
    scope, _ = _scope()
    with pytest.raises(ValueError, match="component value name"):
        scope.publish(name, {"ok": True})


def test_value_scope_has_no_read_face() -> None:
    """The scope is write-only; reads stay on the shared value store."""
    scope, _ = _scope()
    for forbidden in ("get", "snapshot", "latest", "events"):
        assert not hasattr(scope, forbidden)


def test_request_capabilities_default_to_false_and_are_bool_only() -> None:
    """The three request capabilities are explicit booleans, not integers."""
    spec = _spec()
    assert spec.may_request_terminal is False
    assert spec.may_request_reset is False
    assert spec.may_request_stop is False

    assert _spec(may_request_terminal=True).may_request_terminal is True
    for field_name in (
        "may_request_terminal",
        "may_request_reset",
        "may_request_stop",
    ):
        for bad in (1, 0, "true", None):
            with pytest.raises(ComponentRegistrationError, match=field_name):
                _spec(**{field_name: bad})
