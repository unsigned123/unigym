"""ComponentRegistry validation, priority ordering and substep ownership."""

from __future__ import annotations

import pytest

from unigym.components import ComponentRegistry, RunnerContext


class _Component:
    """A real structural component that records its hook calls."""

    def __init__(
        self,
        name: str,
        *,
        phase: str = "before_step",
        priority: object = 0,
    ) -> None:
        self.name = name
        self.phase = phase
        self.priority = priority
        self.calls: list[str] = []

    def on_tick(self, ctx: RunnerContext) -> None:
        self.calls.append("on_tick")

    def on_reset(self, ctx: RunnerContext) -> None:
        self.calls.append("on_reset")

    def on_close(self, ctx: RunnerContext) -> None:
        self.calls.append("on_close")


class _SubstepComponent(_Component):
    """A component that also owns the optional engine-substep hook."""

    def before_substep(self, ctx: RunnerContext) -> None:
        self.calls.append("before_substep")


class _MissingTick:
    """A component missing the required tick hook."""

    name = "missing-tick"
    phase = "before_step"
    priority = 0

    def on_reset(self, ctx: RunnerContext) -> None:
        return None

    def on_close(self, ctx: RunnerContext) -> None:
        return None


class _NonCallableTick:
    """A component whose tick hook is present but not callable."""

    name = "non-callable-tick"
    phase = "before_step"
    priority = 0
    on_tick = None

    def on_reset(self, ctx: RunnerContext) -> None:
        return None

    def on_close(self, ctx: RunnerContext) -> None:
        return None


def _names(components: tuple[object, ...]) -> list[str]:
    return [component.name for component in components]


def test_phase_orders_components_by_descending_priority_then_registration() -> None:
    """Higher priority runs first; equal priority keeps registration order."""
    first = _Component("first", priority=1)
    highest = _Component("highest", priority=10)
    last = _Component("last", priority=1)

    registry = ComponentRegistry([first, highest, last])

    assert _names(registry.phase("before_step")) == ["highest", "first", "last"]


def test_phases_are_ordered_independently() -> None:
    """Each tick phase has its own sorted view."""
    before = _Component("before", phase="before_step", priority=0)
    after_low = _Component("after-low", phase="after_step", priority=0)
    after_high = _Component("after-high", phase="after_step", priority=1000)

    registry = ComponentRegistry([before, after_low, after_high])

    assert _names(registry.phase("before_step")) == ["before"]
    assert _names(registry.phase("after_step")) == ["after-high", "after-low"]


def test_lifecycle_uses_the_same_total_order() -> None:
    """Reset and close see the same stable priority ordering."""
    low = _Component("low", priority=0)
    high = _Component("high", priority=5)

    registry = ComponentRegistry([low, high])

    assert _names(registry.lifecycle()) == ["high", "low"]


def test_duplicate_component_names_are_rejected() -> None:
    """Names are diagnostic identities and must be unique."""
    with pytest.raises(ValueError, match="duplicate component name"):
        ComponentRegistry([_Component("same"), _Component("same")])


@pytest.mark.parametrize("priority", [True, 1.0, "1", None])
def test_non_int_priority_is_rejected(priority: object) -> None:
    """A bool or non-int priority is not a valid ordering key."""
    with pytest.raises(TypeError, match="priority"):
        ComponentRegistry([_Component("bad", priority=priority)])


@pytest.mark.parametrize("phase", ["during", "", None])
def test_invalid_phase_is_rejected(phase: object) -> None:
    """A component must declare one of the two tick phases."""
    with pytest.raises(ValueError, match="phase"):
        ComponentRegistry([_Component("bad", phase=phase)])


def test_empty_name_is_rejected() -> None:
    """An empty name cannot identify a component."""
    with pytest.raises(TypeError, match="name"):
        ComponentRegistry([_Component("")])


def test_missing_tick_hook_is_rejected() -> None:
    """Every component must implement on_tick."""
    with pytest.raises(TypeError, match="on_tick"):
        ComponentRegistry([_MissingTick()])


def test_non_callable_tick_hook_is_rejected() -> None:
    """An attribute that is not callable does not satisfy a hook."""
    with pytest.raises(TypeError, match="on_tick"):
        ComponentRegistry([_NonCallableTick()])


def test_at_most_one_component_may_declare_before_substep() -> None:
    """Only the single action/control owner may drive engine substeps."""
    with pytest.raises(ValueError, match="before_substep"):
        ComponentRegistry([_SubstepComponent("first"), _SubstepComponent("second")])


def test_single_substep_component_is_exposed_and_counted() -> None:
    """One substep owner is registered and discoverable."""
    owner = _SubstepComponent("control")
    other = _Component("observe")

    registry = ComponentRegistry([owner, other])

    assert registry.before_substep() is owner
    assert len(registry) == 2


def test_registry_without_a_substep_component_reports_none() -> None:
    """The substep hook is optional."""
    registry = ComponentRegistry([_Component("plain")])

    assert registry.before_substep() is None


def test_empty_registry_is_valid() -> None:
    """A registry with no components is empty, not an error."""
    registry = ComponentRegistry([])

    assert len(registry) == 0
    assert registry.phase("before_step") == ()
    assert registry.phase("after_step") == ()
    assert registry.lifecycle() == ()


def test_unknown_phase_query_is_rejected() -> None:
    """Querying an undefined phase fails loudly with the allowed values."""
    registry = ComponentRegistry([_Component("plain")])

    with pytest.raises(ValueError, match="unknown component phase"):
        registry.phase("during")


def test_non_sequence_components_are_rejected() -> None:
    """The registry takes an explicit component sequence, not a string."""
    with pytest.raises(TypeError, match="Sequence"):
        ComponentRegistry("plain")
