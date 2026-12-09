"""ComponentRegistry validation, priority ordering and substep ownership."""

from __future__ import annotations

import pytest

from unigym.components import ComponentDependencyError, ComponentRegistry, RunnerContext


class _Component:
    """A real structural component that records its hook calls."""

    def __init__(
        self,
        name: str,
        *,
        phase: str = "before_step",
        priority: object = 0,
        requires: tuple[str, ...] = (),
    ) -> None:
        self.name = name
        self.phase = phase
        self.priority = priority
        self.requires = requires
        self.calls: list[str] = []

    def on_tick(self, ctx: RunnerContext) -> None:
        self.calls.append("on_tick")

    def after_reset(self, ctx: RunnerContext) -> None:
        self.calls.append("after_reset")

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

    def after_reset(self, ctx: RunnerContext) -> None:
        return None

    def on_close(self, ctx: RunnerContext) -> None:
        return None


class _NonCallableTick:
    """A component whose tick hook is present but not callable."""

    name = "non-callable-tick"
    phase = "before_step"
    priority = 0
    on_tick = None

    def after_reset(self, ctx: RunnerContext) -> None:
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


def test_multiple_before_substep_components_are_exposed_in_order() -> None:
    """Every substep writer runs in the same priority/registration order."""
    first = _SubstepComponent("first", priority=1)
    second = _SubstepComponent("second", priority=10)
    other = _Component("observe")

    registry = ComponentRegistry([first, other, second])

    assert _names(registry.before_substep_components()) == ["second", "first"]
    assert len(registry) == 3


def test_registry_without_a_substep_component_reports_an_empty_tuple() -> None:
    """The substep hook is optional."""
    registry = ComponentRegistry([_Component("plain")])

    assert registry.before_substep_components() == ()


def test_before_substep_on_after_step_component_is_rejected() -> None:
    """A substep hook on an after_step component is never silently ignored."""
    misfit = _SubstepComponent("misfit", phase="after_step")

    with pytest.raises(ValueError, match="before_substep"):
        ComponentRegistry([misfit])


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


def test_dependency_runs_before_a_higher_priority_dependent() -> None:
    """A dependency always precedes its dependent, regardless of priority."""
    dependent = _Component("dependent", priority=100, requires=("base",))
    base = _Component("base", priority=-100)

    registry = ComponentRegistry([dependent, base])

    assert _names(registry.phase("before_step")) == ["base", "dependent"]
    assert _names(registry.lifecycle()) == ["base", "dependent"]
    assert _names(registry.close_order()) == ["dependent", "base"]


def test_ready_set_keeps_priority_order_for_unrelated_components() -> None:
    """Independent components keep the historical priority/tie order."""
    base = _Component("base", priority=-5)
    dependent = _Component("dependent", priority=0, requires=("base",))
    unrelated = _Component("unrelated", priority=10)

    registry = ComponentRegistry([base, dependent, unrelated])

    # unrelated (10) is ready with base (-5); dependent waits for base.
    assert _names(registry.phase("before_step")) == ["unrelated", "base", "dependent"]


def test_dependency_chain_orders_leaf_to_root() -> None:
    """A chain orders each dependency before its dependent."""
    root = _Component("root", priority=100, requires=("middle",))
    middle = _Component("middle", priority=0, requires=("leaf",))
    leaf = _Component("leaf", priority=-100)

    registry = ComponentRegistry([root, middle, leaf])

    assert _names(registry.phase("before_step")) == ["leaf", "middle", "root"]
    assert _names(registry.close_order()) == ["root", "middle", "leaf"]


def test_after_step_component_may_require_a_before_step_component() -> None:
    """A dependency in an earlier phase is legal and already runs first."""
    before = _Component("before", phase="before_step")
    after = _Component("after", phase="after_step", requires=("before",))

    registry = ComponentRegistry([after, before])

    assert _names(registry.phase("before_step")) == ["before"]
    assert _names(registry.phase("after_step")) == ["after"]


def test_missing_dependency_is_rejected() -> None:
    """A dependency outside the selected component set is a hard error."""
    with pytest.raises(ComponentDependencyError, match="unknown component"):
        ComponentRegistry([_Component("dependent", requires=("ghost",))])


def test_self_dependency_is_rejected() -> None:
    """A component may not require itself."""
    with pytest.raises(ComponentDependencyError, match="itself"):
        ComponentRegistry([_Component("loop", requires=("loop",))])


def test_duplicate_dependency_is_rejected() -> None:
    """A repeated dependency name is an explicit error."""
    with pytest.raises(ComponentDependencyError, match="duplicates"):
        ComponentRegistry([_Component("base"), _Component("dependent", requires=("base", "base"))])


def test_dependency_cycle_is_rejected_with_a_path() -> None:
    """A cycle names the participating components."""
    first = _Component("first", requires=("second",))
    second = _Component("second", requires=("first",))

    with pytest.raises(ComponentDependencyError, match="first.*second.*first"):
        ComponentRegistry([first, second])


def test_before_step_component_may_not_require_a_later_phase() -> None:
    """A before_step dependency on an after_step component is illegal."""
    before = _Component("before", phase="before_step", requires=("after",))
    after = _Component("after", phase="after_step")

    with pytest.raises(ComponentDependencyError, match="later phase"):
        ComponentRegistry([before, after])


def test_close_order_without_dependencies_stays_historical() -> None:
    """With no requires edges, close order equals the historical lifecycle order."""
    second = _Component("second", priority=0)
    first = _Component("first", priority=0)
    registry = ComponentRegistry([second, first])

    assert _names(registry.lifecycle()) == ["second", "first"]
    assert _names(registry.close_order()) == ["second", "first"]
