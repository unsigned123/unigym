"""RunnerContext keeps a closed, validated runtime field set."""

from __future__ import annotations

import dataclasses

import pytest

from unigym.components import ActionTrace, ComponentTrace, RunnerContext
from unigym.values import ValueStore

from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests
from tests._support.fakes.backend_contract import FakeSceneBackend


def _context(**overrides: object) -> RunnerContext:
    backend = FakeSceneBackend(num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    fields: dict[str, object] = {
        "backend": backend,
        "value_store": store,
        "action_writer": bound_action_writer(backend),
        "control_requests": bound_control_requests(store),
        "tick": 3,
        "env_ids": (0, 1),
        "component_count": 2,
        "output_dir": None,
        "run_dir": None,
        "debug_stamps": None,
        "action_trace": None,
    }
    fields.update(overrides)
    return RunnerContext(**fields)


def test_context_exposes_the_closed_runtime_field_set() -> None:
    """The context has exactly the documented fields and no smuggled surfaces."""
    ctx = _context(
        debug_stamps=ComponentTrace(limit=8),
        action_trace=ActionTrace(limit=8),
    )

    assert [field.name for field in dataclasses.fields(RunnerContext)] == [
        "backend",
        "value_store",
        "action_writer",
        "control_requests",
        "tick",
        "env_ids",
        "component_count",
        "output_dir",
        "run_dir",
        "debug_stamps",
        "action_trace",
    ]
    for forbidden in (
        "adapter",
        "sink",
        "env",
        "term_group",
        "action_plan",
        "obs_plan",
        "metadata",
    ):
        assert not hasattr(ctx, forbidden)
    assert not hasattr(ctx, "__dict__")


def test_context_is_frozen() -> None:
    """A component cannot mutate another component's context."""
    ctx = _context()

    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(ctx, "tick", 4)


def test_context_preserves_env_id_order_and_defaults_debug_to_none() -> None:
    """Selected ids keep caller order and tracing is opt-in."""
    ctx = _context(env_ids=(1, 0))

    assert ctx.env_ids == (1, 0)
    assert ctx.debug_stamps is None


@pytest.mark.parametrize("tick", [True, -1, 1.0, "1", None])
def test_context_rejects_an_invalid_tick(tick: object) -> None:
    """The policy tick is a non-negative int, never a bool or non-int."""
    with pytest.raises(ValueError, match="tick"):
        _context(tick=tick)


@pytest.mark.parametrize("component_count", [True, -1, 1.0, "1", None])
def test_context_rejects_an_invalid_component_count(component_count: object) -> None:
    """The registered count is a non-negative int, never a bool."""
    with pytest.raises(ValueError, match="component_count"):
        _context(component_count=component_count)


@pytest.mark.parametrize(
    ("env_ids", "error", "match"),
    [
        ([0, 1], TypeError, "tuple"),
        ((0, "1"), TypeError, "non-int"),
        ((0, True), TypeError, "non-int"),
        ((0, 2), ValueError, "outside"),
        ((0, 0), ValueError, "duplicate-free"),
    ],
)
def test_context_rejects_invalid_env_ids(
    env_ids: object, error: type[Exception], match: str
) -> None:
    """Env ids must be an in-range, duplicate-free tuple of plain ints."""
    with pytest.raises(error, match=match):
        _context(env_ids=env_ids)


def test_context_rejects_a_non_backend() -> None:
    """The engine owner must be a Backend, not an arbitrary object."""
    with pytest.raises(TypeError, match="backend"):
        _context(backend=object())


def test_context_rejects_a_non_value_store() -> None:
    """The value transport must be a ValueStore, not an arbitrary object."""
    with pytest.raises(TypeError, match="value_store"):
        _context(value_store=object())


def test_context_rejects_a_non_trace_debug_stamps() -> None:
    """The debug stamp channel is a ComponentTrace or None."""
    with pytest.raises(TypeError, match="debug_stamps"):
        _context(debug_stamps=object())


def test_context_requires_an_action_writer_and_optional_action_trace() -> None:
    """The writer facade is always present; the action trace is opt-in."""
    with pytest.raises(TypeError, match="action_writer"):
        _context(action_writer=object())
    with pytest.raises(TypeError, match="action_trace"):
        _context(action_trace=object())
    with pytest.raises(TypeError, match="control_requests"):
        _context(control_requests=object())


@pytest.mark.parametrize("path", ["", 1, True])
def test_context_rejects_invalid_paths(path: object) -> None:
    """A run/output path is None or a non-empty str."""
    with pytest.raises(ValueError, match="output_dir"):
        _context(output_dir=path)
    with pytest.raises(ValueError, match="run_dir"):
        _context(run_dir=path)
