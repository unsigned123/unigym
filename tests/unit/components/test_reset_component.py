"""ResetComponent composes spawn/q0 writes and the canonical backend reset."""

from __future__ import annotations

import numpy as np
import torch

from unigym.components.base import RunnerContext
from unigym.components.reset import ResetComponent
from unigym.runtime.controllers import ArticulationRuntime
from unigym.values import ValueStore

from tests._support.action_writer import bound_action_writer
from tests._support.control import bound_control_requests
from tests._support.fakes.backend_contract import (
    ARTICULATION_NAME,
    JOINT_NAMES,
    FakeSceneBackend,
)


class _Writer:
    """A reset-state writer that records the shared order."""

    def __init__(self, log: list[str]) -> None:
        self._log = log

    def write_reset_state(self, ctx: RunnerContext) -> None:
        del ctx
        self._log.append("writer")


class _ResetRecorder(FakeSceneBackend):
    """A fake backend that records when the canonical reset runs."""

    def __init__(self, log: list[str], *, num_envs: int) -> None:
        super().__init__(num_envs=num_envs)
        self._log = log
        self.resets: list[tuple[int, ...]] = []

    def on_reset(self, env_ids) -> None:
        ids = tuple(int(env_id) for env_id in env_ids)
        self.resets.append(ids)
        self._log.append("backend")
        super().on_reset(env_ids)


def _articulation() -> ArticulationRuntime:
    return ArticulationRuntime(
        name=ARTICULATION_NAME,
        root="free",
        joint_names=JOINT_NAMES,
        q0=torch.tensor([0.5, -0.5], dtype=torch.float32),
        spawn={"pos": (1.0, 2.0, 3.0), "yaw": 0.0},
    )


def _context(
    backend: FakeSceneBackend,
    store: ValueStore,
    env_ids: tuple[int, ...],
) -> RunnerContext:
    return RunnerContext(
        backend=backend,
        value_store=store,
        action_writer=bound_action_writer(backend),
        control_requests=bound_control_requests(store),
        tick=0,
        env_ids=env_ids,
        component_count=1,
    )


def test_reset_writes_declared_spawn_and_q0_for_selected_rows() -> None:
    """Reset writes only the selected rows and then resets the backend."""
    backend = FakeSceneBackend(num_envs=3)
    store = ValueStore(num_envs=3, device="cpu")
    component = ResetComponent(articulations={ARTICULATION_NAME: _articulation()})
    store.begin_tick(0)

    component.before_reset(_context(backend, store, (0, 2)))

    positions, _, _, _ = backend.read_root_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(positions[0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(positions[2], [1.0, 2.0, 3.0])
    assert backend.contact_cache_epoch == 0
    q, _ = backend.read_articulation_joint_state(None, ARTICULATION_NAME)
    np.testing.assert_allclose(q[0], [0.5, -0.5])
    np.testing.assert_allclose(q[2], [0.5, -0.5])
    store.end_tick()


def test_reset_composes_external_writers_before_the_canonical_backend_reset() -> None:
    """Additional writers run in order before the component calls on_reset."""
    log: list[str] = []
    backend = _ResetRecorder(log, num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    component = ResetComponent(
        articulations={ARTICULATION_NAME: _articulation()},
        writers=(_Writer(log),),
    )
    store.begin_tick(0)

    component.before_reset(_context(backend, store, (0,)))

    assert log == ["writer", "backend"]
    assert backend.resets == [(0,)]
    store.end_tick()


def test_reset_without_articulations_still_calls_the_canonical_backend_reset() -> None:
    """A bare ResetComponent is the canonical reset owner for a minimal stack."""
    log: list[str] = []
    backend = _ResetRecorder(log, num_envs=2)
    store = ValueStore(num_envs=2, device="cpu")
    component = ResetComponent()
    store.begin_tick(0)

    component.before_reset(_context(backend, store, (1,)))

    assert log == ["backend"]
    assert backend.resets == [(1,)]
    store.end_tick()


def test_reset_with_an_empty_selection_does_not_reset_the_backend() -> None:
    """An empty normalized selection has no state writes and no backend reset."""
    log: list[str] = []
    backend = _ResetRecorder(log, num_envs=1)
    store = ValueStore(num_envs=1, device="cpu")
    component = ResetComponent(articulations={ARTICULATION_NAME: _articulation()})
    store.begin_tick(0)

    component.before_reset(_context(backend, store, ()))

    assert log == []
    assert backend.resets == []
    store.end_tick()
