"""Backend ABC frozen verb/property surface."""

from __future__ import annotations

import inspect

from unigym.backend_contract import Backend

_EXPECTED_ABSTRACT = {
    "capabilities",
    "settings",
    "scene",
    "articulations",
    "props",
    "read",
    "write",
    "step",
    "on_reset",
    "close",
}

_FORBIDDEN_MEMBERS = (
    "reset_envs",
    "reset_all",
    "record",
    "obs",
    "query",
    "snapshot",
    "restore",
    "native",
    "model_edit",
    "step_dt",
    "num_envs",
    "device",
    "perm_il2pol",
    "perm_pol2il",
    "to_policy_order",
    "set_root_state",
    "set_joint_state",
    "settle",
)


def test_backend_is_abstract_with_exactly_the_frozen_surface():
    """Backend is abstract with exactly five verbs and five properties."""
    assert inspect.isabstract(Backend)
    assert Backend.__abstractmethods__ == _EXPECTED_ABSTRACT


def test_backend_exposes_no_observation_query_reset_or_timing_members():
    """No observation, query, reset-selection or policy-timing member exists."""
    for name in _FORBIDDEN_MEMBERS:
        assert not hasattr(Backend, name), name


def test_backend_step_defaults_to_one_substep():
    """The step verb defaults to one engine substep."""
    signature = inspect.signature(Backend.step)
    assert signature.parameters["steps"].default == 1


def test_backend_context_manager_is_concrete():
    """The context-manager hooks are concrete, not part of the abstract set."""
    assert "__enter__" not in Backend.__abstractmethods__
    assert "__exit__" not in Backend.__abstractmethods__
    assert callable(Backend.__enter__)
    assert callable(Backend.__exit__)
