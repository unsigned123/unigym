"""BackendArticulation ABC surface."""

from __future__ import annotations

import inspect

from unigym.backend_contract import BackendArticulation

_EXPECTED_ABSTRACT = {
    "name",
    "joint_names",
    "actuator_names",
    "root_body",
    "q0",
    "joint_limits",
    "resolve_joint_indices",
    "to_joint_vector",
    "from_joint_vector",
}


def test_backend_articulation_is_abstract_with_exact_descriptor_surface():
    """BackendArticulation is abstract and exposes descriptors/translators only."""
    assert inspect.isabstract(BackendArticulation)
    assert BackendArticulation.__abstractmethods__ == _EXPECTED_ABSTRACT
    for verb in ("read", "write", "step", "on_reset", "close"):
        assert not hasattr(BackendArticulation, verb)
