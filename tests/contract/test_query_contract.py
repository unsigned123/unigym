"""Public contract: RUNTIME_QUERY trait and registry factory."""

from __future__ import annotations

from dataclasses import replace

import pytest

from unigym.backends.compose import BackendRuntime, backend_runtime, validate_backend_runtime
from unigym.capabilities.traits import Trait

_QUERY_BACKENDS = ("mujoco", "mjwarp", "isaaclab2", "isaaclab3_physx", "isaaclab3_newton")


def test_all_backends_declare_runtime_query_with_a_factory() -> None:
    """The trait and its lazy factory are declared together on every backend."""
    for name in _QUERY_BACKENDS:
        runtime = backend_runtime(name)
        assert Trait.RUNTIME_QUERY in runtime.spec.traits
        assert runtime.bindings.query_backend is not None


def test_trait_without_factory_fails_registration() -> None:
    """A backend cannot advertise the trait without a query factory."""
    runtime = backend_runtime("mujoco")
    broken = BackendRuntime(
        spec=runtime.spec, bindings=replace(runtime.bindings, query_backend=None)
    )

    with pytest.raises(RuntimeError, match="RUNTIME_QUERY.*query_backend"):
        validate_backend_runtime(broken)


def test_factory_without_trait_fails_registration() -> None:
    """A backend cannot carry a query factory without the trait."""
    runtime = backend_runtime("isaaclab2")
    without_trait = frozenset(
        trait for trait in runtime.spec.traits if trait is not Trait.RUNTIME_QUERY
    )
    broken = BackendRuntime(
        spec=replace(runtime.spec, traits=without_trait), bindings=runtime.bindings
    )

    with pytest.raises(RuntimeError, match="query_backend.*RUNTIME_QUERY"):
        validate_backend_runtime(broken)
