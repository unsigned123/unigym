"""Component registration error types.

These errors are the component contract's fail-fast vocabulary.  They live in
a small standard-library-only module so the runtime registry, the spec record
and the pack loader can share one identity without importing a backend or the
torch-backed component protocol.
"""

from __future__ import annotations

__all__ = [
    "ComponentDependencyError",
    "ComponentOrderError",
    "ComponentRegistrationError",
    "ComponentVersionError",
]


class ComponentRegistrationError(ValueError):
    """A component spec, name or factory violates the registration contract."""


class ComponentVersionError(ValueError):
    """A component API or ``requires.unigym`` range is incompatible."""


class ComponentDependencyError(ValueError):
    """A component dependency is missing, duplicated, cyclic or cross-phase."""


class ComponentOrderError(ValueError):
    """A request-capable after-step component is ordered after an output."""
