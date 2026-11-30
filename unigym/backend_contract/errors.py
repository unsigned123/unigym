"""Error hierarchy for the neutral backend contract.

Every failure raised by :mod:`unigym.backend_contract` derives from
:class:`BackendContractError`.  Each concrete error carries the offending field,
capability or entity in its message so a boundary failure is self-describing.
The class names and the ``CapabilityNotSupported``-is-``NotImplementedError``
compatibility are frozen by ``CONTRACT_API_VERSION``.
"""

from __future__ import annotations

from collections.abc import Sequence

from unigym.errors import UniGymError

__all__ = [
    "BackendClosedError",
    "BackendContractError",
    "BackendInvariantError",
    "CapabilityNotSupported",
    "InvalidBackendRequest",
    "UnknownEntityError",
]


class BackendContractError(UniGymError):
    """Base class for every neutral backend-contract failure."""


class BackendClosedError(BackendContractError):
    """A backend verb was called after the backend was closed."""

    def __init__(self, backend: str) -> None:
        self.backend = backend
        super().__init__(f"backend {backend!r} is closed")


class CapabilityNotSupported(BackendContractError, NotImplementedError):
    """A read or write kind was requested without its capability enabled."""

    def __init__(self, *, backend: str, capability: str, kind: str) -> None:
        self.backend = backend
        self.capability = capability
        self.kind = kind
        super().__init__(
            f"backend {backend!r} does not support capability {capability!r} " f"for kind {kind!r}"
        )


class UnknownEntityError(BackendContractError):
    """A request named an entity that the scene does not contain."""

    def __init__(self, *, entity_kind: str, name: str, available: Sequence[str]) -> None:
        self.entity_kind = entity_kind
        self.name = name
        self.available = tuple(available)
        super().__init__(f"unknown {entity_kind} {name!r}; available: {list(self.available)!r}")


class InvalidBackendRequest(BackendContractError, ValueError):
    """A request failed neutral shape, dtype, name or range validation."""

    def __init__(self, *, field: str, expected: str, actual: str) -> None:
        self.field = field
        self.expected = expected
        self.actual = actual
        super().__init__(f"invalid {field!r}: expected {expected}; got {actual}")


class BackendInvariantError(BackendContractError):
    """A backend violated its own invariant or received an impossible value."""
