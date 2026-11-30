"""Capability flags for the neutral backend contract.

Capabilities are plain exact booleans with no trait, rule, scope or spec
vocabulary.  They are metadata: a caller gates an optional operation on the
flag, and a backend that receives that operation without the flag raises
:class:`~unigym.backend_contract.errors.CapabilityNotSupported`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from unigym.backend_contract.errors import BackendInvariantError

__all__ = ["BackendCapabilities"]


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """Optional features a backend may declare.

    Every field defaults to ``False`` so a collection-only backend declares
    nothing.  ``multi_env`` describes native ``N > 1`` support; it is
    independent of a backend that operates at ``num_envs == 1``.  ``props``
    must be ``False`` exactly when the backend's ``props`` mapping is empty.
    """

    multi_env: bool = False
    state_write: bool = False
    camera_read: bool = False
    contact_read: bool = False
    jacobian_read: bool = False
    geometry_read: bool = False
    props: bool = False
    model_edit: bool = False
    native_handle: bool = False

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not bool:
                raise BackendInvariantError(
                    f"capability {field.name!r} must be bool, got " f"{type(value).__name__}"
                )
