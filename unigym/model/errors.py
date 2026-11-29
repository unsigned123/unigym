"""Errors raised by the model IR and its collections.

They live in their own module so the neutral IR and its consumers share one
import site.  ``StaleModelError`` is the lifecycle error for a model-bound
read after its native world was closed: it must fail loudly rather than return
a frozen value (design section 9.11).  All three also derive from the public
:class:`unigym.errors.UniGymError` base (S1a).
"""

from __future__ import annotations

from unigym.errors import UniGymError

__all__ = [
    "ModelEditCapabilityError",
    "ModelEditError",
    "ModelIRError",
    "ModelSetError",
    "StaleModelError",
    "UnknownExtensionError",
]


class ModelIRError(UniGymError, ValueError):
    """A structurally invalid model IR (bad reference, range or name)."""


class ModelSetError(UniGymError, RuntimeError):
    """A whole-scene read of a ``ModelSet`` that has no honest merge."""


class UnknownExtensionError(ModelIRError):
    """A serialized namespace extension this version cannot parse."""


class StaleModelError(UniGymError, RuntimeError):
    """A model-bound read targeted a native world that is already closed."""


class ModelEditError(UniGymError, ValueError):
    """A model-edit transaction rejected a name, field or value."""


class ModelEditCapabilityError(UniGymError, NotImplementedError):
    """A backend cannot write a requested model field or target kind."""
