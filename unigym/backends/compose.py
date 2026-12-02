"""Composition root: the canonical backend metadata.

:class:`BackendRuntime` is the composition-facing value object: the pure
:class:`~unigym.capabilities.specs.BackendSpec` of one canonical backend.
Only composition code (``run._build``, ``env.backends``) may import this
module; neutral layers use the spec metadata directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from unigym.capabilities.selection import canonical_or_error
from unigym.capabilities.specs import BACKEND_SPECS, BackendSpec

__all__ = [
    "BackendRuntime",
    "backend_runtime",
]


@dataclass(frozen=True)
class BackendRuntime:
    """One backend's pure spec."""

    spec: BackendSpec


def backend_runtime(name: str) -> BackendRuntime:
    """Return the composition runtime for canonical backend *name*.

    Raises:
        BackendSelectionError: *name* is not a canonical backend name.
    """
    canonical = canonical_or_error(name)
    return BackendRuntime(spec=BACKEND_SPECS[canonical])
