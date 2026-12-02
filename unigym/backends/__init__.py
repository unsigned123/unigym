"""Backend composition package.

Layout:

* :mod:`unigym.capabilities` — pure backend vocabulary (canonical names,
  version probes, canonical selection); no concrete backend imports.
* ``unigym/backends/compose.py`` — ``BackendRuntime`` + ``backend_runtime()``,
  the composition-facing value object.
* ``unigym/backends/<backend>/`` — that backend's implementation.

Neutral layers import :mod:`unigym.capabilities` only; composition code
imports :mod:`unigym.backends.compose`.  Everything under
``backends/<backend>/`` is where module-level engine imports (mujoco) are
allowed — nowhere else in ``unigym/``.
"""

from __future__ import annotations

from unigym.backends.compose import BackendRuntime, backend_runtime
from unigym.capabilities.selection import (
    BackendSelectionError,
    StackProbe,
    select_backend,
    selection_error,
)
from unigym.capabilities.specs import (
    BackendSpec,
    backend_spec,
    validate_backend_options,
)
from unigym.capabilities.traits import CANONICAL_BACKENDS, build_name, known_backends
from unigym.capabilities.versions import mujoco_version

__all__ = [
    "CANONICAL_BACKENDS",
    "BackendRuntime",
    "BackendSelectionError",
    "BackendSpec",
    "StackProbe",
    "backend_runtime",
    "backend_spec",
    "build_name",
    "known_backends",
    "mujoco_version",
    "select_backend",
    "selection_error",
    "validate_backend_options",
]
