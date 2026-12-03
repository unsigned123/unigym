"""Read-only, boundary-scoped evaluation context for live runs.

Termination and watchers consume this context.  Termination builds one view
per callback and closes it after the callback; watchers retain one
vector-scoped view per tick until the next tick replaces it.  The public
surface is minimal and typed: :class:`EvalContext`, :class:`EnvView` and the
evaluation errors.  The N1 neutral surface has no runtime query, so
``EnvView.has_query`` is always false and ``EnvView.query`` raises
:class:`EvalQueryUnavailableError`.

See ``docs/contracts/evaluation_contract.md`` for lifetime, scope and
borrowed-value rules.
"""

from __future__ import annotations

from .context import (
    EnvView,
    EvalContext,
    EvalQueryUnavailableError,
    EvalViewError,
    EvalViewStaleError,
)
from .step import EnvStepContext

__all__ = [
    "EnvStepContext",
    "EnvView",
    "EvalContext",
    "EvalQueryUnavailableError",
    "EvalViewError",
    "EvalViewStaleError",
]
