"""Run construction face: spec -> live session.

``RunSpec`` / ``build_spec`` are data-only and import cheaply.  The live
construction modules (``_build`` / ``api``) are loaded lazily by their callers
so importing ``unigym.run`` for a spec does not drag in backends/adapters.
Sink declarations live in :mod:`unigym.runner.sinks`.
"""

from __future__ import annotations

from .spec import RunSpec, build_spec

__all__ = ["RunSpec", "build_spec"]
