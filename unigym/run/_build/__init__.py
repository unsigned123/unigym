"""Private composition package for the run build path.

``run.api`` keeps the public facade and imports :func:`build_live` lazily;
every backend/runner/tooling dependency lives behind this package.  The two
exports are resolved on first attribute access (PEP 562) so importing a
submodule such as ``unigym.run._build.spec_inputs`` does not pull the
composition engine (and its engine imports) into the spec path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from unigym.run.spec import RunSpec

    from .meta import build_live, build_run

__all__ = ["build_live", "build_run"]


def __getattr__(name: str) -> Callable[[RunSpec], object]:
    if name in {"build_live", "build_run"}:
        from . import meta

        return getattr(meta, name)
    raise AttributeError(name)
