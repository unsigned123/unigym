"""Sinks: consumers of the SyncRunner callback stream.

These exports are the core collect/fan-out composition helpers.  A custom
sink selected through ``sinks:`` is built by its own factory, not re-exported
here.  The concrete classes are resolved lazily (PEP 562) so importing this
package, or a declaration module under it, does not execute the torch-backed
collect sink.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .collect import CollectSink
    from .fanout import FanOutSink

__all__ = ["CollectSink", "FanOutSink"]


def __getattr__(name: str) -> type[CollectSink] | type[FanOutSink]:
    if name == "CollectSink":
        from .collect import CollectSink

        return CollectSink
    if name == "FanOutSink":
        from .fanout import FanOutSink

        return FanOutSink
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
