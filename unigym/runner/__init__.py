"""Runner layer: the component runner and the caller-driven external driver.

The runner owns rollout control flow and the backend lifecycle.  Output is a
component concern; the runner layer exposes no sink surface.
See docs/contracts/runner_contract.md.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import ComponentStepResult, Runner

if TYPE_CHECKING:
    from .external import ExternalRunner
    from .sync import ComponentRunner


def __getattr__(name: str) -> type[ComponentRunner] | type[ExternalRunner]:
    """Resolve the concrete runner classes on first access (PEP 562).

    Keeping ``ComponentRunner`` and ``ExternalRunner`` lazy means importing a
    runner declaration does not execute ``runner.sync`` at package import time.
    """
    if name == "ComponentRunner":
        from .sync import ComponentRunner

        return ComponentRunner
    if name == "ExternalRunner":
        from .external import ExternalRunner

        return ExternalRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ComponentRunner",
    "ComponentStepResult",
    "ExternalRunner",
    "Runner",
]
