"""Renderer stream capabilities: a pure camera-contract value."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["RendererCapabilities"]


@dataclass(frozen=True, slots=True)
class RendererCapabilities:
    """The streams one backend renderer can produce.

    ``backend`` is the renderer engine name (for example ``"mujoco"``).  The
    stream flags describe engine support, not whether a scene currently declares
    a camera: scene-level availability belongs to the backend capability set.
    """

    backend: str
    rgb: bool = False
    depth: bool = False

    def __post_init__(self) -> None:
        """Require a trimmed backend name and exact bool stream flags."""
        if (
            not isinstance(self.backend, str)
            or not self.backend
            or self.backend.strip() != self.backend
        ):
            raise ValueError(f"backend must be a non-empty trimmed str, got {self.backend!r}")
        if type(self.rgb) is not bool:
            raise ValueError(f"rgb must be bool, got {type(self.rgb).__name__}")
        if type(self.depth) is not bool:
            raise ValueError(f"depth must be bool, got {type(self.depth).__name__}")
