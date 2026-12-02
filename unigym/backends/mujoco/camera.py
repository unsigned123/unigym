"""MuJoCo camera descriptors, opaque render target and cached renderer."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import BackendInvariantError, CameraFrame
from unigym.camera_contract import CAMERA_STREAMS, CameraStream, RendererCapabilities

__all__ = [
    "MujocoCameraDescriptor",
    "MujocoRenderTarget",
    "RenderTarget",
    "Renderer",
]

_CameraOwner = Literal["world", "articulation", "prop"]
_CAMERA_OWNERS: tuple[_CameraOwner, ...] = ("world", "articulation", "prop")


def _require_int(value: int, *, field: str) -> int:
    """Return an exact non-negative int or raise ``BackendInvariantError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BackendInvariantError(f"{field} must be an int >= 0, got {value!r}")
    return value


def _require_positive_int(value: int, *, field: str) -> int:
    """Return an exact positive int or raise ``BackendInvariantError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BackendInvariantError(f"{field} must be a positive int, got {value!r}")
    return value


def _require_finite(value: float, *, field: str) -> float:
    """Return a finite float or raise ``BackendInvariantError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BackendInvariantError(f"{field} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise BackendInvariantError(f"{field} must be finite, got {value!r}")
    return number


def _require_optional_name(value: str | None, *, field: str) -> str | None:
    """Return ``None`` or a non-empty trimmed string."""
    if value is None:
        return None
    if not isinstance(value, str) or not value or value.strip() != value:
        raise BackendInvariantError(f"{field} must be a non-empty trimmed str, got {value!r}")
    return value


class RenderTarget(ABC):
    """Opaque backend render source; never stored by a renderer."""


@dataclass(frozen=True, slots=True)
class MujocoRenderTarget(RenderTarget):
    """One env's compiled model and live data, borrowed for one render."""

    model: mujoco.MjModel
    data: mujoco.MjData


@dataclass(frozen=True, slots=True)
class MujocoCameraDescriptor:
    """Compiled, backend-local facts for one declared camera."""

    name: str
    camera_id: int
    owner: _CameraOwner
    owner_name: str | None
    mount_body: str | None
    width: int
    height: int
    hfov_deg: float
    near_clip: float
    far_clip: float
    streams: tuple[CameraStream, ...]

    def __post_init__(self) -> None:
        """Validate the compiled camera descriptor's own invariants."""
        if (
            not isinstance(self.name, str)
            or not self.name
            or self.name.strip() != self.name
            or "/" in self.name
        ):
            raise BackendInvariantError(
                f"camera descriptor name must be a non-empty trimmed str without '/', "
                f"got {self.name!r}"
            )
        _require_int(self.camera_id, field="camera descriptor camera_id")
        _require_positive_int(self.width, field="camera descriptor width")
        _require_positive_int(self.height, field="camera descriptor height")

        hfov_deg = _require_finite(self.hfov_deg, field="camera descriptor hfov_deg")
        if not 0.0 < hfov_deg < 180.0:
            raise BackendInvariantError(
                f"camera descriptor hfov_deg must be in (0, 180), got {hfov_deg!r}"
            )
        near_clip = _require_finite(self.near_clip, field="camera descriptor near_clip")
        far_clip = _require_finite(self.far_clip, field="camera descriptor far_clip")
        if near_clip <= 0.0 or far_clip <= 0.0 or near_clip >= far_clip:
            raise BackendInvariantError(
                "camera descriptor clip planes require 0 < near_clip < far_clip, "
                f"got near_clip={near_clip!r} far_clip={far_clip!r}"
            )

        if not isinstance(self.streams, tuple) or not self.streams:
            raise BackendInvariantError(
                f"camera descriptor streams must be a non-empty tuple, got {self.streams!r}"
            )
        seen: set[CameraStream] = set()
        for stream in self.streams:
            if stream not in CAMERA_STREAMS:
                raise BackendInvariantError(
                    f"camera descriptor streams entries must be one of {CAMERA_STREAMS!r}, "
                    f"got {stream!r}"
                )
            if stream in seen:
                raise BackendInvariantError(
                    f"camera descriptor streams must be duplicate-free, got {self.streams!r}"
                )
            seen.add(stream)
        if "rgb" not in self.streams:
            raise BackendInvariantError(
                f"camera descriptor streams must contain 'rgb', got {self.streams!r}"
            )

        if self.owner not in _CAMERA_OWNERS:
            raise BackendInvariantError(
                f"camera descriptor owner must be one of {_CAMERA_OWNERS!r}, got {self.owner!r}"
            )
        if self.owner == "world":
            if self.owner_name is not None or self.mount_body is not None:
                raise BackendInvariantError(
                    "a world camera descriptor must have owner_name=None and mount_body=None, "
                    f"got owner_name={self.owner_name!r} mount_body={self.mount_body!r}"
                )
        else:
            _require_optional_name(self.owner_name, field="camera descriptor owner_name")
            _require_optional_name(self.mount_body, field="camera descriptor mount_body")
            if self.owner_name is None or self.mount_body is None:
                raise BackendInvariantError(
                    "a body camera descriptor requires owner_name and mount_body, "
                    f"got owner_name={self.owner_name!r} mount_body={self.mount_body!r}"
                )


class Renderer(ABC):
    """Backend-local renderer contract; GL owner, never a scene or data owner."""

    @property
    @abstractmethod
    def backend(self) -> str:
        """The renderer backend name, e.g. ``"mujoco"``."""

    @property
    @abstractmethod
    def capabilities(self) -> RendererCapabilities:
        """The streams this renderer can produce."""

    @abstractmethod
    def render(
        self,
        target: RenderTarget,
        camera: int,
        *,
        width: int,
        height: int,
        streams: tuple[CameraStream, ...],
    ) -> CameraFrame:
        """Render one frame for one compiled camera id, with N=1 arrays."""

    @abstractmethod
    def close(self) -> None:
        """Release the GL context and buffers; idempotent."""


class _MujocoRenderer(Renderer):
    """Private ``mujoco.Renderer`` owner with a neutral render-data copy."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        camera_name: str,
        width: int,
        height: int,
    ) -> None:
        """Create the GL renderer or raise a teaching ``BackendInvariantError``."""
        self._model = model
        self._camera_name = camera_name
        self._width = width
        self._height = height
        self._renderer: mujoco.Renderer | None = None
        self._render_data: mujoco.MjData | None = None
        try:
            self._renderer = mujoco.Renderer(model, width=width, height=height)
        except Exception as exc:
            raise BackendInvariantError(
                f"backend 'mujoco' camera renderer {camera_name!r} could not create a GL "
                f"context: {exc}; production uses MUJOCO_GL=egl "
                "(set it before importing mujoco)"
            ) from exc

    @property
    def backend(self) -> str:
        """The renderer backend name."""
        return "mujoco"

    @property
    def capabilities(self) -> RendererCapabilities:
        """The streams this MuJoCo renderer can produce."""
        return RendererCapabilities(backend="mujoco", rgb=True, depth=True)

    def render(
        self,
        target: RenderTarget,
        camera: int,
        *,
        width: int,
        height: int,
        streams: tuple[CameraStream, ...],
    ) -> CameraFrame:
        """Return single-env ``rgb=(1,H,W,3)`` and optional ``depth=(1,H,W)``."""
        checked = self._require_target(target)
        if width != self._width or height != self._height:
            raise BackendInvariantError(
                f"camera renderer {self._camera_name!r} was created for "
                f"{self._width}x{self._height}, got a {width}x{height} request"
            )
        if "rgb" not in streams:
            raise BackendInvariantError(
                f"camera renderer {self._camera_name!r} requires an 'rgb' stream, "
                f"got {streams!r}"
            )
        data = self._render_data_for(checked)
        rgb = self._rgb(data, camera)
        depth = self._depth(data, camera) if "depth" in streams else None
        return CameraFrame(rgb=rgb, depth=depth)

    def close(self) -> None:
        """Close and forget ``mujoco.Renderer``; safe to call repeatedly."""
        renderer = self._renderer
        self._renderer = None
        self._render_data = None
        if renderer is not None:
            renderer.close()

    def _require_target(self, target: RenderTarget) -> MujocoRenderTarget:
        """Return the borrowed MuJoCo target or reject a foreign one."""
        if not isinstance(target, MujocoRenderTarget):
            raise BackendInvariantError(
                f"camera renderer {self._camera_name!r} requires a MujocoRenderTarget, "
                f"got {type(target).__name__}"
            )
        if target.model is not self._model:
            raise BackendInvariantError(
                f"camera renderer {self._camera_name!r} received a target from a "
                "different compiled model"
            )
        return target

    def _render_data_for(self, target: MujocoRenderTarget) -> mujoco.MjData:
        """Copy the live env data into the private neutral render buffer."""
        data = self._render_data
        if data is None:
            data = mujoco.MjData(self._model)
            self._render_data = data
        mujoco.mj_copyData(data, self._model, target.data)
        mujoco.mj_forward(self._model, data)
        return data

    def _require_renderer(self) -> mujoco.Renderer:
        """Return the live renderer or fail after ``close``."""
        renderer = self._renderer
        if renderer is None:
            raise BackendInvariantError(f"camera renderer {self._camera_name!r} is closed")
        return renderer

    def _update_scene(self, data: mujoco.MjData, camera: int) -> None:
        """Point the render camera at the private render data."""
        self._require_renderer().update_scene(data, camera=camera)

    def _rgb(self, data: mujoco.MjData, camera: int) -> NDArray[np.uint8]:
        """Render and copy one owned ``(1,H,W,3)`` uint8 RGB block."""
        renderer = self._require_renderer()
        renderer.disable_depth_rendering()
        self._update_scene(data, camera)
        block = np.asarray(renderer.render(), dtype=np.uint8).copy()
        expected = (self._height, self._width, 3)
        if block.shape != expected:
            raise BackendInvariantError(
                f"camera renderer {self._camera_name!r} returned RGB shape {block.shape!r}, "
                f"expected {expected!r}"
            )
        return block.reshape(1, self._height, self._width, 3)

    def _depth(self, data: mujoco.MjData, camera: int) -> NDArray[np.float64]:
        """Render and copy one owned ``(1,H,W)`` float64 metric-depth block."""
        renderer = self._require_renderer()
        renderer.enable_depth_rendering()
        try:
            self._update_scene(data, camera)
            block = np.asarray(renderer.render(), dtype=np.float64).copy()
        finally:
            renderer.disable_depth_rendering()
        expected = (self._height, self._width)
        if block.shape != expected:
            raise BackendInvariantError(
                f"camera renderer {self._camera_name!r} returned depth shape {block.shape!r}, "
                f"expected {expected!r}"
            )
        return block.reshape(1, self._height, self._width)
