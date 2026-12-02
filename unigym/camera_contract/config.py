"""Neutral camera intrinsics and mount-local extrinsics.

``CameraConfig`` is the only authoring-side camera type.  It describes where a
camera is mounted and how it projects, without naming an engine, renderer or
backend.  This module is a pure leaf: it imports only the standard library and
never imports ``unigym.*``, an engine, a backend or the legacy camera stack.

The extrinsics are relative to the mount body's local frame.  A world camera
uses the world frame with ``body=None``; a body camera names a mount body.
Mount presence (world vs body) is enforced by the declaring container.  Body
membership, cross-owner mounts and global camera-name uniqueness need the
compiled body tree and are enforced by the builder, not here.

``quaternion_wxyz`` uses the repository's Isaac camera convention: forward is
``+X`` and up is ``+Z``.  The MuJoCo builder bridges it to the MuJoCo camera
convention (forward ``-Z``, up ``+Y``) with
:func:`unigym.core.quat.camera_isaac_to_mujoco`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = ["CAMERA_STREAMS", "CameraConfig", "CameraStream", "validate_cameras"]

CameraStream = Literal["rgb", "depth"]
CAMERA_STREAMS: tuple[CameraStream, ...] = ("rgb", "depth")

_QUATERNION_NORM_TOLERANCE = 1e-3


def _require_real(value: float, *, field: str) -> float:
    """Return ``value`` as a finite ``float`` or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return number


def _require_positive_int(value: int, *, field: str) -> int:
    """Return ``value`` as an ``int`` greater than zero or raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be a positive int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{field} must be > 0, got {value!r}")
    return value


def _require_vector(value: Sequence[float], *, field: str, length: int) -> tuple[float, ...]:
    """Return a finite ``length``-element float tuple or raise ``ValueError``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(
            f"{field} must be a sequence of {length} finite real numbers, "
            f"got {type(value).__name__}"
        )
    items = tuple(value)
    if len(items) != length:
        raise ValueError(f"{field} must contain {length} finite real numbers, got {len(items)}")
    return tuple(_require_real(item, field=f"{field}[{index}]") for index, item in enumerate(items))


def _require_unit_quaternion(value: Sequence[float]) -> tuple[float, float, float, float]:
    """Return a finite 4-vector whose norm is unit-ish or raise ``ValueError``."""
    items = _require_vector(value, field="quaternion_wxyz", length=4)
    x, y, z, w = items[0], items[1], items[2], items[3]
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if abs(norm - 1.0) > _QUATERNION_NORM_TOLERANCE:
        raise ValueError(
            "quaternion_wxyz must be a unit quaternion "
            f"(norm within {_QUATERNION_NORM_TOLERANCE!r} of 1), got norm {norm!r}"
        )
    return x, y, z, w


def _require_streams(value: Sequence[CameraStream]) -> tuple[CameraStream, ...]:
    """Return a non-empty, duplicate-free tuple of known streams."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(
            f"streams must be a sequence of {CAMERA_STREAMS!r}, " f"got {type(value).__name__}"
        )
    streams = tuple(value)
    if not streams:
        raise ValueError(f"streams must be non-empty, got {streams!r}")
    for stream in streams:
        if stream not in CAMERA_STREAMS:
            raise ValueError(f"streams entries must be one of {CAMERA_STREAMS!r}, got {stream!r}")
    if len(set(streams)) != len(streams):
        raise ValueError(f"streams must be duplicate-free, got {streams!r}")
    return streams


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Immutable camera intrinsics plus mount-local extrinsics."""

    name: str
    body: str | None
    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    width: int
    height: int
    hfov_deg: float
    near_clip: float = 0.1
    far_clip: float = 20.0
    streams: tuple[CameraStream, ...] = ("rgb",)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or self.name.strip() != self.name:
            raise ValueError(f"name must be a non-empty trimmed str, got {self.name!r}")
        if "/" in self.name:
            raise ValueError(f"name must not contain '/', got {self.name!r}")
        if self.body is not None:
            if not isinstance(self.body, str) or not self.body or self.body.strip() != self.body:
                raise ValueError(f"body must be None or a non-empty trimmed str, got {self.body!r}")

        position = _require_vector(self.position, field="position", length=3)
        quaternion_wxyz = _require_unit_quaternion(self.quaternion_wxyz)
        _require_positive_int(self.width, field="width")
        _require_positive_int(self.height, field="height")

        hfov_deg = _require_real(self.hfov_deg, field="hfov_deg")
        if not 0.0 < hfov_deg < 180.0:
            raise ValueError(f"hfov_deg must be in (0, 180), got {hfov_deg!r}")

        near_clip = _require_real(self.near_clip, field="near_clip")
        far_clip = _require_real(self.far_clip, field="far_clip")
        if near_clip <= 0.0:
            raise ValueError(f"near_clip must be > 0, got {near_clip!r}")
        if far_clip <= 0.0:
            raise ValueError(f"far_clip must be > 0, got {far_clip!r}")
        if near_clip >= far_clip:
            raise ValueError(
                f"near_clip must be < far_clip, got near_clip={near_clip!r} "
                f"far_clip={far_clip!r}"
            )

        streams = _require_streams(self.streams)

        object.__setattr__(self, "position", position)
        object.__setattr__(self, "quaternion_wxyz", quaternion_wxyz)
        object.__setattr__(self, "hfov_deg", hfov_deg)
        object.__setattr__(self, "near_clip", near_clip)
        object.__setattr__(self, "far_clip", far_clip)
        object.__setattr__(self, "streams", streams)


def validate_cameras(
    cameras: object,
    *,
    owner: str,
    world: bool,
) -> tuple[CameraConfig, ...]:
    """Validate one container's declared camera tuple and return it.

    The rule owned here is the collection shape plus world-vs-body mount
    presence: every entry must be a :class:`CameraConfig`, a world container
    (``world=True``) must use ``body=None``, and a body container
    (``world=False``) must name a body.  Body existence, cross-owner mounts
    and global name uniqueness need the compiled body tree and stay with the
    builder.
    """
    if not isinstance(cameras, tuple):
        raise ValueError(
            f"{owner}: cameras must be a tuple of CameraConfig, " f"got {type(cameras).__name__}"
        )
    validated: list[CameraConfig] = []
    for entry in cameras:
        if not isinstance(entry, CameraConfig):
            raise ValueError(
                f"{owner}: cameras entries must be CameraConfig, " f"got {type(entry).__name__}"
            )
        validated.append(entry)
    if world:
        for entry in validated:
            if entry.body is not None:
                raise ValueError(
                    f"{owner}: world camera {entry.name!r} must have body=None, "
                    f"got {entry.body!r}"
                )
    else:
        for entry in validated:
            if entry.body is None:
                raise ValueError(f"{owner}: body camera {entry.name!r} must name a body, got None")
    return tuple(validated)
