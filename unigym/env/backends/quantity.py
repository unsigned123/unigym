"""Backend quantity-read primitive: the one state-read surface.

A backend publishes what it can read as canonical quantities.  The tick
projection (observations) and the live projection (``query``) are policies
over this surface; they never read engine state themselves.  The primitive is
semantically normalized (canonical order / frame per qid) but carrier-native
(numpy for the MuJoCo family, torch for IsaacLab).

Quantity ids follow ``kind/entity[/subentity]/attribute``, for example
``articulation/g1/joint_position`` or ``articulation/g1/base/pose``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

__all__ = [
    "QuantityBackend",
    "QuantityError",
    "QuantitySpec",
    "UnknownQuantityError",
    "UnsupportedQuantityError",
]

_Native = TypeVar("_Native")


class QuantityError(ValueError):
    """A quantity request cannot be honoured."""


class UnknownQuantityError(QuantityError):
    """The quantity id is not a registered quantity pattern."""


class UnsupportedQuantityError(QuantityError):
    """The backend knows the quantity but cannot serve it."""


@dataclass(frozen=True)
class QuantitySpec:
    """Canonical contract of one quantity.

    Attributes:
        qid: canonical quantity id, e.g. ``articulation/g1/joint_position``.
        shape: per-env shape; the leading env axis is added by ``read``.
        order: named axis labels in canonical order, or ``None``.
        frame: semantic frame hint (``world``, ``base``, ``joint``, ...).
        unit: SI unit hint or ``None``.
        native_dtype: backend-native dtype name (``float64``, ``float32``, ...).
        carrier: native carrier name (``numpy``, ``torch``, ...).
    """

    qid: str
    shape: tuple[int, ...]
    order: tuple[str, ...] | None = None
    frame: str | None = None
    unit: str | None = None
    native_dtype: str = "float64"
    carrier: str = "numpy"


@runtime_checkable
class QuantityBackend(Protocol[_Native]):
    """The state-read primitive every backend implements."""

    def quantities(self) -> Mapping[str, QuantitySpec]:
        """Return every concrete quantity id this backend can serve."""
        ...

    def describe(self, qid: str) -> QuantitySpec:
        """Return the canonical contract of *qid*."""
        ...

    def read(self, qid: str, env_ids: Sequence[int] | None = None) -> _Native:
        """Read *qid*; ``None`` selects every env.

        The returned value has a leading env axis (one row per selected env)
        and is a detached value, never a live engine view.
        """
        ...

    def read_many(
        self, qids: Sequence[str], env_ids: Sequence[int] | None = None
    ) -> dict[str, _Native]:
        """Read several quantities in one call."""
        ...
