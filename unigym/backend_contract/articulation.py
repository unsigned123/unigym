"""Neutral articulation descriptor ABC.

An articulation manager declares joint names, the default joint pose, limits and
declared-order name translations.  It never reads or writes physics, never
steps and never holds a tensor, device or engine object.  Native actuator
identity is backend-local, not part of the neutral descriptor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["BackendArticulation"]


class BackendArticulation(ABC):
    """Pure articulation descriptor and declared-order translator."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The articulation name."""

    @property
    @abstractmethod
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in declared asset order."""

    @property
    @abstractmethod
    def root_body(self) -> str | None:
        """The root body name, or ``None`` for a fixed root."""

    @property
    @abstractmethod
    def default_joint_positions(self) -> NDArray[np.float64]:
        """The default/reference joint positions ``(J,)`` in declared order.

        This is aligned with ``joint_names`` and matches MuJoCo ``qpos0``.  It
        is used for relative observations, standby targets and reset defaults;
        it is not a root pose and not necessarily the live initial state.
        """

    @property
    @abstractmethod
    def joint_limits(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        """The lower/upper joint limits ``(J,)`` each, or ``None``."""

    @abstractmethod
    def resolve_joint_indices(self, names: Sequence[str]) -> NDArray[np.int64]:
        """Return indices into ``joint_names`` for the requested joint names."""

    @abstractmethod
    def to_joint_vector(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        """Fill a declared-order ``(J,)`` vector from a name-to-value mapping."""

    @abstractmethod
    def from_joint_vector(self, vector: NDArray[np.float64]) -> dict[str, float]:
        """Return the name-to-value mapping for a declared-order ``(J,)`` vector."""
