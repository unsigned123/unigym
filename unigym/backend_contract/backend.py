"""The neutral ``Backend`` ABC: the only engine-access surface in the contract.

A backend owns exactly ``read``, ``write``, ``step``, ``on_reset`` and ``close``.
It exposes immutable capabilities/settings and pure scene/articulation/prop
descriptors.  It never owns observations, queries, policy timing, episode
bookkeeping or reset selection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from unigym.backend_contract.articulation import BackendArticulation
from unigym.backend_contract.capabilities import BackendCapabilities
from unigym.backend_contract.props import BackendProp
from unigym.backend_contract.read import ReadRequest, ReadResult
from unigym.backend_contract.scene import BackendScene
from unigym.backend_contract.settings import BackendSettings, EnvIds
from unigym.backend_contract.write import WriteReceipt, WriteRequest

__all__ = ["Backend"]


class Backend(ABC):
    """Engine owner: pure read/write/step/on_reset/close plus descriptors."""

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """The backend's immutable capability flags."""

    @property
    @abstractmethod
    def settings(self) -> BackendSettings:
        """The backend's immutable identity, env shape and physics step."""

    @property
    @abstractmethod
    def scene(self) -> BackendScene:
        """The pure scene inventory."""

    @property
    @abstractmethod
    def articulations(self) -> Mapping[str, BackendArticulation]:
        """Articulation descriptors keyed by ``BackendArticulation.name``."""

    @property
    @abstractmethod
    def props(self) -> Mapping[str, BackendProp]:
        """Prop descriptors keyed by ``BackendProp.name``; empty iff unsupported."""

    @abstractmethod
    def read(self, request: ReadRequest) -> ReadResult:
        """Read a neutral quantity without changing the simulation trajectory."""

    @abstractmethod
    def write(self, request: WriteRequest) -> WriteReceipt:
        """Apply one neutral write to engine buffers and return its receipt."""

    @abstractmethod
    def step(self, steps: int = 1) -> None:
        """Advance every env by ``steps`` engine substeps of ``physics_dt``."""

    @abstractmethod
    def on_reset(self, env_ids: EnvIds) -> None:
        """Clear engine transients and recompute derived state for ``env_ids``."""

    @abstractmethod
    def close(self) -> None:
        """Release engine resources; idempotent."""

    def __enter__(self) -> Backend:
        """Return the backend for use in a ``with`` statement."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the backend when a ``with`` block exits."""
        self.close()
