"""Neutral prop descriptor ABC and frozen description record.

A prop manager declares kind, free/anchored fact and body/joint/actuator names.
It never reads or writes physics, never spawns at runtime and never steps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

__all__ = ["BackendProp", "PropDescription", "PropKind"]

PropKind = Literal["rigid", "sphere", "articulation", "free_articulation", "usd"]


@dataclass(frozen=True, slots=True)
class PropDescription:
    """Frozen, JSON-serializable prop descriptor with no engine handle."""

    name: str
    kind: PropKind
    is_free: bool
    body_names: tuple[str, ...]
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]


class BackendProp(ABC):
    """Pure prop descriptor and frozen description source."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The prop name."""

    @property
    @abstractmethod
    def kind(self) -> PropKind:
        """The neutral prop kind."""

    @property
    @abstractmethod
    def is_free(self) -> bool:
        """Whether the prop has a free root joint."""

    @property
    @abstractmethod
    def body_names(self) -> tuple[str, ...]:
        """Body names in declared order."""

    @property
    @abstractmethod
    def joint_names(self) -> tuple[str, ...]:
        """Joint names in declared order; empty for rigid and sphere props."""

    @property
    @abstractmethod
    def actuator_names(self) -> tuple[str, ...]:
        """Actuator names in declared order."""

    @abstractmethod
    def describe(self) -> PropDescription:
        """Return the frozen neutral prop description."""
