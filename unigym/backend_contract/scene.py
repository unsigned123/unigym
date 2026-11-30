"""Neutral scene inventory ABC and frozen descriptor records.

``BackendScene`` describes names, ownership and a frozen inventory.  It never
reads or writes physics, never steps and holds no engine handle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

__all__ = ["BackendScene", "SceneDescription", "SceneEntity"]


@dataclass(frozen=True, slots=True)
class SceneEntity:
    """One named member of the scene inventory."""

    name: str
    kind: Literal[
        "articulation",
        "prop",
        "body",
        "site",
        "geom",
        "camera",
        "contact_group",
    ]
    owner: str | None = None


@dataclass(frozen=True, slots=True)
class SceneDescription:
    """Frozen neutral inventory returned by ``BackendScene.describes``."""

    name: str
    entities: tuple[SceneEntity, ...]


class BackendScene(ABC):
    """Pure scene inventory: names, ownership and frozen description."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The canonical scene name."""

    @property
    @abstractmethod
    def num_envs(self) -> int:
        """The fixed number of environments in the scene."""

    @abstractmethod
    def articulations(self) -> tuple[str, ...]:
        """Declared articulation names in declaration order."""

    @abstractmethod
    def props(self) -> tuple[str, ...]:
        """Declared prop names in declaration order."""

    @abstractmethod
    def bodies(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Body names for one owner, or every body when no owner is given."""

    @abstractmethod
    def sites(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Site names for one owner, or every site when no owner is given."""

    @abstractmethod
    def geoms(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Geometry names for one owner, or every geometry when none is given."""

    @abstractmethod
    def cameras(self) -> tuple[str, ...]:
        """Declared camera names in declaration order."""

    @abstractmethod
    def contact_groups(self) -> tuple[str, ...]:
        """Declared contact group names in declaration order."""

    @abstractmethod
    def describes(self) -> SceneDescription:
        """Return a frozen neutral inventory of the scene."""
