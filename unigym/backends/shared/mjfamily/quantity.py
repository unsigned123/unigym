"""MuJoCo-family quantity primitive.

The canonical full/asset joint order comes from ``art.joint_names`` with
addresses on ``art.jadr_art`` / ``art.jdr_art``.  The policy/body-control order
stays on ``jadr_pol`` / ``jdr_pol`` and is a tick-projection concern, not a
primitive concern.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from unigym.env.backends.quantity import (
    QuantitySpec,
    UnknownQuantityError,
    UnsupportedQuantityError,
)

__all__ = ["MjFamilyQuantity"]

_LEAVES: dict[str, tuple[str, str, str]] = {
    "joint_position": ("jadr_art", "qpos", "rad"),
    "joint_velocity": ("jdr_art", "qvel", "rad/s"),
}


class _MjData(Protocol):
    """The MjData fields this primitive reads."""

    @property
    def qpos(self) -> np.ndarray:
        """Generalized positions."""
        ...

    @property
    def qvel(self) -> np.ndarray:
        """Generalized velocities."""
        ...


class _Articulation(Protocol):
    """The articulation-runtime fields this primitive reads."""

    @property
    def joint_names(self) -> Sequence[str]:
        """Canonical full/asset joint order."""
        ...

    @property
    def jadr_art(self) -> np.ndarray | None:
        """Full-order qpos addresses, or ``None`` when uncompiled."""
        ...

    @property
    def jdr_art(self) -> np.ndarray | None:
        """Full-order dof addresses, or ``None`` when uncompiled."""
        ...


class _MjQuantityEnv(Protocol):
    """The live env face this primitive reads."""

    @property
    def mj_datas(self) -> Sequence[_MjData]:
        """Per-env engine state."""
        ...

    @property
    def num_envs(self) -> int:
        """Declared env count."""
        ...

    @property
    def articulations(self) -> Mapping[str, _Articulation]:
        """Declared articulation runtimes by name."""
        ...


class MjFamilyQuantity:
    """Canonical quantity reads over the MuJoCo-family env state."""

    def __init__(self, env: _MjQuantityEnv) -> None:
        """Bind the primitive to one live MuJoCo-family env."""
        self._env = env

    def quantities(self) -> Mapping[str, QuantitySpec]:
        """Return the concrete joint quantities of every articulation."""
        out: dict[str, QuantitySpec] = {}
        for name in self._env.articulations:
            for leaf in _LEAVES:
                qid = f"articulation/{name}/{leaf}"
                out[qid] = self.describe(qid)
        return out

    def describe(self, qid: str) -> QuantitySpec:
        """Return the canonical contract of *qid*."""
        name, leaf = self._parse(qid)
        art = self._articulation(name)
        return QuantitySpec(
            qid=qid,
            shape=(len(art.joint_names),),
            order=tuple(art.joint_names),
            frame="joint",
            unit=_LEAVES[leaf][2],
        )

    def read(self, qid: str, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Read one quantity; the result is a detached ``(N, ...)`` array."""
        name, leaf = self._parse(qid)
        art = self._articulation(name)
        address_attr, field, _ = _LEAVES[leaf]
        addresses = art.jadr_art if address_attr == "jadr_art" else art.jdr_art
        if addresses is None:
            raise UnsupportedQuantityError(
                f"{qid!r}: articulation {name!r} has no {address_attr!r} table"
            )
        columns = np.asarray(addresses, dtype=np.int64)
        ids = self._env_ids(env_ids)
        rows = [self._row(self._env.mj_datas[index], field, columns) for index in ids]
        if not rows:
            return np.empty((0, columns.size), dtype=np.float64)
        return np.stack(rows, axis=0)

    def read_many(
        self, qids: Sequence[str], env_ids: Sequence[int] | None = None
    ) -> dict[str, np.ndarray]:
        """Read several quantities; the caller keeps them on one engine pass."""
        return {qid: self.read(qid, env_ids) for qid in qids}

    @staticmethod
    def _row(data: _MjData, field: str, columns: np.ndarray) -> np.ndarray:
        """Read one env row as a detached float64 copy."""
        source = data.qpos if field == "qpos" else data.qvel
        return np.asarray(source[columns], dtype=np.float64).copy()

    def _parse(self, qid: str) -> tuple[str, str]:
        """Split ``articulation/<name>/<leaf>`` or fail with the legal forms."""
        parts = qid.split("/")
        if len(parts) != 3 or parts[0] != "articulation" or parts[2] not in _LEAVES:
            legal = " | ".join(sorted(_LEAVES))
            raise UnknownQuantityError(
                f"unknown quantity {qid!r}; expected articulation/<name>/<{legal}>"
            )
        return parts[1], parts[2]

    def _articulation(self, name: str) -> _Articulation:
        """Resolve one declared articulation or fail with the available names."""
        art = self._env.articulations.get(name)
        if art is None:
            raise UnknownQuantityError(
                f"unknown articulation {name!r}; " f"available: {sorted(self._env.articulations)}"
            )
        return art

    def _env_ids(self, env_ids: Sequence[int] | None) -> list[int]:
        """Validate and normalize the env selection."""
        if env_ids is None:
            return list(range(int(self._env.num_envs)))
        ids = [int(value) for value in env_ids]
        for value in ids:
            if value < 0 or value >= int(self._env.num_envs):
                raise UnknownQuantityError(f"env id {value} outside [0, {int(self._env.num_envs)})")
        return ids
