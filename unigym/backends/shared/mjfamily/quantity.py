"""MuJoCo-family quantity primitive.

The canonical full/asset joint order comes from ``art.joint_names`` with
addresses on ``art.jadr_art`` / ``art.jdr_art``.  The policy/body-control order
stays on ``jadr_pol`` / ``jdr_pol`` and is a tick-projection concern, not a
primitive concern.  The free-root base pose and world twist are read at the
compiled free-joint addresses; a fixed root cannot serve them.  Native model
sites are read from ``site_xpos`` / ``site_xmat``; body-composed sites are not
engine sites and stay outside this primitive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, overload

import numpy as np

from unigym.core import quat
from unigym.env.backends.quantity import (
    QuantitySpec,
    UnknownQuantityError,
    UnsupportedQuantityError,
)

__all__ = ["MjFamilyQuantity"]

_JOINT_LEAVES: dict[str, tuple[str, str, str]] = {
    "joint_position": ("jadr_art", "qpos", "rad"),
    "joint_velocity": ("jdr_art", "qvel", "rad/s"),
}

_BASE_LEAVES: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    "base/pose": ((7,), ("x", "y", "z", "qw", "qx", "qy", "qz")),
    "base/twist_w": ((6,), ("vx", "vy", "vz", "wx", "wy", "wz")),
}

_SITE_POSE_LEAF = "pose"
_SITE_POSE_ORDER = ("x", "y", "z", "qw", "qx", "qy", "qz")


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

    @property
    def site_xpos(self) -> np.ndarray:
        """Per-site world positions."""
        ...

    @property
    def site_xmat(self) -> np.ndarray:
        """Per-site world rotation matrices, row-major."""
        ...


class _MjSiteRow(Protocol):
    """One compiled model site row."""

    @property
    def id(self) -> int:
        """Native site id."""
        ...

    @property
    def name(self) -> str:
        """Native site name (empty when unnamed)."""
        ...


class _MjModel(Protocol):
    """The compiled model fields this primitive reads."""

    @property
    def nsite(self) -> int:
        """Declared site count."""
        ...

    # Resolve a site row by id or native name.
    @overload
    def site(self, index: int, /) -> _MjSiteRow: ...

    @overload
    def site(self, name: str, /) -> _MjSiteRow: ...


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

    @property
    def free_qpos_adr(self) -> int | None:
        """Free-root qpos address, or ``None`` for a fixed root."""
        ...

    @property
    def free_dof_adr(self) -> int | None:
        """Free-root dof address, or ``None`` for a fixed root."""
        ...


class _MjQuantityEnv(Protocol):
    """The live env face this primitive reads."""

    @property
    def mj_model(self) -> _MjModel:
        """The compiled model that owns the native site table."""
        ...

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

    def __init__(self, env: _MjQuantityEnv, *, datas: Sequence[_MjData] | None = None) -> None:
        """Bind the primitive to one env; *datas* optionally selects a state view."""
        self._env = env
        self._datas = env.mj_datas if datas is None else datas

    def quantities(self) -> Mapping[str, QuantitySpec]:
        """Return joint, free-root base and native site-pose quantities."""
        out: dict[str, QuantitySpec] = {}
        for name, art in self._env.articulations.items():
            for leaf in _JOINT_LEAVES:
                qid = f"articulation/{name}/{leaf}"
                out[qid] = self.describe(qid)
            if art.free_qpos_adr is not None:
                out[f"articulation/{name}/base/pose"] = self.describe(
                    f"articulation/{name}/base/pose"
                )
            if art.free_qpos_adr is not None and art.free_dof_adr is not None:
                out[f"articulation/{name}/base/twist_w"] = self.describe(
                    f"articulation/{name}/base/twist_w"
                )
        model = self._env.mj_model
        for index in range(int(model.nsite)):
            site_name = model.site(index).name
            if site_name:
                qid = f"site/{site_name}/{_SITE_POSE_LEAF}"
                out[qid] = self.describe(qid)
        return out

    def describe(self, qid: str) -> QuantitySpec:
        """Return the canonical contract of *qid*."""
        site_name = self._site_name(qid)
        if site_name is not None:
            self._site_id(qid, site_name)
            return QuantitySpec(
                qid=qid,
                shape=(7,),
                order=_SITE_POSE_ORDER,
                frame="world",
            )
        name, leaf = self._parse(qid)
        art = self._articulation(name)
        if leaf in _BASE_LEAVES:
            if art.free_qpos_adr is None:
                raise UnsupportedQuantityError(
                    f"{qid!r}: articulation {name!r} has no free_qpos_adr; "
                    f"a fixed root cannot serve base pose"
                )
            if leaf == "base/twist_w" and art.free_dof_adr is None:
                raise UnsupportedQuantityError(
                    f"{qid!r}: articulation {name!r} has no free_dof_adr; "
                    f"a fixed root cannot serve world twist"
                )
            shape, order = _BASE_LEAVES[leaf]
            return QuantitySpec(qid=qid, shape=shape, order=order, frame="world")
        return QuantitySpec(
            qid=qid,
            shape=(len(art.joint_names),),
            order=tuple(art.joint_names),
            frame="joint",
            unit=_JOINT_LEAVES[leaf][2],
        )

    def read(self, qid: str, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Read one quantity; the result is a detached ``(N, ...)`` array."""
        site_name = self._site_name(qid)
        if site_name is not None:
            site_id = self._site_id(qid, site_name)
            return self._read_site(site_id, self._env_ids(env_ids))
        name, leaf = self._parse(qid)
        art = self._articulation(name)
        ids = self._env_ids(env_ids)
        if leaf in _BASE_LEAVES:
            return self._read_base(qid, name, art, leaf, ids)
        address_attr, field, _ = _JOINT_LEAVES[leaf]
        addresses = art.jadr_art if address_attr == "jadr_art" else art.jdr_art
        if addresses is None:
            raise UnsupportedQuantityError(
                f"{qid!r}: articulation {name!r} has no {address_attr!r} table"
            )
        columns = np.asarray(addresses, dtype=np.int64)
        rows = [self._row(self._datas[index], field, columns) for index in ids]
        if not rows:
            return np.empty((0, columns.size), dtype=np.float64)
        return np.stack(rows, axis=0)

    def _read_base(
        self,
        qid: str,
        name: str,
        art: _Articulation,
        leaf: str,
        ids: list[int],
    ) -> np.ndarray:
        """Read a free-root base leaf, or fail when the root is fixed."""
        qpos_adr = art.free_qpos_adr
        dof_adr = art.free_dof_adr
        if qpos_adr is None:
            raise UnsupportedQuantityError(
                f"{qid!r}: articulation {name!r} has no free_qpos_adr; "
                f"a fixed root cannot serve base pose"
            )
        if leaf == "base/twist_w" and dof_adr is None:
            raise UnsupportedQuantityError(
                f"{qid!r}: articulation {name!r} has no free_dof_adr; "
                f"a fixed root cannot serve world twist"
            )
        width = _BASE_LEAVES[leaf][0][0]
        rows = [
            self._base_row(
                self._datas[index],
                leaf,
                int(qpos_adr),
                None if dof_adr is None else int(dof_adr),
            )
            for index in ids
        ]
        if not rows:
            return np.empty((0, width), dtype=np.float64)
        return np.stack(rows, axis=0)

    @staticmethod
    def _base_row(data: _MjData, leaf: str, qpos_adr: int, dof_adr: int | None) -> np.ndarray:
        """Read one env's base pose or world twist as a detached float64 row."""
        if leaf == "base/pose":
            return np.asarray(data.qpos[qpos_adr : qpos_adr + 7], dtype=np.float64).copy()
        if dof_adr is None:
            raise UnsupportedQuantityError("base/twist_w requires free_dof_adr")
        quat_w = np.asarray(data.qpos[qpos_adr + 3 : qpos_adr + 7], dtype=np.float64)
        linear = np.asarray(data.qvel[dof_adr : dof_adr + 3], dtype=np.float64)
        # MuJoCo free-joint angular qvel is BODY-frame; world = R @ local.
        angular = quat.to_rotmat(quat_w) @ np.asarray(
            data.qvel[dof_adr + 3 : dof_adr + 6], dtype=np.float64
        )
        return np.concatenate((linear, np.asarray(angular, dtype=np.float64)))

    def _read_site(self, site_id: int, ids: list[int]) -> np.ndarray:
        """Read one native site's world pose for the selected env rows."""
        rows = [self._site_row(self._datas[index], site_id) for index in ids]
        if not rows:
            return np.empty((0, 7), dtype=np.float64)
        return np.stack(rows, axis=0)

    @staticmethod
    def _site_row(data: _MjData, site_id: int) -> np.ndarray:
        """Read one env's native site pose as detached float64 ``[pos, wxyz]``."""
        import mujoco

        pos = np.asarray(data.site_xpos[site_id], dtype=np.float64)
        matrix = np.ascontiguousarray(data.site_xmat[site_id], dtype=np.float64)
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, matrix)
        return np.concatenate((pos, quat))

    def read_site(self, site_id: int, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Read one native site pose by compiled id."""
        site_id = int(site_id)
        limit = int(self._env.mj_model.nsite)
        if site_id < 0 or site_id >= limit:
            raise UnknownQuantityError(f"site id {site_id} outside [0, {limit})")
        return self._read_site(site_id, self._env_ids(env_ids))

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
        """Split a joint or base qid, or fail with the legal forms."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "articulation" and parts[2] in _JOINT_LEAVES:
            return parts[1], parts[2]
        base_leaf = f"{parts[2]}/{parts[3]}" if len(parts) == 4 else ""
        if parts[0] == "articulation" and base_leaf in _BASE_LEAVES:
            return parts[1], base_leaf
        legal = " | ".join(sorted((*_JOINT_LEAVES, *_BASE_LEAVES)))
        raise UnknownQuantityError(
            f"unknown quantity {qid!r}; expected articulation/<name>/<{legal}> "
            f"or site/<name>/pose"
        )

    @staticmethod
    def _site_name(qid: str) -> str | None:
        """Return the native site name from a ``site/<name>/pose`` qid, if any."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "site" and parts[2] == _SITE_POSE_LEAF:
            return parts[1]
        return None

    def _site_id(self, qid: str, name: str) -> int:
        """Resolve one native model site by name, or fail with the available names."""
        model = self._env.mj_model
        rows = (model.site(index) for index in range(int(model.nsite)))
        available = [row.name for row in rows if row.name]
        if not name or name not in available:
            raise UnknownQuantityError(
                f"{qid!r}: unknown site {name!r}; available: {sorted(available)}"
            )
        return int(model.site(name).id)

    def _articulation(self, name: str) -> _Articulation:
        """Resolve one declared articulation or fail with the available names."""
        art = self._env.articulations.get(name)
        if art is None:
            raise UnknownQuantityError(
                f"unknown articulation {name!r}; " f"available: {sorted(self._env.articulations)}"
            )
        return art

    def _env_ids(self, env_ids: Sequence[int] | None) -> list[int]:
        """Validate and normalize the env selection over the bound state view."""
        limit = len(self._datas)
        if env_ids is None:
            return list(range(limit))
        ids = [int(value) for value in env_ids]
        for value in ids:
            if value < 0 or value >= limit:
                raise UnknownQuantityError(f"env id {value} outside [0, {limit})")
        return ids
