"""MuJoCo-family quantity primitive.

The canonical full/asset joint order comes from ``art.joint_names`` with
addresses on ``art.jadr_art`` / ``art.jdr_art``.  The policy/body-control order
stays on ``jadr_pol`` / ``jdr_pol`` and is a tick-projection concern, not a
primitive concern.  The free-root base pose and world twist are read at the
compiled free-joint addresses; a fixed root cannot serve them.  Native model
sites are read from ``site_xpos`` / ``site_xmat``; body-composed sites are not
engine sites and stay outside this primitive.  Native model bodies are read from
``xpos`` / ``xquat`` by compiled body name.  Body and subtree centers of mass
read ``xipos`` / ``subtree_com`` for position and the COM Jacobian ``@ qvel``
for linear velocity.  Free rigid props own a compiled free joint, so their
world pose/twist read at the prop backend's free addresses.  Applied joint
torque reads ``qfrc_actuator`` in full/asset order.  Actuator channels read the
compiled ``MjData`` ctrl/force/length/velocity arrays by native actuator name,
or by compiled id for an unnamed actuator.  Jacobian reads dispatch one neutral
``JacobianTarget`` to the compiled ``mj_jac*`` calls.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, overload

import numpy as np

if TYPE_CHECKING:
    import mujoco

    from unigym.contacts.manager import ContactManager
    from unigym.model import ModelSet

from unigym.contacts.points import ContactPoints, resolve_group, resolve_scene_names
from unigym.core import quat
from unigym.env.backends.quantity import (
    QuantitySpec,
    UnknownQuantityError,
    UnsupportedQuantityError,
)
from unigym.query.base import CONTACT_SCAN_GROUP
from unigym.query.errors import QueryCapabilityError, QueryReferenceError, QueryShapeError

__all__ = ["AabbGeom", "JacobianTarget", "MjFamilyQuantity"]

# MuJoCo's ``mjJAC_AUTO`` stores a sparse efc_J at or above this DOF count.
_AUTO_SPARSE_NV = 60

_JOINT_LEAVES: dict[str, tuple[str, str, str]] = {
    "joint_position": ("jadr_art", "qpos", "rad"),
    "joint_velocity": ("jdr_art", "qvel", "rad/s"),
    "joint_torque": ("jdr_art", "qfrc_actuator", "N·m"),
}

_BASE_LEAVES: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    "base/pose": ((7,), ("x", "y", "z", "qw", "qx", "qy", "qz")),
    "base/twist_w": ((6,), ("vx", "vy", "vz", "wx", "wy", "wz")),
}

_OBJECT_LEAVES: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    "pose": ((7,), ("x", "y", "z", "qw", "qx", "qy", "qz")),
    "twist_w": ((6,), ("vx", "vy", "vz", "wx", "wy", "wz")),
}

_COM_LEAF = "com"
_COM_ORDER = ("x", "y", "z", "vx", "vy", "vz")

_SITE_POSE_LEAF = "pose"
_SITE_POSE_ORDER = ("x", "y", "z", "qw", "qx", "qy", "qz")

_BODY_POSE_LEAF = "pose"
_BODY_POSE_ORDER = ("x", "y", "z", "qw", "qx", "qy", "qz")

_ACTUATOR_LEAVES: dict[str, str] = {
    "ctrl": "ctrl",
    "force": "actuator_force",
    "length": "actuator_length",
    "velocity": "actuator_velocity",
}

JacobianKind = Literal["body", "site", "com_body", "com_subtree", "point"]

_JACOBIAN_KINDS = frozenset({"body", "site", "com_body", "com_subtree", "point"})


@dataclass(frozen=True, eq=False)
class JacobianTarget:
    """One compiled Jacobian target resolved by the caller.

    ``native_id`` is a compiled body id for ``body``/``com_body``/
    ``com_subtree``/``point`` and a compiled site id for ``site``.  ``point`` is
    a world point in ``(3,)`` float64 order and is set only for
    ``kind="point"``.
    """

    kind: JacobianKind
    native_id: int
    point: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Reject an unknown kind, a bad id, and a misplaced or malformed point."""
        if self.kind not in _JACOBIAN_KINDS:
            raise ValueError(
                f"JacobianTarget.kind must be one of {sorted(_JACOBIAN_KINDS)}, "
                f"got {self.kind!r}"
            )
        if isinstance(self.native_id, bool) or not isinstance(self.native_id, int):
            raise ValueError(
                f"JacobianTarget.native_id must be an int, got {type(self.native_id).__name__}"
            )
        if self.native_id < 0:
            raise ValueError(f"JacobianTarget.native_id must be >= 0, got {self.native_id}")
        if self.kind != "point":
            if self.point is not None:
                raise ValueError("JacobianTarget.point is only valid for kind='point'")
            return
        if self.point is None:
            raise ValueError("JacobianTarget.point is required for kind='point'")
        point = np.ascontiguousarray(self.point, dtype=np.float64)
        if point.shape != (3,):
            raise ValueError(f"JacobianTarget.point must have shape (3,), got {point.shape}")
        if not np.isfinite(point).all():
            raise ValueError(f"JacobianTarget.point must be finite, got {point.tolist()}")
        object.__setattr__(self, "point", point)


@dataclass(frozen=True, eq=False)
class AabbGeom:
    """One compiled geom resolved by the caller for an AABB read.

    ``geom_id`` is the compiled geom id and ``half`` is the local axis-aligned
    half extent in ``(3,)`` float64 order.  The primitive applies the live
    ``geom_xpos``/``geom_xmat``; the half-extent rules stay with the caller.
    """

    geom_id: int
    half: np.ndarray

    def __post_init__(self) -> None:
        """Reject a bad id and a malformed or non-finite half extent."""
        if isinstance(self.geom_id, bool) or not isinstance(self.geom_id, int):
            raise ValueError(f"AabbGeom.geom_id must be an int, got {type(self.geom_id).__name__}")
        if self.geom_id < 0:
            raise ValueError(f"AabbGeom.geom_id must be >= 0, got {self.geom_id}")
        half = np.ascontiguousarray(self.half, dtype=np.float64)
        if half.shape != (3,):
            raise ValueError(f"AabbGeom.half must have shape (3,), got {half.shape}")
        if not np.isfinite(half).all():
            raise ValueError(f"AabbGeom.half must be finite, got {half.tolist()}")
        object.__setattr__(self, "half", half)


def _stack_rows(rows: Sequence[np.ndarray], width: int) -> np.ndarray:
    """Stack per-env rows, preserving the ``(0, width)`` empty selection."""
    if not rows:
        return np.empty((0, width), dtype=np.float64)
    return np.stack(rows, axis=0).astype(np.float64, copy=False)


class _MjContactList(Protocol):
    """The MjData contact table fields this primitive reads."""

    @property
    def geom(self) -> np.ndarray:
        """Per-contact geom id pair."""
        ...

    @property
    def pos(self) -> np.ndarray:
        """Per-contact world position."""
        ...

    @property
    def frame(self) -> np.ndarray:
        """Per-contact world contact frame, row-major."""
        ...

    @property
    def dist(self) -> np.ndarray:
        """Per-contact signed surface separation."""
        ...

    @property
    def efc_address(self) -> np.ndarray:
        """Per-contact start row in the constraint vector."""
        ...

    @property
    def dim(self) -> np.ndarray:
        """Per-contact contact dimensionality."""
        ...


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

    @property
    def geom_xpos(self) -> np.ndarray:
        """Per-geom world positions."""
        ...

    @property
    def geom_xmat(self) -> np.ndarray:
        """Per-geom world rotation matrices, row-major."""
        ...

    @property
    def xpos(self) -> np.ndarray:
        """Per-body world positions."""
        ...

    @property
    def xquat(self) -> np.ndarray:
        """Per-body world quaternions, wxyz."""
        ...

    @property
    def xipos(self) -> np.ndarray:
        """Per-body world center-of-mass positions."""
        ...

    @property
    def subtree_com(self) -> np.ndarray:
        """Per-body world subtree center-of-mass positions."""
        ...

    @property
    def qfrc_actuator(self) -> np.ndarray:
        """Actuator forces in joint/dof order."""
        ...

    @property
    def ctrl(self) -> np.ndarray:
        """Actuator control values."""
        ...

    @property
    def actuator_force(self) -> np.ndarray:
        """Per-actuator applied force."""
        ...

    @property
    def actuator_length(self) -> np.ndarray:
        """Per-actuator transmission length."""
        ...

    @property
    def actuator_velocity(self) -> np.ndarray:
        """Per-actuator transmission velocity."""
        ...

    @property
    def ncon(self) -> int:
        """Active contact count."""
        ...

    @property
    def nefc(self) -> int:
        """Constraint-row count."""
        ...

    @property
    def efc_J(self) -> np.ndarray:
        """Constraint Jacobian storage (dense ``nefc * nv`` when dense)."""
        ...

    @property
    def efc_force(self) -> np.ndarray:
        """Constraint-space force per constraint row."""
        ...

    @property
    def contact(self) -> _MjContactList:
        """The active contact table."""
        ...


class _MjActuatorRow(Protocol):
    """One compiled model actuator row."""

    @property
    def id(self) -> int:
        """Native actuator id."""
        ...

    @property
    def name(self) -> str:
        """Native actuator name (empty when unnamed)."""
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


class _MjBodyRow(Protocol):
    """One compiled model body row."""

    @property
    def id(self) -> int:
        """Native body id."""
        ...

    @property
    def name(self) -> str:
        """Native body name (empty when unnamed)."""
        ...


class _MjGeomRow(Protocol):
    """One compiled model geom row."""

    @property
    def id(self) -> int:
        """Native geom id."""
        ...

    @property
    def name(self) -> str:
        """Native geom name (empty when unnamed)."""
        ...


class _MjOption(Protocol):
    """The compiled option fields the contact-constraint read uses."""

    @property
    def cone(self) -> int:
        """Friction-cone model."""
        ...

    @property
    def jacobian(self) -> int:
        """Constraint-Jacobian storage mode."""
        ...


class _MjModel(Protocol):
    """The compiled model fields this primitive reads."""

    @property
    def opt(self) -> _MjOption:
        """Compiled solver options."""
        ...

    @property
    def nsite(self) -> int:
        """Declared site count."""
        ...

    @property
    def nbody(self) -> int:
        """Declared body count."""
        ...

    @property
    def nq(self) -> int:
        """Generalized-position width."""
        ...

    @property
    def nv(self) -> int:
        """Generalized-velocity width."""
        ...

    @property
    def nu(self) -> int:
        """Declared actuator count."""
        ...

    @property
    def ngeom(self) -> int:
        """Declared geom count."""
        ...

    @property
    def geom_bodyid(self) -> np.ndarray:
        """Per-geom compiled body id."""
        ...

    # Resolve a site row by id or native name.
    @overload
    def site(self, index: int, /) -> _MjSiteRow: ...

    @overload
    def site(self, name: str, /) -> _MjSiteRow: ...

    # Resolve a body row by id or native name.
    @overload
    def body(self, index: int, /) -> _MjBodyRow: ...

    @overload
    def body(self, name: str, /) -> _MjBodyRow: ...

    # Resolve a geom row by id or native name.
    @overload
    def geom(self, index: int, /) -> _MjGeomRow: ...

    @overload
    def geom(self, name: str, /) -> _MjGeomRow: ...

    # Resolve an actuator row by id or native name.
    @overload
    def actuator(self, index: int, /) -> _MjActuatorRow: ...

    @overload
    def actuator(self, name: str, /) -> _MjActuatorRow: ...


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

    @property
    def base_body(self) -> str:
        """Backend-native base/root body name (empty when undeclared)."""
        ...

    @property
    def base_body_id(self) -> str | None:
        """Canonical base body name, or ``None`` when undeclared."""
        ...


class _MjPropBackend(Protocol):
    """The prop backend's free-prop declaration face."""

    def free_prop_names(self) -> Sequence[str]:
        """Rigid free-prop names."""
        ...

    def free_addresses(self, name: str) -> tuple[int, int, int]:
        """One free prop's ``(body_id, qpos_adr, dof_adr)``."""
        ...


class _MjQuantityEnv(Protocol):
    """The live env face this primitive reads."""

    @property
    def mj_model(self) -> _MjModel:
        """The compiled model that owns the native site table."""
        ...

    @property
    def prop_backend(self) -> _MjPropBackend | None:
        """The optional prop runtime, or ``None`` when the env has no props."""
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

    @property
    def contact_manager(self) -> ContactManager | None:
        """The optional run contact manager, or ``None`` without ``contacts:``."""
        ...

    @property
    def model_set(self) -> ModelSet:
        """The published per-articulation model views."""
        ...


class MjFamilyQuantity:
    """Canonical quantity reads over the MuJoCo-family env state."""

    def __init__(
        self,
        env: _MjQuantityEnv,
        *,
        datas: Sequence[_MjData] | None = None,
        backend: str | None = None,
    ) -> None:
        """Bind the primitive to one env; *datas* optionally selects a state view.

        *backend* labels capability errors; the query passes its own backend
        label so a contact-constraint failure keeps the concrete backend name.
        """
        self._env = env
        self._bound = datas is not None
        self._datas = env.mj_datas if datas is None else datas
        self._backend = backend

    def quantities(self) -> Mapping[str, QuantitySpec]:
        """Return joint, torque, free-root, free-prop, site, body and actuator quantities."""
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
            if art.base_body or art.base_body_id is not None:
                for suffix in ("com", "com/subtree"):
                    qid = f"articulation/{name}/{suffix}"
                    out[qid] = self.describe(qid)
        prop_backend = self._env.prop_backend
        if prop_backend is not None:
            for prop_name in prop_backend.free_prop_names():
                for leaf in _OBJECT_LEAVES:
                    qid = f"object/{prop_name}/{leaf}"
                    out[qid] = self.describe(qid)
                com_qid = f"object/{prop_name}/{_COM_LEAF}"
                out[com_qid] = self.describe(com_qid)
        model = self._env.mj_model
        for index in range(int(model.nu)):
            actuator_name = model.actuator(index).name
            if actuator_name:
                for leaf in _ACTUATOR_LEAVES:
                    qid = f"actuator/{actuator_name}/{leaf}"
                    out[qid] = self.describe(qid)
        for index in range(int(model.nsite)):
            site_name = model.site(index).name
            if site_name:
                qid = f"site/{site_name}/{_SITE_POSE_LEAF}"
                out[qid] = self.describe(qid)
        for index in range(int(model.nbody)):
            body_name = model.body(index).name
            if body_name:
                qid = f"body/{body_name}/{_BODY_POSE_LEAF}"
                out[qid] = self.describe(qid)
        return out

    def describe(self, qid: str) -> QuantitySpec:
        """Return the canonical contract of *qid*."""
        body_name = self._body_name(qid)
        if body_name is not None:
            self._body_id(qid, body_name)
            return QuantitySpec(qid=qid, shape=(7,), order=_BODY_POSE_ORDER, frame="world")
        site_name = self._site_name(qid)
        if site_name is not None:
            self._site_id(qid, site_name)
            return QuantitySpec(
                qid=qid,
                shape=(7,),
                order=_SITE_POSE_ORDER,
                frame="world",
            )
        object_qid = self._object_qid(qid)
        if object_qid is not None:
            object_name, object_leaf = object_qid
            self._object_addresses(qid, object_name)
            shape, order = _OBJECT_LEAVES[object_leaf]
            return QuantitySpec(qid=qid, shape=shape, order=order, frame="world")
        actuator_qid = self._actuator_qid(qid)
        if actuator_qid is not None:
            actuator_name, _ = actuator_qid
            self._actuator_id(qid, actuator_name)
            return QuantitySpec(qid=qid, shape=())
        com_qid = self._com_qid(qid)
        if com_qid is not None:
            art_name, com_body, _ = com_qid
            art = self._articulation(art_name)
            self._com_body_id(qid, art, com_body)
            return QuantitySpec(qid=qid, shape=(6,), order=_COM_ORDER, frame="world")
        object_com = self._object_com_qid(qid)
        if object_com is not None:
            self._object_addresses(qid, object_com)
            return QuantitySpec(qid=qid, shape=(6,), order=_COM_ORDER, frame="world")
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
        body_name = self._body_name(qid)
        if body_name is not None:
            body_id = self._body_id(qid, body_name)
            return self._read_body(body_id, self._env_ids(env_ids))
        site_name = self._site_name(qid)
        if site_name is not None:
            site_id = self._site_id(qid, site_name)
            return self._read_site(site_id, self._env_ids(env_ids))
        object_qid = self._object_qid(qid)
        if object_qid is not None:
            object_name, object_leaf = object_qid
            _, qpos_adr, dof_adr = self._object_addresses(qid, object_name)
            return self._read_object(object_leaf, qpos_adr, dof_adr, self._env_ids(env_ids))
        actuator_qid = self._actuator_qid(qid)
        if actuator_qid is not None:
            actuator_name, channel = actuator_qid
            actuator_id = self._actuator_id(qid, actuator_name)
            return self.read_actuator(actuator_id, channel, env_ids)
        com_qid = self._com_qid(qid)
        if com_qid is not None:
            art_name, com_body, com_subtree = com_qid
            art = self._articulation(art_name)
            body_id = self._com_body_id(qid, art, com_body)
            return self._read_com(body_id, com_subtree, self._env_ids(env_ids))
        object_com = self._object_com_qid(qid)
        if object_com is not None:
            body_id, _, _ = self._object_addresses(qid, object_com)
            return self._read_com(body_id, False, self._env_ids(env_ids))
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

    def _read_object(self, leaf: str, qpos_adr: int, dof_adr: int, ids: list[int]) -> np.ndarray:
        """Read one free prop's pose or world twist for the selected env rows."""
        width = _OBJECT_LEAVES[leaf][0][0]
        rows = [self._object_row(self._datas[index], leaf, qpos_adr, dof_adr) for index in ids]
        if not rows:
            return np.empty((0, width), dtype=np.float64)
        return np.stack(rows, axis=0)

    @staticmethod
    def _object_row(data: _MjData, leaf: str, qpos_adr: int, dof_adr: int) -> np.ndarray:
        """Read one env's free-prop pose or world twist as a detached float64 row."""
        if leaf == "pose":
            return np.asarray(data.qpos[qpos_adr : qpos_adr + 7], dtype=np.float64).copy()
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

    def _read_body(self, body_id: int, ids: list[int]) -> np.ndarray:
        """Read one native body's world pose for the selected env rows."""
        rows = [self._body_row(self._datas[index], body_id) for index in ids]
        if not rows:
            return np.empty((0, 7), dtype=np.float64)
        return np.stack(rows, axis=0)

    @staticmethod
    def _body_row(data: _MjData, body_id: int) -> np.ndarray:
        """Read one env's native body pose as detached float64 ``[pos, wxyz]``."""
        pos = np.asarray(data.xpos[body_id], dtype=np.float64)
        quat = np.asarray(data.xquat[body_id], dtype=np.float64)
        return np.concatenate((pos, quat))

    def read_body(self, body_id: int, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Read one native body pose by compiled id."""
        body_id = int(body_id)
        limit = int(self._env.mj_model.nbody)
        if body_id < 0 or body_id >= limit:
            raise UnknownQuantityError(f"body id {body_id} outside [0, {limit})")
        return self._read_body(body_id, self._env_ids(env_ids))

    def _read_com(self, body_id: int, subtree: bool, ids: list[int]) -> np.ndarray:
        """Read one body/subtree COM state for the selected env rows."""
        rows = [self._com_row(self._datas[index], body_id, subtree) for index in ids]
        if not rows:
            return np.empty((0, 6), dtype=np.float64)
        return np.stack(rows, axis=0)

    def _com_row(self, data: _MjData, body_id: int, subtree: bool) -> np.ndarray:
        """Read one env's COM position and linear velocity as detached float64."""
        import mujoco

        model = self._env.mj_model
        if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
            raise UnsupportedQuantityError(
                "COM jacobians require compiled MuJoCo model and data objects"
            )
        position = data.subtree_com[body_id] if subtree else data.xipos[body_id]
        jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
        if subtree:
            mujoco.mj_jacSubtreeCom(model, data, jacp, body_id)
        else:
            jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
            mujoco.mj_jacBodyCom(model, data, jacp, jacr, body_id)
        velocity = jacp @ np.asarray(data.qvel, dtype=np.float64)
        return np.concatenate((np.asarray(position, dtype=np.float64), velocity))

    def read_com(
        self,
        body_id: int,
        subtree: bool = False,
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Read one body/subtree COM state by compiled id."""
        body_id = int(body_id)
        limit = int(self._env.mj_model.nbody)
        if body_id < 0 or body_id >= limit:
            raise UnknownQuantityError(f"body id {body_id} outside [0, {limit})")
        return self._read_com(body_id, bool(subtree), self._env_ids(env_ids))

    def read_site(self, site_id: int, env_ids: Sequence[int] | None = None) -> np.ndarray:
        """Read one native site pose by compiled id."""
        site_id = int(site_id)
        limit = int(self._env.mj_model.nsite)
        if site_id < 0 or site_id >= limit:
            raise UnknownQuantityError(f"site id {site_id} outside [0, {limit})")
        return self._read_site(site_id, self._env_ids(env_ids))

    def read_jacobian(
        self,
        target: JacobianTarget,
        env_ids: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read one target's translational and rotational Jacobians.

        Returns detached float64 ``(N, 3, nv)`` arrays in the caller's env
        order.  A ``com_subtree`` target has a zero rotational block.  The
        selected live rows, or the bound ``datas`` view, are read without
        writing engine state.
        """
        import mujoco

        model = self._env.mj_model
        if not isinstance(model, mujoco.MjModel):
            raise UnsupportedQuantityError(
                "Jacobian reads require a compiled MuJoCo model and data objects"
            )
        width = int(model.nv)
        ids = self._env_ids(env_ids)
        transl: list[np.ndarray] = []
        rotational: list[np.ndarray] = []
        for index in ids:
            data = self._datas[index]
            if not isinstance(data, mujoco.MjData):
                raise UnsupportedQuantityError(
                    "Jacobian reads require a compiled MuJoCo model and data objects"
                )
            jacp = np.zeros((3, width), dtype=np.float64)
            jacr = np.zeros((3, width), dtype=np.float64)
            self._fill_jacobian(model, data, target, jacp, jacr)
            transl.append(jacp)
            rotational.append(jacr)
        if not transl:
            return (
                np.empty((0, 3, width), dtype=np.float64),
                np.empty((0, 3, width), dtype=np.float64),
            )
        return np.stack(transl, axis=0), np.stack(rotational, axis=0)

    @staticmethod
    def _fill_jacobian(
        model: mujoco.MjModel,
        data: mujoco.MjData,
        target: JacobianTarget,
        jacp: np.ndarray,
        jacr: np.ndarray,
    ) -> None:
        """Dispatch one target to its compiled ``mj_jac*`` read (no writes)."""
        import mujoco

        native_id = target.native_id
        if target.kind == "body":
            mujoco.mj_jacBody(model, data, jacp, jacr, native_id)
        elif target.kind == "site":
            mujoco.mj_jacSite(model, data, jacp, jacr, native_id)
        elif target.kind == "com_body":
            mujoco.mj_jacBodyCom(model, data, jacp, jacr, native_id)
        elif target.kind == "com_subtree":
            mujoco.mj_jacSubtreeCom(model, data, jacp, native_id)
        elif target.kind == "point":
            point = target.point
            if point is None:
                raise UnknownQuantityError("a point Jacobian target requires a world point")
            mujoco.mj_jac(model, data, jacp, jacr, point, native_id)
        else:
            raise UnknownQuantityError(f"unknown Jacobian target kind {target.kind!r}")

    def read_actuator(
        self,
        actuator_id: int,
        channel: str,
        env_ids: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Read one compiled actuator channel by id, as a detached ``(N,)`` vector."""
        field = _ACTUATOR_LEAVES.get(channel)
        if field is None:
            raise UnknownQuantityError(
                f"unknown actuator channel {channel!r}; "
                f"expected one of {sorted(_ACTUATOR_LEAVES)}"
            )
        actuator_id = int(actuator_id)
        limit = int(self._env.mj_model.nu)
        if actuator_id < 0 or actuator_id >= limit:
            raise UnknownQuantityError(f"actuator id {actuator_id} outside [0, {limit})")
        return self._read_actuator(actuator_id, field, self._env_ids(env_ids))

    def _read_actuator(self, actuator_id: int, field: str, ids: list[int]) -> np.ndarray:
        """Read one actuator channel for the selected env rows."""
        rows = [self._actuator_row(self._datas[index], field, actuator_id) for index in ids]
        return np.asarray(rows, dtype=np.float64)

    @staticmethod
    def _actuator_row(data: _MjData, field: str, actuator_id: int) -> float:
        """Read one env's scalar actuator channel as a detached float."""
        if field == "ctrl":
            source = data.ctrl
        elif field == "actuator_force":
            source = data.actuator_force
        elif field == "actuator_length":
            source = data.actuator_length
        elif field == "actuator_velocity":
            source = data.actuator_velocity
        else:
            raise UnknownQuantityError(f"unknown actuator field {field!r}")
        return float(source[actuator_id])

    def read_distance(
        self,
        a_id: int,
        b_id: int,
        env_ids: Sequence[int] | None,
        limit: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read one geom pair's distance and closest points per selected env.

        Calls ``mj_geomDistance`` with ``limit`` and returns detached float64
        ``raw (N,)``, ``closest_a (N, 3)``, ``closest_b (N, 3)``, ``normal
        (N, 3)`` and bool ``capped (N,)`` rows in the caller's env order.
        """
        import mujoco

        a_id = int(a_id)
        b_id = int(b_id)
        limit = float(limit)
        model = self._env.mj_model
        ngeom = int(model.ngeom)
        for geom_id in (a_id, b_id):
            if geom_id < 0 or geom_id >= ngeom:
                raise UnknownQuantityError(f"geom id {geom_id} outside [0, {ngeom})")
        raw: list[float] = []
        closest_a: list[np.ndarray] = []
        closest_b: list[np.ndarray] = []
        normals: list[np.ndarray] = []
        capped: list[bool] = []
        for index in self._env_ids(env_ids):
            data = self._datas[index]
            if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
                raise UnsupportedQuantityError(
                    "geometry distance reads require compiled MuJoCo model and data objects"
                )
            fromto = np.zeros(6, dtype=np.float64)
            value = float(mujoco.mj_geomDistance(model, data, a_id, b_id, limit, fromto))
            delta = fromto[3:6] - fromto[0:3]
            length = float(np.linalg.norm(delta))
            normal = delta / length if length > 1e-12 else np.zeros(3, dtype=np.float64)
            raw.append(value)
            closest_a.append(fromto[0:3].copy())
            closest_b.append(fromto[3:6].copy())
            normals.append(normal)
            capped.append(value >= limit)
        return (
            np.asarray(raw, dtype=np.float64),
            _stack_rows(closest_a, 3),
            _stack_rows(closest_b, 3),
            _stack_rows(normals, 3),
            np.asarray(capped, dtype=np.bool_),
        )

    def read_aabb(
        self,
        geoms: Sequence[AabbGeom],
        env_ids: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read the union AABB of the resolved geoms per selected env.

        Applies each geom's live ``geom_xpos``/``geom_xmat`` to its local half
        extent and unions the resulting boxes.  Returns detached float64
        ``lower (N, 3)`` and ``upper (N, 3)`` rows in the caller's env order.
        """
        specs = tuple(geoms)
        if not specs:
            raise UnknownQuantityError("AABB reads require at least one geom")
        ngeom = int(self._env.mj_model.ngeom)
        for spec in specs:
            if spec.geom_id < 0 or spec.geom_id >= ngeom:
                raise UnknownQuantityError(f"geom id {spec.geom_id} outside [0, {ngeom})")
        lower: list[np.ndarray] = []
        upper: list[np.ndarray] = []
        for index in self._env_ids(env_ids):
            data = self._datas[index]
            bounds: list[tuple[np.ndarray, np.ndarray]] = []
            for spec in specs:
                rotation = np.asarray(data.geom_xmat[spec.geom_id], dtype=np.float64).reshape(3, 3)
                center = np.asarray(data.geom_xpos[spec.geom_id], dtype=np.float64)
                world_half = np.abs(rotation) @ spec.half
                bounds.append((center - world_half, center + world_half))
            lower.append(np.min([bound[0] for bound in bounds], axis=0))
            upper.append(np.max([bound[1] for bound in bounds], axis=0))
        return _stack_rows(lower, 3), _stack_rows(upper, 3)

    def read_contacts(
        self,
        group: str,
        env_ids: Sequence[int] | None = None,
        *,
        backend: str | None = None,
    ) -> list[ContactPoints]:
        """Read one contact group as a per-env ragged list of arrays.

        ``env_ids`` labels the selected env rows in output order.  On the full
        live table they index the envs directly; when this primitive is bound
        to an explicit ``datas`` view (a selected subrange or a scratch copy),
        they label those rows in order.  ``backend`` labels capability errors;
        when omitted it is read from the bound contact backend.
        """
        selected = self._contact_env_ids(env_ids)
        model = self._env.mj_model
        if group == CONTACT_SCAN_GROUP:
            spec = None
            sensor_ids: tuple[int, ...] = ()
            filter_ids: tuple[int, ...] = ()
        else:
            label = backend if backend is not None else self._contact_backend()
            spec, sensor_ids, filter_ids = resolve_group(
                self._env.contact_manager,
                model,
                group,
                backend=label,
            )
        body_names, geom_names = resolve_scene_names(self._env.model_set, model)
        rows: Sequence[tuple[int, _MjData]]
        if self._bound:
            rows = list(zip(selected, self._datas))
        else:
            rows = [(index, self._datas[index]) for index in selected]
        scan = group == CONTACT_SCAN_GROUP
        sensor_set = set(sensor_ids)
        filter_set = set(filter_ids)
        pairwise = spec is not None and spec.mode == "pairwise"
        return [
            self._contact_points(
                env_id,
                data,
                model,
                body_names,
                geom_names,
                sensor_set,
                filter_set,
                scan,
                pairwise,
            )
            for env_id, data in rows
        ]

    def _contact_backend(self) -> str:
        """Return the bound contact backend's label for capability errors."""
        manager = self._env.contact_manager
        if manager is None:
            return "mujoco-family"
        return str(getattr(manager.backend, "backend_key", "mujoco-family"))

    def _contact_env_ids(self, env_ids: Sequence[int] | None) -> list[int]:
        """Validate the contact env selection over the bound data view."""
        if env_ids is None:
            if self._bound:
                raise UnknownQuantityError(
                    "contact reads require explicit env ids for a bound data view"
                )
            return list(range(len(self._datas)))
        ids = [int(value) for value in env_ids]
        limit = int(self._env.num_envs) if self._bound else len(self._datas)
        for value in ids:
            if value < 0 or value >= limit:
                raise UnknownQuantityError(f"env id {value} outside [0, {limit})")
        if self._bound and len(ids) != len(self._datas):
            raise UnknownQuantityError(
                f"contact env selection has {len(ids)} ids but the bound data view "
                f"has {len(self._datas)} rows"
            )
        return ids

    @staticmethod
    def _contact_points(
        env_id: int,
        data: _MjData,
        model: _MjModel,
        body_names: Mapping[int, str],
        geom_names: Mapping[int, str],
        sensor_ids: set[int],
        filter_ids: set[int],
        scan: bool,
        pairwise: bool,
    ) -> ContactPoints:
        """Read one env's active contact rows as detached ragged arrays."""
        import mujoco

        from unigym.backends.mujoco.contacts import contact_frame_to_world

        if not isinstance(model, mujoco.MjModel) or not isinstance(data, mujoco.MjData):
            raise UnsupportedQuantityError(
                "contact reads require compiled MuJoCo model and data objects"
            )
        ncon = int(data.ncon)
        table = data.contact
        geoms = np.asarray(table.geom)[:ncon]
        positions = np.asarray(table.pos, dtype=np.float64)[:ncon]
        frames = np.asarray(table.frame, dtype=np.float64)[:ncon].reshape(-1, 3, 3)
        separations = np.asarray(table.dist, dtype=np.float64)[:ncon]
        selected: list[int] = []
        geom1: list[int] = []
        geom2: list[int] = []
        body1: list[int] = []
        body2: list[int] = []
        for contact_id in range(ncon):
            first = int(geoms[contact_id, 0])
            second = int(geoms[contact_id, 1])
            first_body = int(model.geom_bodyid[first])
            second_body = int(model.geom_bodyid[second])
            if not scan:
                if first_body in sensor_ids:
                    other = second_body
                elif second_body in sensor_ids:
                    other = first_body
                else:
                    continue
                if pairwise:
                    if other not in filter_ids:
                        continue
                elif other in sensor_ids:
                    continue
            selected.append(contact_id)
            geom1.append(first)
            geom2.append(second)
            body1.append(first_body)
            body2.append(second_body)
        ids = np.asarray(selected, dtype=np.int64)
        force = np.zeros((ids.size, 6), dtype=np.float64)
        for row, contact_id in enumerate(selected):
            mujoco.mj_contactForce(model, data, contact_id, force[row])
        frame = frames[ids]
        tangential = np.zeros((ids.size, 3), dtype=np.float64)
        tangential[:, 1:3] = force[:, 1:3]
        friction = (
            np.stack(
                [contact_frame_to_world(frame[row], tangential[row]) for row in range(ids.size)],
                axis=0,
            )
            if ids.size
            else np.empty((0, 3), dtype=np.float64)
        )
        return ContactPoints(
            env_id=env_id,
            pos=positions[ids],
            normal=frame[:, 0, :],
            frame=frame,
            separation=separations[ids],
            normal_force=force[:, 0],
            friction=friction,
            contact_id=ids,
            body1=tuple(body_names[value] for value in body1),
            body2=tuple(body_names[value] for value in body2),
            geom1=tuple(geom_names.get(value) for value in geom1),
            geom2=tuple(geom_names.get(value) for value in geom2),
        )

    def read_contact_block(
        self,
        env_ids: Sequence[int],
        contact_id: int,
        expected: tuple[str, str | None, str, str | None],
        columns: np.ndarray,
        *,
        op: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read one contact's constraint rows and force for the selected env.

        ``contact_id`` indexes the selected env's current contact list;
        ``expected`` is the ``(body1, geom1, body2, geom2)`` neutral name tuple
        the caller resolved for that id, and it guards against a reordered
        list.  ``columns`` scopes the rows to the caller's DOF layout.  The
        result is a detached float64 ``(rows, cols)`` block and ``(rows,)``
        force; no engine state is written.
        """
        ids = self._env_ids(env_ids)
        if len(ids) != 1:
            raise QueryShapeError("env_ids", "exactly one selected env", str(ids))
        data = self._datas[ids[0]]
        model = self._env.mj_model
        contact = data.contact
        contact_id = int(contact_id)
        ncon = int(data.ncon)
        if contact_id < 0 or contact_id >= ncon:
            raise QueryReferenceError(
                op,
                f"contact_id={contact_id}",
                (str(index) for index in range(ncon)),
                f"the current contact list has {ncon} entries",
            )
        geom1 = int(contact.geom[contact_id, 0])
        geom2 = int(contact.geom[contact_id, 1])
        body_names, geom_names = resolve_scene_names(self._env.model_set, model)
        current = (
            body_names[int(model.geom_bodyid[geom1])],
            geom_names.get(geom1),
            body_names[int(model.geom_bodyid[geom2])],
            geom_names.get(geom2),
        )
        if current != expected:
            raise QueryReferenceError(
                op,
                f"contact_id={contact_id}",
                (),
                f"the current contact is {current!r}, but the point describes "
                f"{expected!r}; refetch the contact manifold",
            )
        address = int(contact.efc_address[contact_id])
        rows_count = self._effective_row_count(model, int(contact.dim[contact_id]), op)
        nefc = int(data.nefc)
        if address < 0 or address + rows_count > nefc:
            raise QueryCapabilityError(
                self._capability_backend(),
                op,
                "unsupported",
                f"contact {contact_id} has no resolvable constraint rows "
                f"(efc_address={address}, rows={rows_count}, nefc={nefc})",
            )
        efc_j = self._dense_efc_j(model, data, nefc, op)
        block = np.array(
            efc_j[address : address + rows_count, :][:, columns],
            dtype=np.float64,
            copy=True,
        )
        force = np.array(
            np.asarray(data.efc_force, dtype=np.float64).reshape(-1)[
                address : address + rows_count
            ],
            dtype=np.float64,
            copy=True,
        )
        return block, force

    def _capability_backend(self) -> str:
        """Return the backend label a contact capability error names."""
        return self._backend if self._backend is not None else "mujoco-family"

    def _effective_row_count(self, model: _MjModel, dim: int, op: str) -> int:
        """Return the constraint-row count for one contact's friction cone.

        ``contact.dim`` is the contact dimensionality, not the number of
        ``efc_J`` rows: a pyramidal cone uses paired friction rows
        (``2 * (dim - 1)``), while an elliptic cone uses one row per dimension.
        """
        import mujoco

        cone = int(model.opt.cone)
        if cone == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
            return dim
        if cone == int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
            return max(1, 2 * (dim - 1))
        raise QueryCapabilityError(
            self._capability_backend(),
            op,
            "unsupported",
            f"unknown friction cone {cone}",
        )

    def _dense_efc_j(
        self,
        model: _MjModel,
        data: _MjData,
        nefc: int,
        op: str,
    ) -> np.ndarray:
        """Return the dense ``(nefc, nv)`` constraint Jacobian.

        MuJoCo stores a sparse constraint Jacobian in a compressed layout even
        though the Python buffer is flat; this read maps only the dense layout
        and fails loudly for a sparse solve instead of reshaping compressed
        values as if they were dense rows.  ``mjJAC_AUTO`` selects sparse when
        ``nv >= 60``.
        """
        import mujoco

        mode = int(model.opt.jacobian)
        sparse = mode == int(mujoco.mjtJacobian.mjJAC_SPARSE) or (
            mode == int(mujoco.mjtJacobian.mjJAC_AUTO) and int(model.nv) >= _AUTO_SPARSE_NV
        )
        if sparse:
            raise QueryCapabilityError(
                self._capability_backend(),
                op,
                "unsupported",
                "sparse efc_J is not mapped; only dense constraint Jacobians are supported",
            )
        dense = np.asarray(data.efc_J, dtype=np.float64)
        expected = nefc * int(model.nv)
        if dense.size != expected:
            raise QueryCapabilityError(
                self._capability_backend(),
                op,
                "unsupported",
                f"efc_J has {dense.size} values but nefc={nefc} and nv={model.nv} "
                f"require {expected}",
            )
        return dense.reshape(nefc, int(model.nv))

    def read_many(
        self, qids: Sequence[str], env_ids: Sequence[int] | None = None
    ) -> dict[str, np.ndarray]:
        """Read several quantities; the caller keeps them on one engine pass."""
        return {qid: self.read(qid, env_ids) for qid in qids}

    @staticmethod
    def _row(data: _MjData, field: str, columns: np.ndarray) -> np.ndarray:
        """Read one env row as a detached float64 copy."""
        if field == "qpos":
            source = data.qpos
        elif field == "qvel":
            source = data.qvel
        elif field == "qfrc_actuator":
            source = data.qfrc_actuator
        else:
            raise UnknownQuantityError(f"unknown joint field {field!r}")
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
            f"unknown quantity {qid!r}; expected articulation/<name>/<{legal}>, "
            f"articulation/<name>/com[/<body>][/subtree], "
            f"object/<name>/pose|twist_w|com, site/<name>/pose, body/<name>/pose or "
            f"actuator/<name>/ctrl|force|length|velocity"
        )

    @staticmethod
    def _body_name(qid: str) -> str | None:
        """Return the native body name from a ``body/<name>/pose`` qid, if any."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "body" and parts[2] == _BODY_POSE_LEAF:
            return parts[1]
        return None

    @staticmethod
    def _site_name(qid: str) -> str | None:
        """Return the native site name from a ``site/<name>/pose`` qid, if any."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "site" and parts[2] == _SITE_POSE_LEAF:
            return parts[1]
        return None

    @staticmethod
    def _object_qid(qid: str) -> tuple[str, str] | None:
        """Return ``(name, leaf)`` from an ``object/<name>/<leaf>`` qid, if any."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "object" and parts[2] in _OBJECT_LEAVES:
            return parts[1], parts[2]
        return None

    @staticmethod
    def _actuator_qid(qid: str) -> tuple[str, str] | None:
        """Return ``(name, channel)`` from an ``actuator/<name>/<channel>`` qid, if any."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "actuator" and parts[2] in _ACTUATOR_LEAVES:
            return parts[1], parts[2]
        return None

    @staticmethod
    def _com_qid(qid: str) -> tuple[str, str | None, bool] | None:
        """Return ``(articulation, body, subtree)`` from an articulation COM qid."""
        parts = qid.split("/")
        if len(parts) < 3 or parts[0] != "articulation" or parts[2] != _COM_LEAF:
            return None
        name = parts[1]
        if len(parts) == 3:
            return name, None, False
        if len(parts) == 4:
            if parts[3] == "subtree":
                return name, None, True
            return name, parts[3], False
        if len(parts) == 5 and parts[4] == "subtree":
            return name, parts[3], True
        return None

    @staticmethod
    def _object_com_qid(qid: str) -> str | None:
        """Return the free-prop name from an ``object/<name>/com`` qid, if any."""
        parts = qid.split("/")
        if len(parts) == 3 and parts[0] == "object" and parts[2] == _COM_LEAF:
            return parts[1]
        return None

    def _com_body_id(self, qid: str, art: _Articulation, body_name: str | None) -> int:
        """Resolve the body a COM qid addresses (explicit or the articulation base)."""
        if body_name is not None:
            return self._body_id(qid, body_name)
        if art.base_body:
            return self._body_id(qid, str(art.base_body))
        if art.base_body_id is not None:
            return self._body_id(qid, str(art.base_body_id))
        raise UnsupportedQuantityError(
            f"{qid!r}: the articulation declares no base body; " f"a body-less COM cannot be served"
        )

    def _object_addresses(self, qid: str, name: str) -> tuple[int, int, int]:
        """Resolve and validate one free prop's compiled addresses."""
        backend = self._env.prop_backend
        if backend is None:
            raise UnknownQuantityError(
                f"{qid!r}: no prop backend is available; object quantities are not declared"
            )
        available = tuple(str(value) for value in backend.free_prop_names())
        if name not in available:
            raise UnknownQuantityError(
                f"{qid!r}: unknown object {name!r}; available free props: {sorted(available)}"
            )
        body, qpos_adr, dof_adr = backend.free_addresses(name)
        body_id = int(body)
        qpos = int(qpos_adr)
        dof = int(dof_adr)
        model = self._env.mj_model
        if body_id < 0 or body_id >= int(model.nbody):
            raise UnknownQuantityError(
                f"{qid!r}: body id {body_id} outside [0, {int(model.nbody)})"
            )
        if qpos < 0 or qpos + 7 > int(model.nq):
            raise UnknownQuantityError(f"{qid!r}: qpos address {qpos} outside [0, {int(model.nq)})")
        if dof < 0 or dof + 6 > int(model.nv):
            raise UnknownQuantityError(f"{qid!r}: dof address {dof} outside [0, {int(model.nv)})")
        return body_id, qpos, dof

    def _body_id(self, qid: str, name: str) -> int:
        """Resolve one native model body by name, or fail with the available names."""
        model = self._env.mj_model
        rows = (model.body(index) for index in range(int(model.nbody)))
        available = [row.name for row in rows if row.name]
        if not name or name not in available:
            raise UnknownQuantityError(
                f"{qid!r}: unknown body {name!r}; available: {sorted(available)}"
            )
        return int(model.body(name).id)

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

    def _actuator_id(self, qid: str, name: str) -> int:
        """Resolve one native model actuator by name, or fail with the available names."""
        model = self._env.mj_model
        rows = (model.actuator(index) for index in range(int(model.nu)))
        available = [row.name for row in rows if row.name]
        if not name or name not in available:
            raise UnknownQuantityError(
                f"{qid!r}: unknown actuator {name!r}; available: {sorted(available)}"
            )
        return int(model.actuator(name).id)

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
