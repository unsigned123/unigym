"""Private raw-contact snapshot source for the ``mujoco_next`` backend.

The source owns one build-time :class:`BackendContactConfig`, one compiled
``MjModel`` reference and a per-env cache of L0 body summaries and L1 point
rows.  It captures at the end of ``step`` (after every env advanced) and
refreshes selected envs after an ``on_reset`` forward.  It exposes no groups,
projection, aggregation policy, L2 rows/Jacobians, wrenches or engine escape
hatch.

MuJoCo field mapping (world frame, contact order ``geom[0] -> geom[1]``):

* ``position`` is ``contact.pos``;
* ``normal_a_to_b`` is ``contact.frame[0]``;
* ``force_on_b`` is ``contact.frame.T @ mj_contactForce[:3]``, i.e. the world
  force on the second/``geom[1]`` body with no sign negation;
* ``impulse_on_b`` is derived as ``force_on_b * physics_dt`` because MuJoCo has
  no independent per-contact impulse buffer;
* ``separation`` is signed ``contact.dist`` (negative is penetration);
* ``friction`` is ``contact.frame.T @ mj_contactForce[1:3]``, the world
  tangential force on the second body.

L0 aggregates every contact touching a reported body; the other side receives
the negation.  L0 columns are scene bodies (world excluded, static fixtures
included).  L1 may label the world body because a floor contact's first body is
``world``.  ``efc_address`` is deliberately not read or exposed in C2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import (
    BackendInvariantError,
    EnvIds,
    UnknownEntityError,
)
from unigym.backends.mujoco_next.scene import MujocoScene
from unigym.contact_contract import (
    BackendContactConfig,
    ContactBodyInfo,
    ContactPointInfo,
)

__all__: list[str] = []


@dataclass(frozen=True, slots=True)
class _EnvContactSnapshot:
    """One env's immutable L1 point rows at capture time."""

    point_id: NDArray[np.int64]
    body_a: tuple[str, ...]
    body_b: tuple[str, ...]
    position: NDArray[np.float64]
    normal_a_to_b: NDArray[np.float64]
    force_on_b: NDArray[np.float64]
    separation: NDArray[np.float64] | None
    friction: NDArray[np.float64] | None
    collider_a: tuple[str | None, ...] | None
    collider_b: tuple[str | None, ...] | None
    truncated: bool


@dataclass(frozen=True, slots=True)
class _EnvBodySnapshot:
    """One env's immutable L0 per-body summary at capture time."""

    active: NDArray[np.bool_]
    force: NDArray[np.float64]


def _stack_rows(rows: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Stack per-point ``(3,)`` rows into a ``(K, 3)`` array (empty is valid)."""
    if not rows:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


class _MujocoContactSource:
    """Private per-env raw contact snapshot cache for one build configuration."""

    def __init__(
        self,
        scene: MujocoScene,
        config: BackendContactConfig,
        physics_dt: float,
    ) -> None:
        if not isinstance(scene, MujocoScene):
            raise BackendInvariantError(
                f"_MujocoContactSource requires a MujocoScene, got {type(scene).__name__}"
            )
        if not isinstance(config, BackendContactConfig):
            raise BackendInvariantError(
                f"_MujocoContactSource requires a BackendContactConfig, got "
                f"{type(config).__name__}"
            )
        self._scene = scene
        self._model = scene.model
        self._config = config
        self._physics_dt = float(physics_dt)
        self._snapshots: dict[int, _EnvContactSnapshot] = {}
        self._body_snapshots: dict[int, _EnvBodySnapshot] = {}
        self._stale: set[int] = set()
        self._snapshot_id = 0

        model = self._model
        body_id_to_name: dict[int, str] = {}
        for body_id in range(int(model.nbody)):
            name = mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_BODY), body_id)
            if name is not None:
                body_id_to_name[body_id] = name
        self._body_id_to_name = body_id_to_name
        name_to_body_id = {
            name: body_id for body_id, name in body_id_to_name.items() if body_id != 0
        }

        inventory = scene.bodies()
        inventory_set = set(inventory)
        for name in config.bodies:
            if name not in inventory_set:
                raise UnknownEntityError(
                    entity_kind="body",
                    name=name,
                    available=inventory,
                )
        self._bodies: tuple[str, ...] = config.bodies if config.bodies else inventory
        self._body_ids = np.array(
            [name_to_body_id[name] for name in self._bodies],
            dtype=np.int64,
        )
        self._body_column = {
            int(body_id): column for column, body_id in enumerate(self._body_ids.tolist())
        }
        if config.bodies:
            self._filter_ids: frozenset[int] | None = frozenset(
                int(body_id) for body_id in self._body_ids.tolist()
            )
        else:
            self._filter_ids = None

        self._geom_names: tuple[str | None, ...] = tuple(
            mujoco.mj_id2name(model, int(mujoco.mjtObj.mjOBJ_GEOM), geom_id)
            for geom_id in range(int(model.ngeom))
        )
        if config.body_info or config.point_info:
            for geom_id in range(int(model.ngeom)):
                body_id = int(model.geom_bodyid[geom_id])
                if body_id not in body_id_to_name:
                    raise BackendInvariantError(
                        f"geom {geom_id} belongs to unnamed body {body_id}; raw "
                        "contact body labels require every geom body to be named"
                    )

    @property
    def snapshot_id(self) -> int:
        """The cumulative ``mj_step`` count of the current contact snapshots."""
        return self._snapshot_id

    @property
    def physics_dt(self) -> float:
        """The compiled one-substep physics period used for impulse derivation."""
        return self._physics_dt

    def capture(self, datas: Sequence[mujoco.MjData], *, steps: int) -> None:
        """Capture every env after ``steps`` ``mj_step`` calls on the backend."""
        self._snapshot_id += steps
        for env, data in enumerate(datas):
            body_snapshot, point_snapshot = self._scan_env(data)
            if body_snapshot is not None:
                self._body_snapshots[env] = body_snapshot
            if point_snapshot is not None:
                self._snapshots[env] = point_snapshot
        self._stale.clear()

    def refresh(self, env_ids: EnvIds, datas: Sequence[mujoco.MjData]) -> None:
        """Refresh the selected envs after ``on_reset`` forwarded their data."""
        if env_ids.size == 0:
            return
        for env in env_ids.tolist():
            body_snapshot, point_snapshot = self._scan_env(datas[env])
            if body_snapshot is not None:
                self._body_snapshots[env] = body_snapshot
            if point_snapshot is not None:
                self._snapshots[env] = point_snapshot
            self._stale.discard(env)

    def invalidate(self, env_ids: EnvIds) -> None:
        """Mark the selected envs' cached snapshots stale after a state write."""
        self._stale.update(int(env) for env in env_ids.tolist())

    def clear(self) -> None:
        """Drop every cached snapshot and stale marker."""
        self._snapshots.clear()
        self._body_snapshots.clear()
        self._stale.clear()

    def read_body(self, env_ids: EnvIds) -> ContactBodyInfo:
        """Return the L0 record for ``env_ids`` in request order."""
        if not self._config.body_info:
            raise BackendInvariantError(
                "contact source was built without body_info; read_contact_body is unavailable"
            )
        rows = len(env_ids)
        columns = len(self._bodies)
        active = np.empty((rows, columns), dtype=np.bool_)
        force = np.empty((rows, columns, 3), dtype=np.float64)
        for row, env in enumerate(env_ids.tolist()):
            snapshot = self._require_body_snapshot(env)
            active[row] = snapshot.active
            force[row] = snapshot.force
        return ContactBodyInfo(
            snapshot_id=self._snapshot_id,
            env_ids=np.array(env_ids, dtype=np.int64, copy=True),
            bodies=self._bodies,
            active=active,
            force=force,
            net_moment=None,
        )

    def read_points(self, env_ids: EnvIds) -> ContactPointInfo:
        """Return the L1 record for ``env_ids`` in request order."""
        if not self._config.point_info:
            raise BackendInvariantError(
                "contact source was built without point_info; read_contact_points is unavailable"
            )
        snapshots = [self._require_point_snapshot(env) for env in env_ids.tolist()]
        counts = np.array([len(snapshot.point_id) for snapshot in snapshots], dtype=np.int64)
        total = int(counts.sum())
        position = np.empty((total, 3), dtype=np.float64)
        normal = np.empty((total, 3), dtype=np.float64)
        force = np.empty((total, 3), dtype=np.float64)
        separation: NDArray[np.float64] | None = None
        friction: NDArray[np.float64] | None = None
        collider_a: tuple[str | None, ...] | None = None
        collider_b: tuple[str | None, ...] | None = None
        point_ids: list[NDArray[np.int64]] = []
        body_a: list[str] = []
        body_b: list[str] = []
        separation_rows: list[NDArray[np.float64]] = []
        friction_rows: list[NDArray[np.float64]] = []
        collider_a_rows: list[str | None] = []
        collider_b_rows: list[str | None] = []
        offset = 0
        detail = self._config.point_detail
        for snapshot in snapshots:
            count = len(snapshot.point_id)
            end = offset + count
            point_ids.append(snapshot.point_id)
            body_a.extend(snapshot.body_a)
            body_b.extend(snapshot.body_b)
            position[offset:end] = snapshot.position
            normal[offset:end] = snapshot.normal_a_to_b
            force[offset:end] = snapshot.force_on_b
            if detail:
                if snapshot.separation is not None:
                    separation_rows.append(snapshot.separation)
                if snapshot.friction is not None:
                    friction_rows.append(snapshot.friction)
                if snapshot.collider_a is not None:
                    collider_a_rows.extend(snapshot.collider_a)
                if snapshot.collider_b is not None:
                    collider_b_rows.extend(snapshot.collider_b)
            offset = end
        if detail:
            separation = (
                np.concatenate(separation_rows)
                if separation_rows
                else np.empty((0,), dtype=np.float64)
            )
            friction = (
                np.concatenate(friction_rows)
                if friction_rows
                else np.empty((0, 3), dtype=np.float64)
            )
            collider_a = tuple(collider_a_rows)
            collider_b = tuple(collider_b_rows)
        if point_ids:
            point_id = np.concatenate(point_ids)
        else:
            point_id = np.empty((0,), dtype=np.int64)
        return ContactPointInfo(
            snapshot_id=self._snapshot_id,
            env_ids=np.array(env_ids, dtype=np.int64, copy=True),
            counts=counts,
            point_id=point_id,
            body_a=tuple(body_a),
            body_b=tuple(body_b),
            position=position,
            normal_a_to_b=normal,
            force_on_b=force,
            impulse_on_b=force * self._physics_dt,
            physics_dt=self._physics_dt,
            truncated=any(snapshot.truncated for snapshot in snapshots),
            separation=separation,
            friction=friction,
            collider_a=collider_a,
            collider_b=collider_b,
        )

    def _require_body_snapshot(self, env: int) -> _EnvBodySnapshot:
        if env in self._stale:
            raise BackendInvariantError(
                f"contact body snapshot for env {env} is stale; call step or "
                f"on_reset([{env}]) before reading"
            )
        snapshot = self._body_snapshots.get(env)
        if snapshot is None:
            raise BackendInvariantError(
                f"contact body snapshot for env {env} is unavailable; call step or "
                f"on_reset([{env}]) before reading"
            )
        return snapshot

    def _require_point_snapshot(self, env: int) -> _EnvContactSnapshot:
        if env in self._stale:
            raise BackendInvariantError(
                f"contact point snapshot for env {env} is stale; call step or "
                f"on_reset([{env}]) before reading"
            )
        snapshot = self._snapshots.get(env)
        if snapshot is None:
            raise BackendInvariantError(
                f"contact point snapshot for env {env} is unavailable; call step or "
                f"on_reset([{env}]) before reading"
            )
        return snapshot

    def _scan_env(
        self, data: mujoco.MjData
    ) -> tuple[_EnvBodySnapshot | None, _EnvContactSnapshot | None]:
        """Scan one env's contact buffer once for the requested levels."""
        body_info = self._config.body_info
        point_info = self._config.point_info
        detail = self._config.point_detail
        max_points = self._config.max_points
        active = np.zeros(len(self._bodies), dtype=np.bool_) if body_info else None
        net_force = np.zeros((len(self._bodies), 3), dtype=np.float64) if body_info else None
        point_ids: list[int] = []
        body_a: list[str] = []
        body_b: list[str] = []
        position: list[NDArray[np.float64]] = []
        normal: list[NDArray[np.float64]] = []
        force: list[NDArray[np.float64]] = []
        separation: list[float] = []
        friction: list[NDArray[np.float64]] = []
        collider_a: list[str | None] = []
        collider_b: list[str | None] = []
        truncated = False
        for index in range(int(data.ncon)):
            geom_a = int(data.contact.geom[index, 0])
            geom_b = int(data.contact.geom[index, 1])
            body_a_id = int(self._model.geom_bodyid[geom_a])
            body_b_id = int(self._model.geom_bodyid[geom_b])
            frame = self._contact_frame(data, index)
            local = self._local_force(data, index)
            contact_force = np.asarray(frame.T @ local[:3], dtype=np.float64)
            if active is not None and net_force is not None:
                column = self._body_column.get(body_b_id)
                if column is not None:
                    net_force[column] += contact_force
                    active[column] = True
                column = self._body_column.get(body_a_id)
                if column is not None:
                    net_force[column] -= contact_force
                    active[column] = True
            if not point_info or not self._passes_filter(body_a_id, body_b_id):
                continue
            if max_points is not None and len(point_ids) >= max_points:
                truncated = True
                continue
            point_ids.append(index)
            body_a.append(self._body_id_to_name[body_a_id])
            body_b.append(self._body_id_to_name[body_b_id])
            position.append(np.asarray(data.contact.pos[index], dtype=np.float64).copy())
            normal.append(frame[0].copy())
            force.append(contact_force)
            if detail:
                separation.append(float(data.contact.dist[index]))
                tangent = np.array([0.0, local[1], local[2]], dtype=np.float64)
                friction.append(np.asarray(frame.T @ tangent, dtype=np.float64))
                collider_a.append(self._geom_names[geom_a])
                collider_b.append(self._geom_names[geom_b])
        body_snapshot = (
            _EnvBodySnapshot(active=active, force=net_force)
            if active is not None and net_force is not None
            else None
        )
        point_snapshot = (
            _EnvContactSnapshot(
                point_id=np.asarray(point_ids, dtype=np.int64),
                body_a=tuple(body_a),
                body_b=tuple(body_b),
                position=_stack_rows(position),
                normal_a_to_b=_stack_rows(normal),
                force_on_b=_stack_rows(force),
                separation=(np.asarray(separation, dtype=np.float64) if detail else None),
                friction=(_stack_rows(friction) if detail else None),
                collider_a=(tuple(collider_a) if detail else None),
                collider_b=(tuple(collider_b) if detail else None),
                truncated=truncated,
            )
            if point_info
            else None
        )
        return body_snapshot, point_snapshot

    def _passes_filter(self, body_a_id: int, body_b_id: int) -> bool:
        if self._filter_ids is None:
            return True
        if self._config.body_match == "both":
            return body_a_id in self._filter_ids and body_b_id in self._filter_ids
        return body_a_id in self._filter_ids or body_b_id in self._filter_ids

    def _contact_frame(self, data: mujoco.MjData, index: int) -> NDArray[np.float64]:
        return np.asarray(data.contact.frame[index], dtype=np.float64).reshape(3, 3)

    def _local_force(self, data: mujoco.MjData, index: int) -> NDArray[np.float64]:
        local = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(self._model, data, index, local)
        return local
