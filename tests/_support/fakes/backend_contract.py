"""Deterministic, pure-numpy fake backend for the neutral contract.

This fake proves the :mod:`unigym.backend_contract` surface and conformance
suite without MuJoCo, IsaacLab, MuJoCo Warp, torch, assets, network or a GPU.
It is intentionally not a physics engine: joints integrate a held actuator
target and derived reads are simple deterministic functions of that state.

It implements the required joint/root/body/site/COM reads, the joint/root/
actuator writes and the ``step``/``on_reset``/``close`` lifecycle.  It does not
implement camera, contact, jacobian, geometry or model-edit capabilities, so a
capabilities object that turns any of them on is rejected at construction rather
than silently half-supported.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract import (
    Backend,
    BackendArticulation,
    BackendCapabilities,
    BackendClosedError,
    BackendInvariantError,
    BackendProp,
    BackendScene,
    BackendSettings,
    CameraFrame,
    CapabilityNotSupported,
    ContactManifold,
    EnvIds,
    InvalidBackendRequest,
    PropDescription,
    PropKind,
    SceneDescription,
    SceneEntity,
    UnknownEntityError,
    normalize_env_ids,
)
from unigym.backend_contract._validation import (
    require_matrix,
    require_model_fields,
    require_name,
    require_names,
    require_optional_names,
    require_quaternion_rows,
)

ARTICULATION_NAME = "arm"
PROP_NAME = "ball"
JOINTED_PROP_NAME = "drawer"
JOINT_NAMES = ("shoulder", "elbow")
JOINTED_PROP_JOINTS = ("drawer_slide",)
ARTICULATION_BODIES = ("base", "tip")
ARTICULATION_SITES = ("ee",)
PROP_BODIES = ("ball",)
JOINTED_PROP_BODIES = ("drawer",)

_UNSUPPORTED_CAPABILITIES = (
    "camera_read",
    "contact_read",
    "jacobian_read",
    "geometry_read",
    "model_edit",
    "native_handle",
)


class FakeArticulation(BackendArticulation):
    """Declared-order articulation descriptor for the fake arm."""

    def __init__(
        self,
        *,
        joint_names: tuple[str, ...] = JOINT_NAMES,
    ) -> None:
        self._joint_names = joint_names
        self._index = {name: index for index, name in enumerate(joint_names)}
        self._default_joint_positions = np.zeros(len(joint_names), dtype=np.float64)
        self._limits = (
            np.full(len(joint_names), -np.pi, dtype=np.float64),
            np.full(len(joint_names), np.pi, dtype=np.float64),
        )

    @property
    def name(self) -> str:
        return ARTICULATION_NAME

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def root_body(self) -> str | None:
        return "base"

    @property
    def default_joint_positions(self) -> NDArray[np.float64]:
        return self._default_joint_positions.copy()

    @property
    def joint_limits(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        return self._limits[0].copy(), self._limits[1].copy()

    def resolve_joint_indices(self, names: Sequence[str]) -> NDArray[np.int64]:
        missing = [name for name in names if name not in self._index]
        if missing:
            raise UnknownEntityError(
                entity_kind="joint",
                name=missing[0],
                available=self._joint_names,
            )
        return np.array([self._index[name] for name in names], dtype=np.int64)

    def to_joint_vector(self, values: Mapping[str, float]) -> NDArray[np.float64]:
        unknown = [name for name in values if name not in self._index]
        if unknown:
            raise UnknownEntityError(
                entity_kind="joint",
                name=unknown[0],
                available=self._joint_names,
            )
        vector = np.zeros(len(self._joint_names), dtype=np.float64)
        for name, value in values.items():
            vector[self._index[name]] = float(value)
        return vector

    def from_joint_vector(self, vector: NDArray[np.float64]) -> dict[str, float]:
        if vector.shape != (len(self._joint_names),):
            raise InvalidBackendRequest(
                field="vector",
                expected=f"shape ({len(self._joint_names)},)",
                actual=f"shape {vector.shape!r}",
            )
        return {name: float(vector[index]) for index, name in enumerate(self._joint_names)}


class FakeProp(BackendProp):
    """Frozen descriptor for one fake prop, rigid or jointed."""

    def __init__(
        self,
        *,
        name: str = PROP_NAME,
        kind: PropKind = "sphere",
        is_free: bool = True,
        body_names: tuple[str, ...] = PROP_BODIES,
        joint_names: tuple[str, ...] = (),
    ) -> None:
        self._name = name
        self._kind = kind
        self._is_free = is_free
        self._body_names = body_names
        self._joint_names = joint_names

    @property
    def name(self) -> str:
        return self._name

    @property
    def kind(self) -> PropKind:
        return self._kind

    @property
    def is_free(self) -> bool:
        return self._is_free

    @property
    def body_names(self) -> tuple[str, ...]:
        return self._body_names

    @property
    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return ()

    def resolve_joint_indices(self, names: Sequence[str]) -> NDArray[np.int64]:
        index = {name: position for position, name in enumerate(self._joint_names)}
        missing = [name for name in names if name not in index]
        if missing:
            raise UnknownEntityError(
                entity_kind="joint",
                name=missing[0],
                available=self._joint_names,
            )
        return np.array([index[name] for name in names], dtype=np.int64)

    def describe(self) -> PropDescription:
        return PropDescription(
            name=self._name,
            kind=self._kind,
            is_free=self._is_free,
            body_names=self._body_names,
            joint_names=self._joint_names,
            actuator_names=(),
        )


class FakeScene(BackendScene):
    """Pure inventory with one arm articulation and one rigid plus one jointed prop."""

    def __init__(self, *, has_props: bool = True) -> None:
        self._has_props = has_props

    @property
    def name(self) -> str:
        return "fake"

    def articulations(self) -> tuple[str, ...]:
        return (ARTICULATION_NAME,)

    def props(self) -> tuple[str, ...]:
        return (PROP_NAME, JOINTED_PROP_NAME) if self._has_props else ()

    def _require_owner(self, articulation: str | None, prop: str | None) -> None:
        if articulation is not None and prop is not None:
            raise InvalidBackendRequest(
                field="owner",
                expected="one of articulation or prop",
                actual="both articulation and prop",
            )
        if articulation is not None and articulation != ARTICULATION_NAME:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=articulation,
                available=(ARTICULATION_NAME,),
            )
        if prop is not None and prop not in self.props():
            raise UnknownEntityError(
                entity_kind="prop",
                name=prop,
                available=self.props(),
            )

    def bodies(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        self._require_owner(articulation, prop)
        if articulation is not None:
            return ARTICULATION_BODIES
        if prop == JOINTED_PROP_NAME:
            return JOINTED_PROP_BODIES
        if prop is not None:
            return PROP_BODIES
        bodies = ARTICULATION_BODIES
        if self._has_props:
            bodies += PROP_BODIES + JOINTED_PROP_BODIES
        return bodies

    def sites(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        self._require_owner(articulation, prop)
        if articulation is not None:
            return ARTICULATION_SITES
        if prop is not None:
            return ()
        return ARTICULATION_SITES

    def geoms(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        self._require_owner(articulation, prop)
        return ()

    def cameras(self) -> tuple[str, ...]:
        return ()

    def contact_groups(self) -> tuple[str, ...]:
        return ()

    def describes(self) -> SceneDescription:
        entities = [
            SceneEntity(ARTICULATION_NAME, "articulation", None),
            *(SceneEntity(body, "body", ARTICULATION_NAME) for body in ARTICULATION_BODIES),
            *(SceneEntity(site, "site", ARTICULATION_NAME) for site in ARTICULATION_SITES),
        ]
        if self._has_props:
            entities.append(SceneEntity(PROP_NAME, "prop", None))
            entities.extend(SceneEntity(body, "body", PROP_NAME) for body in PROP_BODIES)
            entities.append(SceneEntity(JOINTED_PROP_NAME, "prop", None))
            entities.extend(
                SceneEntity(body, "body", JOINTED_PROP_NAME) for body in JOINTED_PROP_BODIES
            )
        return SceneDescription(name="fake", entities=tuple(entities))


class FakeSceneBackend(Backend):
    """Pure-numpy deterministic backend used by the conformance suite."""

    def __init__(
        self,
        num_envs: int = 1,
        capabilities: BackendCapabilities | None = None,
        *,
        step_hook: Callable[[], None] | None = None,
    ) -> None:
        if capabilities is None:
            capabilities = BackendCapabilities(
                multi_env=True,
                state_write=True,
                native_position_control=True,
                native_velocity_control=True,
                native_torque_control=True,
                soft_torque_control=True,
                props=True,
            )
        unsupported = [
            name for name in _UNSUPPORTED_CAPABILITIES if getattr(capabilities, name) is True
        ]
        if unsupported:
            raise BackendInvariantError(
                f"fake backend does not implement capabilities {unsupported!r}"
            )
        self._settings = BackendSettings("fake", num_envs, 0.01)
        if not capabilities.multi_env and num_envs != 1:
            raise BackendInvariantError(f"multi_env=False requires num_envs == 1, got {num_envs!r}")
        self._capabilities = capabilities
        self._scene = FakeScene(has_props=capabilities.props)
        self._articulation = FakeArticulation()
        self._prop = FakeProp()
        self._jointed_prop = FakeProp(
            name=JOINTED_PROP_NAME,
            kind="articulation",
            is_free=False,
            body_names=JOINTED_PROP_BODIES,
            joint_names=JOINTED_PROP_JOINTS,
        )
        self._articulations = MappingProxyType({ARTICULATION_NAME: self._articulation})
        props = {PROP_NAME: self._prop, JOINTED_PROP_NAME: self._jointed_prop}
        self._props = MappingProxyType(props if capabilities.props else {})
        joint_count = len(JOINT_NAMES)
        self._q = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._qd = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._prop_q = {
            PROP_NAME: np.zeros((num_envs, 0), dtype=np.float64),
            JOINTED_PROP_NAME: np.zeros((num_envs, len(JOINTED_PROP_JOINTS)), dtype=np.float64),
        }
        self._prop_qd = {
            PROP_NAME: np.zeros((num_envs, 0), dtype=np.float64),
            JOINTED_PROP_NAME: np.zeros((num_envs, len(JOINTED_PROP_JOINTS)), dtype=np.float64),
        }
        self._root_position = np.zeros((num_envs, 3), dtype=np.float64)
        self._root_quaternion = np.zeros((num_envs, 4), dtype=np.float64)
        self._root_quaternion[:, 0] = 1.0
        self._root_linear = np.zeros((num_envs, 3), dtype=np.float64)
        self._root_angular = np.zeros((num_envs, 3), dtype=np.float64)
        self._native_position = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._native_velocity = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._native_torque = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._soft_torque = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._stale = np.zeros(num_envs, dtype=bool)
        self._closed = False
        self._stepping = False
        self._step_count = 0
        self._contact_cache_epoch = 0
        self._step_hook = step_hook

    @property
    def capabilities(self) -> BackendCapabilities:
        return self._capabilities

    @property
    def settings(self) -> BackendSettings:
        return self._settings

    @property
    def scene(self) -> BackendScene:
        return self._scene

    @property
    def articulations(self) -> Mapping[str, BackendArticulation]:
        return self._articulations

    @property
    def props(self) -> Mapping[str, BackendProp]:
        return self._props

    @property
    def step_count(self) -> int:
        """The number of engine substeps the fake has advanced (test aid)."""
        return self._step_count

    @property
    def contact_cache_epoch(self) -> int:
        """A monotonically increasing fake transient counter cleared by reset."""
        return self._contact_cache_epoch

    def has_stale_state(self, env_ids: EnvIds | Sequence[int] | None = None) -> bool:
        """Report whether any selected env has derived state older than a write."""
        ids = self._normalize(env_ids)
        return bool(self._stale[ids].any())

    def _ensure_open(self) -> None:
        if self._closed:
            raise BackendClosedError(self._settings.name)

    def _normalize(self, env_ids: EnvIds | Sequence[int] | None) -> EnvIds:
        """Normalize one request against this fake's env mode."""
        return normalize_env_ids(
            env_ids,
            self._settings.num_envs,
            multi_env=self._capabilities.multi_env,
        )

    def _require_capability(self, enabled: bool, *, capability: str, kind: str) -> None:
        if enabled is not True:
            raise CapabilityNotSupported(
                backend=self._settings.name,
                capability=capability,
                kind=kind,
            )

    def _require_articulation(self, name: str) -> FakeArticulation:
        require_name(name, field="articulation")
        if name not in self._articulations:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=name,
                available=tuple(self._articulations),
            )
        return self._articulations[name]

    def _require_prop(self, name: str) -> FakeProp:
        require_name(name, field="prop")
        if name not in self._props:
            raise UnknownEntityError(
                entity_kind="prop",
                name=name,
                available=tuple(self._props),
            )
        return self._props[name]

    def _require_owner(self, name: str) -> tuple[str, str]:
        require_name(name, field="name")
        if name in self._articulations:
            return "articulation", name
        if name in self._props:
            return "prop", name
        available = tuple(self._articulations) + tuple(self._props)
        raise UnknownEntityError(
            entity_kind="entity",
            name=name,
            available=available,
        )

    def _owner_bodies(self, kind: str, owner: str) -> tuple[str, ...]:
        if kind == "articulation":
            return self._scene.bodies(articulation=owner)
        return self._scene.bodies(prop=owner)

    def _owner_sites(self, kind: str, owner: str) -> tuple[str, ...]:
        if kind == "articulation":
            return self._scene.sites(articulation=owner)
        return self._scene.sites(prop=owner)

    def _body_position(self, ids: EnvIds, kind: str, owner: str, body: str) -> NDArray[np.float64]:
        position = np.array(self._root_position[ids], dtype=np.float64, copy=True, order="C")
        if kind == "articulation" and body == "tip":
            q = self._q[ids]
            lateral = 0.1 * (q[:, 0] + q[:, 1])
            position[:, 0] += lateral
            position[:, 2] += 1.0
        return position

    def _body_quaternion(self, ids: EnvIds) -> NDArray[np.float64]:
        return np.array(self._root_quaternion[ids], dtype=np.float64, copy=True, order="C")

    def read_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        descriptor = self._require_articulation(articulation)
        return self._read_joint_state(ids, descriptor, self._q, self._qd, joint_names)

    def read_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        descriptor = self._require_prop(prop)
        return self._read_joint_state(
            ids,
            descriptor,
            self._prop_q[prop],
            self._prop_qd[prop],
            joint_names,
        )

    def _read_joint_state(
        self,
        ids: EnvIds,
        descriptor: FakeArticulation | FakeProp,
        position_data: NDArray[np.float64],
        velocity_data: NDArray[np.float64],
        joint_names: Sequence[str] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        names = require_optional_names(joint_names, field="joint_names")
        if names is None:
            columns = np.arange(len(descriptor.joint_names), dtype=np.int64)
        else:
            columns = descriptor.resolve_joint_indices(names)
        position = np.ascontiguousarray(position_data[np.ix_(ids, columns)], dtype=np.float64)
        velocity = np.ascontiguousarray(velocity_data[np.ix_(ids, columns)], dtype=np.float64)
        return position, velocity

    def read_root_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        owner_kind, owner = self._require_owner(name)
        if owner_kind == "prop" and not self._props[owner].is_free:
            raise InvalidBackendRequest(
                field="name",
                expected="an articulation or free prop",
                actual=owner,
            )
        return (
            np.array(self._root_position[ids], copy=True, order="C"),
            np.array(self._root_quaternion[ids], copy=True, order="C"),
            np.array(self._root_linear[ids], copy=True, order="C"),
            np.array(self._root_angular[ids], copy=True, order="C"),
        )

    def read_body_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        body: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        owner_kind, owner = self._require_owner(name)
        body_name = require_name(body, field="body")
        available = self._owner_bodies(owner_kind, owner)
        if body_name not in available:
            raise UnknownEntityError(
                entity_kind="body",
                name=body_name,
                available=available,
            )
        return (
            self._body_position(ids, owner_kind, owner, body_name),
            self._body_quaternion(ids),
        )

    def read_site_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        site: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        owner_kind, owner = self._require_owner(name)
        site_name = require_name(site, field="site")
        available = self._owner_sites(owner_kind, owner)
        if site_name not in available:
            raise UnknownEntityError(
                entity_kind="site",
                name=site_name,
                available=available,
            )
        return (
            self._body_position(ids, owner_kind, owner, "tip"),
            self._body_quaternion(ids),
        )

    def read_com_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        owner_kind, owner = self._require_owner(name)
        bodies = self._owner_bodies(owner_kind, owner)
        positions = np.stack(
            [self._body_position(ids, owner_kind, owner, body) for body in bodies],
            axis=0,
        )
        com = np.ascontiguousarray(positions.mean(axis=0), dtype=np.float64)
        return com, np.array(self._root_linear[ids], copy=True, order="C")

    def read_camera_frame(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        camera: str,
    ) -> CameraFrame:
        self._ensure_open()
        self._normalize(env_ids)
        require_name(camera, field="camera")
        self._require_capability(
            self._capabilities.camera_read,
            capability="camera_read",
            kind="camera_frame",
        )
        raise BackendInvariantError("fake backend does not implement camera frames")

    def read_contact_manifold(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        group: str,
    ) -> ContactManifold:
        self._ensure_open()
        self._normalize(env_ids)
        require_name(group, field="group")
        self._require_capability(
            self._capabilities.contact_read,
            capability="contact_read",
            kind="contact_manifold",
        )
        raise BackendInvariantError("fake backend does not implement contacts")

    def read_jacobian(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        name: str,
    ) -> NDArray[np.float64]:
        self._ensure_open()
        self._normalize(env_ids)
        require_name(articulation, field="articulation")
        require_name(name, field="name")
        self._require_capability(
            self._capabilities.jacobian_read,
            capability="jacobian_read",
            kind="jacobian",
        )
        raise BackendInvariantError("fake backend does not implement jacobians")

    def read_geometry_aabb(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> NDArray[np.float64]:
        self._ensure_open()
        self._normalize(env_ids)
        require_name(name, field="name")
        self._require_capability(
            self._capabilities.geometry_read,
            capability="geometry_read",
            kind="geometry_aabb",
        )
        raise BackendInvariantError("fake backend does not implement geometry")

    def read_geometry_distance(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        other: str,
    ) -> NDArray[np.float64]:
        self._ensure_open()
        self._normalize(env_ids)
        require_name(name, field="name")
        require_name(other, field="other")
        self._require_capability(
            self._capabilities.geometry_read,
            capability="geometry_read",
            kind="geometry_distance",
        )
        raise BackendInvariantError("fake backend does not implement geometry")

    def write_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        self._ensure_open()
        ids = self._normalize(env_ids)
        descriptor = self._require_articulation(articulation)
        self._write_joint_state(ids, descriptor, self._q, self._qd, joint_names, position, velocity)

    def write_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        self._ensure_open()
        ids = self._normalize(env_ids)
        descriptor = self._require_prop(prop)
        self._write_joint_state(
            ids,
            descriptor,
            self._prop_q[prop],
            self._prop_qd[prop],
            joint_names,
            position,
            velocity,
        )

    def _write_joint_state(
        self,
        ids: EnvIds,
        descriptor: FakeArticulation | FakeProp,
        position_data: NDArray[np.float64],
        velocity_data: NDArray[np.float64],
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None,
    ) -> None:
        names = require_names(joint_names, field="joint_names")
        columns = descriptor.resolve_joint_indices(names)
        rows = int(ids.shape[0])
        require_matrix(position, field="position", rows=rows, columns=len(names))
        if velocity is not None:
            require_matrix(velocity, field="velocity", rows=rows, columns=len(names))
        self._require_capability(
            self._capabilities.state_write,
            capability="state_write",
            kind="joint_state",
        )
        for row, env in enumerate(ids.tolist()):
            position_data[env, columns] = position[row]
            if velocity is not None:
                velocity_data[env, columns] = velocity[row]
        self._stale[ids] = True

    def write_root_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        position: NDArray[np.float64],
        quaternion_wxyz: NDArray[np.float64],
        linear_velocity: NDArray[np.float64],
        angular_velocity: NDArray[np.float64],
    ) -> None:
        self._ensure_open()
        ids = self._normalize(env_ids)
        owner_kind, owner = self._require_owner(name)
        if owner_kind == "prop" and not self._props[owner].is_free:
            raise InvalidBackendRequest(
                field="name",
                expected="an articulation or free prop",
                actual=owner,
            )
        rows = int(ids.shape[0])
        require_matrix(position, field="position", rows=rows, columns=3)
        require_matrix(
            quaternion_wxyz,
            field="quaternion_wxyz",
            rows=rows,
            columns=4,
        )
        require_quaternion_rows(quaternion_wxyz, field="quaternion_wxyz")
        require_matrix(
            linear_velocity,
            field="linear_velocity",
            rows=rows,
            columns=3,
        )
        require_matrix(
            angular_velocity,
            field="angular_velocity",
            rows=rows,
            columns=3,
        )
        self._require_capability(
            self._capabilities.state_write,
            capability="state_write",
            kind="root_state",
        )
        for row, env in enumerate(ids.tolist()):
            self._root_position[env] = position[row]
            quaternion = quaternion_wxyz[row]
            self._root_quaternion[env] = quaternion / np.linalg.norm(quaternion)
            self._root_linear[env] = linear_velocity[row]
            self._root_angular[env] = angular_velocity[row]
        self._stale[ids] = True

    def _prepare_joint_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        values: NDArray[np.float64],
        *,
        field: str,
        capability: str,
        request_kind: str,
        enabled: bool,
    ) -> tuple[EnvIds, NDArray[np.int64], int]:
        self._ensure_open()
        ids = self._normalize(env_ids)
        descriptor = self._require_articulation(articulation)
        names = require_names(joint_names, field="joint_names")
        columns = descriptor.resolve_joint_indices(names)
        rows = int(ids.shape[0])
        require_matrix(values, field=field, rows=rows, columns=len(names))
        self._require_capability(enabled, capability=capability, kind=request_kind)
        return ids, columns, rows

    def _write_joint_target(
        self,
        buffer: NDArray[np.float64],
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
        *,
        field: str,
        capability: str,
        request_kind: str,
        enabled: bool,
    ) -> None:
        ids, columns, _rows = self._prepare_joint_target(
            env_ids,
            articulation,
            joint_names,
            target,
            field=field,
            capability=capability,
            request_kind=request_kind,
            enabled=enabled,
        )
        for row, env in enumerate(ids.tolist()):
            buffer[env, columns] = target[row]

    def write_native_joint_position_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        self._write_joint_target(
            self._native_position,
            env_ids,
            articulation,
            joint_names,
            target,
            field="target",
            capability="native_position_control",
            request_kind="joint_position_target",
            enabled=self._capabilities.native_position_control,
        )

    def write_native_joint_velocity_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        self._write_joint_target(
            self._native_velocity,
            env_ids,
            articulation,
            joint_names,
            target,
            field="target",
            capability="native_velocity_control",
            request_kind="joint_velocity_target",
            enabled=self._capabilities.native_velocity_control,
        )

    def write_native_joint_torque_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        self._write_joint_target(
            self._native_torque,
            env_ids,
            articulation,
            joint_names,
            target,
            field="target",
            capability="native_torque_control",
            request_kind="joint_torque_target",
            enabled=self._capabilities.native_torque_control,
        )

    def write_soft_joint_torque(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: NDArray[np.float64],
    ) -> None:
        self._write_joint_target(
            self._soft_torque,
            env_ids,
            articulation,
            joint_names,
            torque,
            field="torque",
            capability="soft_torque_control",
            request_kind="joint_torque",
            enabled=self._capabilities.soft_torque_control,
        )

    def write_model_parameter(
        self,
        name: str,
        fields: Mapping[str, float | NDArray[np.float64]],
    ) -> None:
        self._ensure_open()
        require_name(name, field="name")
        require_model_fields(fields)
        self._require_capability(
            self._capabilities.model_edit,
            capability="model_edit",
            kind="model_parameter",
        )
        raise BackendInvariantError("fake backend does not implement model edits")

    def step(self, steps: int = 1) -> None:
        self._ensure_open()
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise InvalidBackendRequest(
                field="steps",
                expected="a non-negative int",
                actual=repr(steps),
            )
        if steps == 0:
            return
        if self._stepping:
            raise BackendInvariantError(f"re-entrant step on backend {self._settings.name!r}")
        self._stepping = True
        try:
            if self._step_hook is not None:
                self._step_hook()
            dt = self._settings.physics_dt
            for _ in range(steps):
                self._q = np.ascontiguousarray(
                    self._q
                    + (self._native_velocity + self._native_torque + self._soft_torque) * dt,
                    dtype=np.float64,
                )
            self._step_count += steps
            self._contact_cache_epoch += steps
            self._stale[:] = False
        finally:
            self._stepping = False

    def on_reset(self, env_ids: EnvIds) -> None:
        self._ensure_open()
        ids = self._normalize(env_ids)
        if ids.size == 0:
            return
        self._native_position[ids] = 0.0
        self._native_velocity[ids] = 0.0
        self._native_torque[ids] = 0.0
        self._soft_torque[ids] = 0.0
        self._stale[ids] = False
        self._contact_cache_epoch = 0

    def close(self) -> None:
        self._closed = True


def make_backend(
    num_envs: int = 1,
    capabilities: BackendCapabilities | None = None,
    *,
    step_hook: Callable[[], None] | None = None,
) -> FakeSceneBackend:
    """Construct a fake backend for a parametrized conformance case."""
    return FakeSceneBackend(
        num_envs=num_envs,
        capabilities=capabilities,
        step_hook=step_hook,
    )
