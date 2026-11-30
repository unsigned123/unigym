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
    ActuatorTargetWrite,
    Backend,
    BackendArticulation,
    BackendCapabilities,
    BackendClosedError,
    BackendInvariantError,
    BackendProp,
    BackendScene,
    BackendSettings,
    CapabilityNotSupported,
    EnvIds,
    InvalidBackendRequest,
    JointStateWrite,
    PropDescription,
    PropKind,
    ReadKind,
    ReadRequest,
    ReadResult,
    RootStateWrite,
    SceneDescription,
    SceneEntity,
    UnknownEntityError,
    WriteKind,
    WriteReceipt,
    WriteRequest,
    normalize_env_ids,
    validate_read_result,
    validate_write_request,
)

ARTICULATION_NAME = "arm"
PROP_NAME = "ball"
JOINT_NAMES = ("shoulder", "elbow")
ACTUATOR_NAMES = ("motor",)
ARTICULATION_BODIES = ("base", "tip")
ARTICULATION_SITES = ("ee",)
PROP_BODIES = ("ball",)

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
        actuator_names: tuple[str, ...] = ACTUATOR_NAMES,
    ) -> None:
        self._joint_names = joint_names
        self._actuator_names = actuator_names
        self._index = {name: index for index, name in enumerate(joint_names)}
        self._q0 = np.zeros(len(joint_names), dtype=np.float64)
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
    def actuator_names(self) -> tuple[str, ...]:
        return self._actuator_names

    @property
    def root_body(self) -> str | None:
        return "base"

    @property
    def q0(self) -> NDArray[np.float64]:
        return self._q0.copy()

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
    """Frozen descriptor for the fake free sphere prop."""

    @property
    def name(self) -> str:
        return PROP_NAME

    @property
    def kind(self) -> PropKind:
        return "sphere"

    @property
    def is_free(self) -> bool:
        return True

    @property
    def body_names(self) -> tuple[str, ...]:
        return PROP_BODIES

    @property
    def joint_names(self) -> tuple[str, ...]:
        return ()

    @property
    def actuator_names(self) -> tuple[str, ...]:
        return ()

    def describe(self) -> PropDescription:
        return PropDescription(
            name=PROP_NAME,
            kind="sphere",
            is_free=True,
            body_names=PROP_BODIES,
            joint_names=(),
            actuator_names=(),
        )


class FakeScene(BackendScene):
    """Pure inventory with one arm articulation and one free ball prop."""

    def __init__(self, num_envs: int, *, has_props: bool = True) -> None:
        self._num_envs = num_envs
        self._has_props = has_props

    @property
    def name(self) -> str:
        return "fake"

    @property
    def num_envs(self) -> int:
        return self._num_envs

    def articulations(self) -> tuple[str, ...]:
        return (ARTICULATION_NAME,)

    def props(self) -> tuple[str, ...]:
        return (PROP_NAME,) if self._has_props else ()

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
        if prop is not None and (not self._has_props or prop != PROP_NAME):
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
        if prop is not None:
            return PROP_BODIES
        bodies = ARTICULATION_BODIES + (PROP_BODIES if self._has_props else ())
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
        return SceneDescription(name="fake", entities=tuple(entities))


_READ_CAPABILITY: Mapping[ReadKind, str] = MappingProxyType(
    {
        ReadKind.CAMERA_FRAME: "camera_read",
        ReadKind.CONTACT_MANIFOLD: "contact_read",
        ReadKind.JACOBIAN: "jacobian_read",
        ReadKind.GEOMETRY: "geometry_read",
    }
)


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
        self._capabilities = capabilities
        self._scene = FakeScene(num_envs, has_props=capabilities.props)
        self._articulation = FakeArticulation()
        self._prop = FakeProp()
        self._articulations = MappingProxyType({ARTICULATION_NAME: self._articulation})
        self._props = MappingProxyType({PROP_NAME: self._prop} if capabilities.props else {})
        joint_count = len(JOINT_NAMES)
        actuator_count = len(ACTUATOR_NAMES)
        self._q = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._qd = np.zeros((num_envs, joint_count), dtype=np.float64)
        self._root_position = np.zeros((num_envs, 3), dtype=np.float64)
        self._root_quaternion = np.zeros((num_envs, 4), dtype=np.float64)
        self._root_quaternion[:, 0] = 1.0
        self._root_linear = np.zeros((num_envs, 3), dtype=np.float64)
        self._root_angular = np.zeros((num_envs, 3), dtype=np.float64)
        self._actuator_target = np.zeros((num_envs, actuator_count), dtype=np.float64)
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

    def _ensure_open(self) -> None:
        if self._closed:
            raise BackendClosedError(self._settings.name)

    def _require_articulation(self, name: str | None) -> BackendArticulation:
        if name is None:
            raise InvalidBackendRequest(
                field="target",
                expected="an articulation name",
                actual="None",
            )
        if name not in self._articulations:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=name,
                available=tuple(self._articulations),
            )
        return self._articulations[name]

    def _require_owner(self, name: str | None) -> tuple[str, str]:
        if name is None:
            raise InvalidBackendRequest(
                field="target",
                expected="an articulation or prop name",
                actual="None",
            )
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

    def _gate_read(self, kind: ReadKind) -> None:
        capability = _READ_CAPABILITY.get(kind)
        if capability is None:
            return
        if getattr(self._capabilities, capability) is not True:
            raise CapabilityNotSupported(
                backend=self._settings.name,
                capability=capability,
                kind=kind.value,
            )

    def read(self, request: ReadRequest) -> ReadResult:
        self._ensure_open()
        if not isinstance(request, ReadRequest):
            raise InvalidBackendRequest(
                field="request",
                expected="a ReadRequest",
                actual=type(request).__name__,
            )
        kind = request.kind
        if not isinstance(kind, ReadKind):
            raise InvalidBackendRequest(
                field="kind",
                expected="a ReadKind",
                actual=repr(kind),
            )
        ids = normalize_env_ids(request.env_ids, self._settings.num_envs)
        self._gate_read(kind)
        values: dict[str, NDArray[np.float64] | NDArray[np.uint8]]
        meta: dict[str, bool]
        if kind is ReadKind.JOINT_STATE:
            articulation = self._require_articulation(request.target)
            if request.fields:
                columns = articulation.resolve_joint_indices(request.fields)
            else:
                columns = np.arange(len(articulation.joint_names), dtype=np.int64)
            values = {
                "position": np.ascontiguousarray(self._q[np.ix_(ids, columns)], dtype=np.float64),
                "velocity": np.ascontiguousarray(self._qd[np.ix_(ids, columns)], dtype=np.float64),
            }
            meta = {"stale": False}
        elif kind is ReadKind.ROOT_STATE:
            owner_kind, owner = self._require_owner(request.target)
            if request.fields:
                raise InvalidBackendRequest(
                    field="fields",
                    expected="an empty tuple for root_state",
                    actual=repr(request.fields),
                )
            if owner_kind == "prop" and not self._props[owner].is_free:
                raise InvalidBackendRequest(
                    field="target",
                    expected="an articulation or free prop",
                    actual=owner,
                )
            values = {
                "position": np.array(self._root_position[ids], copy=True, order="C"),
                "quaternion_wxyz": np.array(self._root_quaternion[ids], copy=True, order="C"),
                "linear_velocity": np.array(self._root_linear[ids], copy=True, order="C"),
                "angular_velocity": np.array(self._root_angular[ids], copy=True, order="C"),
            }
            meta = {"stale": False}
        elif kind is ReadKind.BODY_POSE:
            owner_kind, owner = self._require_owner(request.target)
            if len(request.fields) != 1:
                raise InvalidBackendRequest(
                    field="fields",
                    expected="exactly one body name",
                    actual=repr(request.fields),
                )
            body = request.fields[0]
            available = self._owner_bodies(owner_kind, owner)
            if body not in available:
                raise UnknownEntityError(
                    entity_kind="body",
                    name=body,
                    available=available,
                )
            values = {
                "position": self._body_position(ids, owner_kind, owner, body),
                "quaternion_wxyz": self._body_quaternion(ids),
            }
            meta = {"stale": bool(self._stale[ids].any())}
        elif kind is ReadKind.SITE_POSE:
            owner_kind, owner = self._require_owner(request.target)
            if len(request.fields) != 1:
                raise InvalidBackendRequest(
                    field="fields",
                    expected="exactly one site name",
                    actual=repr(request.fields),
                )
            site = request.fields[0]
            available = self._owner_sites(owner_kind, owner)
            if site not in available:
                raise UnknownEntityError(
                    entity_kind="site",
                    name=site,
                    available=available,
                )
            values = {
                "position": self._body_position(ids, owner_kind, owner, "tip"),
                "quaternion_wxyz": self._body_quaternion(ids),
            }
            meta = {"stale": bool(self._stale[ids].any())}
        elif kind is ReadKind.COM_STATE:
            owner_kind, owner = self._require_owner(request.target)
            if request.fields:
                raise InvalidBackendRequest(
                    field="fields",
                    expected="an empty tuple for com_state",
                    actual=repr(request.fields),
                )
            bodies = self._owner_bodies(owner_kind, owner)
            positions = np.stack(
                [self._body_position(ids, owner_kind, owner, body) for body in bodies],
                axis=0,
            )
            com = np.ascontiguousarray(positions.mean(axis=0), dtype=np.float64)
            values = {
                "position": com,
                "linear_velocity": np.array(self._root_linear[ids], copy=True, order="C"),
            }
            meta = {"stale": bool(self._stale[ids].any())}
        else:
            raise CapabilityNotSupported(
                backend=self._settings.name,
                capability=_READ_CAPABILITY.get(kind, "unknown"),
                kind=kind.value,
            )
        result = ReadResult(
            kind=kind,
            env_ids=ids,
            values=values,
            meta=meta,
        )
        validate_read_result(result, expected_env_ids=ids)
        return result

    def _gate_write(self, kind: WriteKind) -> None:
        if kind is WriteKind.JOINT_STATE or kind is WriteKind.ROOT_STATE:
            if self._capabilities.state_write is not True:
                raise CapabilityNotSupported(
                    backend=self._settings.name,
                    capability="state_write",
                    kind=kind.value,
                )
        if kind is WriteKind.MODEL_PARAMETER:
            if self._capabilities.model_edit is not True:
                raise CapabilityNotSupported(
                    backend=self._settings.name,
                    capability="model_edit",
                    kind=kind.value,
                )

    def write(self, request: WriteRequest) -> WriteReceipt:
        self._ensure_open()
        receipt = validate_write_request(request, num_envs=self._settings.num_envs)
        self._gate_write(receipt.kind)
        if isinstance(request, JointStateWrite):
            for row, env in enumerate(receipt.env_ids.tolist()):
                self._q[env] = request.position[row]
                if request.velocity is not None:
                    self._qd[env] = request.velocity[row]
            self._stale[receipt.env_ids] = True
        elif isinstance(request, RootStateWrite):
            for row, env in enumerate(receipt.env_ids.tolist()):
                self._root_position[env] = request.position[row]
                quaternion = request.quaternion_wxyz[row]
                self._root_quaternion[env] = quaternion / np.linalg.norm(quaternion)
                self._root_linear[env] = request.linear_velocity[row]
                self._root_angular[env] = request.angular_velocity[row]
            self._stale[receipt.env_ids] = True
        elif isinstance(request, ActuatorTargetWrite):
            for row, env in enumerate(receipt.env_ids.tolist()):
                self._actuator_target[env] = request.target[row]
        return receipt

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
                    self._q + self._actuator_target * dt, dtype=np.float64
                )
            self._step_count += steps
            self._contact_cache_epoch += steps
            self._stale[:] = False
        finally:
            self._stepping = False

    def on_reset(self, env_ids: EnvIds) -> None:
        self._ensure_open()
        ids = normalize_env_ids(env_ids, self._settings.num_envs)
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
