"""Compiled MuJoCo scene and backend-local descriptors.

``MujocoScene`` owns the compiled ``MjModel`` plus one descriptor per
articulation and per dynamic asset prop.  The descriptors hold only names,
declared joint order, compiled addresses and the backend-local native actuator
map; they never hold an ``MjData``, read or write physics, or step.

A scene is built from neutral authoring data through
:meth:`MujocoScene.from_descriptions`: ``Scene`` (scene IR), plus
``ArticulationConfig`` and ``PropConfig`` records, become a ``MjSpec`` through the private
``_MjSpecBuilder``, are compiled, and are resolved into descriptors here.  There
is no path in this module that interprets an arbitrary pre-existing ``MjModel``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

import mujoco

from unigym.backend_contract import (
    BackendInvariantError,
    BackendScene,
    InvalidBackendRequest,
    SceneDescription,
    SceneEntity,
    UnknownEntityError,
)
from unigym.props.base import PropConfig
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

from ._index import _free_joint_id, _joint_rows, _named, _object_id
from .articulation import MujocoArticulation
from .camera import MujocoCameraDescriptor
from .native_actuator import _native_map
from .prop import MujocoProp

__all__ = [
    "MujocoScene",
    "UnsupportedSceneFeature",
]


class UnsupportedSceneFeature(NotImplementedError):
    """A neutral authoring feature has no mapping in the MuJoCo builder.

    The message always names the authoring field and the unsupported feature so
    callers can fix the declaration instead of guessing.  No builder path
    silently drops or downgrades a feature.
    """

    def __init__(
        self,
        feature: str,
        *,
        field: str | None = None,
        detail: str | None = None,
    ) -> None:
        self.feature = feature
        self.field = field
        location = field if field is not None else "scene"
        message = f"{location}: unsupported MuJoCo scene feature: {feature}"
        if detail:
            message = f"{message} ({detail})"
        super().__init__(message)


class MujocoScene(BackendScene):
    """Compiled MuJoCo scene inventory plus per-entity descriptors and owner map."""

    def __init__(
        self,
        *,
        model: mujoco.MjModel,
        name: str,
        articulations: Mapping[str, MujocoArticulation],
        props: Mapping[str, MujocoProp],
        camera_descriptors: Mapping[str, MujocoCameraDescriptor],
    ) -> None:
        if not isinstance(name, str) or not name:
            raise BackendInvariantError(f"scene name must be non-empty, got {name!r}")
        self._model = model
        self._name = name
        self._articulations = MappingProxyType(dict(articulations))
        self._props = MappingProxyType(dict(props))
        self._bodies = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_BODY)))
        self._sites = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_SITE)))
        self._geoms = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_GEOM)))
        self._geom_ids = MappingProxyType(
            {
                geom: _object_id(model, int(mujoco.mjtObj.mjOBJ_GEOM), geom, kind="geom")
                for geom in self._geoms
            }
        )
        self._cameras = tuple(_named(model, int(mujoco.mjtObj.mjOBJ_CAMERA)))
        self._camera_descriptors = MappingProxyType(dict(camera_descriptors))
        body_owner: dict[str, str] = {}
        joint_owner: dict[str, str] = {}
        actuator_owner: dict[str, str] = {}
        site_owner: dict[str, str] = {}
        geom_owner: dict[str, str] = {}
        camera_owner: dict[str, str] = {}
        for articulation in self._articulations.values():
            for body in articulation.body_names:
                body_owner[body] = articulation.name
            for joint in articulation.joint_names:
                joint_owner[joint] = articulation.name
            for actuator in articulation.actuator_names:
                actuator_owner[actuator] = articulation.name
            for site in articulation.site_names:
                site_owner[site] = articulation.name
            for geom in articulation.geom_names:
                geom_owner[geom] = articulation.name
            for camera in articulation.camera_names:
                camera_owner[camera] = articulation.name
        for prop in self._props.values():
            for body in prop.body_names:
                body_owner[body] = prop.name
            for joint in prop.joint_names:
                joint_owner[joint] = prop.name
            for actuator in prop.actuator_names:
                actuator_owner[actuator] = prop.name
            for site in prop.site_names:
                site_owner[site] = prop.name
            for geom in prop.geom_names:
                geom_owner[geom] = prop.name
            for camera in prop.camera_names:
                camera_owner[camera] = prop.name
        for name, descriptor in self._camera_descriptors.items():
            if name != descriptor.name:
                raise BackendInvariantError(
                    f"camera descriptor mapping key {name!r} does not match descriptor "
                    f"name {descriptor.name!r}"
                )
            if name not in self._cameras:
                raise BackendInvariantError(
                    f"declared camera {name!r} is not in the compiled camera inventory "
                    f"{self._cameras!r}"
                )
            camera_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_CAMERA), name, kind="camera")
            if camera_id != descriptor.camera_id:
                raise BackendInvariantError(
                    f"camera {name!r} descriptor id {descriptor.camera_id!r} does not match "
                    f"the compiled id {camera_id!r}"
                )
            if descriptor.owner_name is not None:
                camera_owner[descriptor.name] = descriptor.owner_name
        self._body_owner = MappingProxyType(body_owner)
        self._joint_owner = MappingProxyType(joint_owner)
        self._actuator_owner = MappingProxyType(actuator_owner)
        self._site_owner = MappingProxyType(site_owner)
        self._geom_owner = MappingProxyType(geom_owner)
        self._camera_owner = MappingProxyType(camera_owner)
        for descriptors, kind in (
            (self._articulations, "articulation"),
            (self._props, "prop"),
        ):
            for key, descriptor in descriptors.items():
                if key != descriptor.name:
                    raise BackendInvariantError(
                        f"{kind} mapping key {key!r} does not match descriptor "
                        f"name {descriptor.name!r}"
                    )

    @classmethod
    def from_descriptions(
        cls,
        scene: Scene,
        articulations: Sequence[ArticulationConfig],
        props: Sequence[PropConfig] = (),
    ) -> MujocoScene:
        """Build, compile and describe a scene from neutral authoring data.

        ``scene`` is a :class:`unigym.scenes.scene_ir.Scene`,
        ``articulations`` is a sequence of
        :class:`unigym.scenes.articulation.ArticulationConfig`, and ``props``
        is a sequence of interactive :class:`unigym.props.base.PropConfig`
        records.  The private builder turns all three into one ``MjSpec`` plus
        per-entity build plans; this method compiles the spec and resolves the
        descriptors and owner map against the compiled model.  The scene name
        is the neutral ``Scene.name`` and the compiled model is named from it.

        Raises:
            UnsupportedSceneFeature: an authoring feature has no MuJoCo
                mapping.  No feature is silently dropped.
        """
        from ._builder import _MjSpecBuilder

        builder = _MjSpecBuilder()
        spec, articulation_plans, prop_plans, camera_plans = builder.build(
            scene, articulations, props
        )
        model = spec.compile()
        if int(model.na) != 0:
            raise BackendInvariantError(
                "the mujoco_next backend supports stateless joint actuators only; "
                f"the model declares {int(model.na)} actuator activation state(s) "
                "(actuator dyntype/filter; a stateless actuator is required)"
            )
        articulation_map: dict[str, MujocoArticulation] = {}
        for plan in articulation_plans:
            root_body_id = _object_id(
                model, int(mujoco.mjtObj.mjOBJ_BODY), plan.root_body, kind="root body"
            )
            free_joint_id = _free_joint_id(model, root_body_id)
            if plan.root_body is not None and free_joint_id is None:
                root_body = None
            else:
                root_body = plan.root_body
            qpos, dof, default, lower, upper = _joint_rows(model, plan.joint_names)
            body_ids = {
                body: _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), body, kind="body")
                for body in plan.body_names
            }
            site_ids = {
                site: _object_id(model, int(mujoco.mjtObj.mjOBJ_SITE), site, kind="site")
                for site in plan.site_names
            }
            articulation_map[plan.name] = MujocoArticulation(
                name=plan.name,
                joint_names=plan.joint_names,
                body_names=plan.body_names,
                root_body=root_body,
                root_body_id=root_body_id,
                free_joint_id=free_joint_id,
                default_joint_positions=default,
                lower_limits=lower,
                upper_limits=upper,
                joint_qpos_addr=qpos,
                joint_dof_addr=dof,
                body_ids=body_ids,
                actuator_names=plan.actuator_names,
                native_actuators=_native_map(model, plan.actuator_names, plan.joint_names),
                site_ids=site_ids,
                software_joint_names=plan.software_joint_names,
                site_names=plan.site_names,
                geom_names=plan.geom_names,
                camera_names=plan.camera_names,
                base_body=plan.base_body,
                foot_bodies=plan.foot_bodies,
                body_sets=plan.body_sets,
            )
        prop_map: dict[str, MujocoProp] = {}
        for plan in prop_plans:
            root_body_id = _object_id(
                model, int(mujoco.mjtObj.mjOBJ_BODY), plan.root_body, kind="prop body"
            )
            free_joint_id = _free_joint_id(model, root_body_id)
            qpos, dof, _default, _lower, _upper = _joint_rows(model, plan.joint_names)
            body_ids = {
                body: _object_id(model, int(mujoco.mjtObj.mjOBJ_BODY), body, kind="prop body")
                for body in plan.body_names
            }
            site_ids = {
                site: _object_id(model, int(mujoco.mjtObj.mjOBJ_SITE), site, kind="prop site")
                for site in plan.site_names
            }
            prop_map[plan.name] = MujocoProp(
                name=plan.name,
                kind=plan.kind,
                is_free=plan.is_free,
                body_names=plan.body_names,
                joint_names=plan.joint_names,
                actuator_names=plan.actuator_names,
                root_body=plan.root_body,
                root_body_id=root_body_id,
                free_joint_id=free_joint_id,
                joint_qpos_addr=qpos,
                joint_dof_addr=dof,
                body_ids=body_ids,
                site_ids=site_ids,
                site_names=plan.site_names,
                geom_names=plan.geom_names,
                camera_names=plan.camera_names,
                native_actuators=_native_map(model, plan.actuator_names, plan.joint_names),
                latch=plan.latch,
            )
        camera_map: dict[str, MujocoCameraDescriptor] = {}
        for plan in camera_plans:
            camera_id = _object_id(model, int(mujoco.mjtObj.mjOBJ_CAMERA), plan.name, kind="camera")
            camera_map[plan.name] = MujocoCameraDescriptor(
                name=plan.name,
                camera_id=camera_id,
                owner=plan.owner,
                owner_name=plan.owner_name,
                mount_body=plan.mount_body,
                width=plan.config.width,
                height=plan.config.height,
                hfov_deg=plan.config.hfov_deg,
                near_clip=plan.config.near_clip,
                far_clip=plan.config.far_clip,
                streams=plan.config.streams,
            )
        return cls(
            model=model,
            name=scene.name,
            articulations=articulation_map,
            props=prop_map,
            camera_descriptors=camera_map,
        )

    @property
    def model(self) -> mujoco.MjModel:
        """The compiled model owned by this scene (never an ``MjData``)."""
        return self._model

    @property
    def name(self) -> str:
        """The canonical scene name."""
        return self._name

    def articulation_descriptors(self) -> Mapping[str, MujocoArticulation]:
        """Backend-local articulation descriptors keyed by name."""
        return self._articulations

    def prop_descriptors(self) -> Mapping[str, MujocoProp]:
        """Backend-local prop descriptors keyed by name."""
        return self._props

    def camera_descriptors(self) -> Mapping[str, MujocoCameraDescriptor]:
        """Declared renderable cameras keyed by name."""
        return self._camera_descriptors

    def get_articulation(self, name: str) -> MujocoArticulation:
        """Return one articulation descriptor or raise ``UnknownEntityError``."""
        if not isinstance(name, str) or not name:
            raise InvalidBackendRequest(
                field="articulation",
                expected="a non-empty str name",
                actual=repr(name),
            )
        descriptor = self._articulations.get(name)
        if descriptor is None:
            raise UnknownEntityError(
                entity_kind="articulation",
                name=name,
                available=tuple(self._articulations),
            )
        return descriptor

    def get_prop(self, name: str) -> MujocoProp:
        """Return one prop descriptor or raise ``UnknownEntityError``."""
        if not isinstance(name, str) or not name:
            raise InvalidBackendRequest(
                field="prop",
                expected="a non-empty str name",
                actual=repr(name),
            )
        descriptor = self._props.get(name)
        if descriptor is None:
            raise UnknownEntityError(
                entity_kind="prop",
                name=name,
                available=tuple(self._props),
            )
        return descriptor

    def owner_of_body(self, body: str) -> str | None:
        """Return the articulation/prop owner of *body*, or ``None`` when static."""
        if body not in self._bodies:
            raise UnknownEntityError(entity_kind="body", name=body, available=self._bodies)
        return self._body_owner.get(body)

    def owner_of_joint(self, joint: str) -> str | None:
        """Return the articulation/prop owner of *joint*, or ``None`` when free."""
        if joint in self._joint_owner:
            return self._joint_owner[joint]
        joint_id = int(mujoco.mj_name2id(self._model, int(mujoco.mjtObj.mjOBJ_JOINT), joint))
        if joint_id < 0:
            raise UnknownEntityError(
                entity_kind="joint", name=joint, available=tuple(self._joint_owner)
            )
        return None

    def owner_of_actuator(self, actuator: str) -> str | None:
        """Return the articulation/prop owner of *actuator*, or ``None``."""
        if actuator not in self._actuator_owner:
            if int(mujoco.mj_name2id(self._model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), actuator)) < 0:
                raise UnknownEntityError(
                    entity_kind="actuator",
                    name=actuator,
                    available=tuple(self._actuator_owner),
                )
            return None
        return self._actuator_owner[actuator]

    def articulations(self) -> tuple[str, ...]:
        """Declared articulation names in build order."""
        return tuple(self._articulations)

    def props(self) -> tuple[str, ...]:
        """Declared prop names in build order."""
        return tuple(self._props)

    def _check_owner(self, articulation: str | None, prop: str | None) -> None:
        if articulation is not None and prop is not None:
            raise InvalidBackendRequest(
                field="owner",
                expected="one of articulation or prop",
                actual="both articulation and prop",
            )
        if articulation is not None:
            self.get_articulation(articulation)
        if prop is not None:
            self.get_prop(prop)

    def bodies(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named body names for one owner, or every named body."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulations[articulation].body_names
        if prop is not None:
            return self._props[prop].body_names
        return self._bodies

    def sites(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named site names for one owner, or every named site."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulations[articulation].site_names
        if prop is not None:
            return self._props[prop].site_names
        return self._sites

    def geoms(
        self,
        *,
        articulation: str | None = None,
        prop: str | None = None,
    ) -> tuple[str, ...]:
        """Named geometry names for one owner, or every named geometry."""
        self._check_owner(articulation, prop)
        if articulation is not None:
            return self._articulations[articulation].geom_names
        if prop is not None:
            return self._props[prop].geom_names
        return self._geoms

    def geom_id(self, name: str) -> int:
        """Return one named geom's compiled id or raise ``UnknownEntityError``."""
        geom_id = self._geom_ids.get(name)
        if geom_id is None:
            raise UnknownEntityError(entity_kind="geom", name=name, available=self._geoms)
        return geom_id

    def cameras(self) -> tuple[str, ...]:
        """Declared camera names in compiled order."""
        return self._cameras

    def get_camera(self, name: str) -> MujocoCameraDescriptor:
        """Return one declared camera or raise ``UnknownEntityError``."""
        if not isinstance(name, str) or not name:
            raise InvalidBackendRequest(
                field="camera",
                expected="a non-empty str name",
                actual=repr(name),
            )
        descriptor = self._camera_descriptors.get(name)
        if descriptor is None:
            raise UnknownEntityError(
                entity_kind="camera",
                name=name,
                available=tuple(self._camera_descriptors),
            )
        return descriptor

    def owner_of_camera(self, camera: str) -> str | None:
        """Return the articulation/prop owner, or None for world/static cameras."""
        if not isinstance(camera, str) or not camera:
            raise InvalidBackendRequest(
                field="camera",
                expected="a non-empty str name",
                actual=repr(camera),
            )
        if camera not in self._cameras:
            raise UnknownEntityError(
                entity_kind="camera",
                name=camera,
                available=self._cameras,
            )
        return self._camera_owner.get(camera)

    def contact_groups(self) -> tuple[str, ...]:
        """Declared contact groups (none in this backend slice)."""
        return ()

    def describes(self) -> SceneDescription:
        """Return a frozen neutral inventory of the scene."""
        entities: list[SceneEntity] = []
        for articulation in self._articulations.values():
            entities.append(SceneEntity(articulation.name, "articulation", None))
        for prop in self._props.values():
            entities.append(SceneEntity(prop.name, "prop", None))
        entities.extend(
            SceneEntity(body, "body", self._body_owner.get(body)) for body in self._bodies
        )
        entities.extend(
            SceneEntity(site, "site", self._site_owner.get(site)) for site in self._sites
        )
        entities.extend(
            SceneEntity(geom, "geom", self._geom_owner.get(geom)) for geom in self._geoms
        )
        entities.extend(
            SceneEntity(camera, "camera", self._camera_owner.get(camera))
            for camera in self._cameras
        )
        return SceneDescription(name=self._name, entities=tuple(entities))
