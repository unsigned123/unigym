"""Private ``Scene`` + ``ArticulationConfig`` + ``PropConfig`` -> ``MjSpec`` builder.

This module is intentionally private (leading underscore, never re-exported).
The public construction surface is :meth:`MujocoScene.from_descriptions`; the
builder exists only to translate the supported neutral authoring subset into
one MuJoCo document and its explicit per-entity build plans.

Supported today:

* ``Scene.asset_instances`` whose ``AssetRef.mjcf`` names an MJCF document;
  ``static_rigid`` assets attach as fixed props, ``dynamic_rigid`` assets keep
  their root free joint and attach as free props;
* ``Scene.instances`` using the built-in ``box`` / ``sphere`` / ``cylinder`` /
  ``plane`` generators, with declared materials and basic contact intent;
* ``Scene.materials`` with the non-texture binding slots (``rgba``,
  ``shininess``, ``reflectance``, ``texuniform``, ``texrepeat``);
* ``ArticulationConfig`` with one MJCF model, ``free`` or ``fixed`` root,
  declared/derived scalar joints, body bindings, spawn and native joint
  actuators generated from ``native_servo`` / ``direct_torque`` /
  ``direct_velocity`` actuation groups;
* ``standard_pd`` / ``computed_torque_pd`` groups are software laws: their
  driven joints are recorded as ``software_joint_names`` on the articulation
  descriptor and generate no MjSpec actuator;
* ``PropConfig`` articulation and free-articulation props with one MJCF
  asset, an exact declared joint table, damping/range/init, and native
  position servos for anchored actuated joints.

Everything else fails fast with :class:`UnsupportedSceneFeature`; there is no
silent drop, fallback or primitive downgrade.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
from numpy.typing import NDArray

from unigym._typing import JsonValue
from unigym.actuators.ir import ActuationError, resolve_group_joints, validate_actuation_group
from unigym.assets.asset_ref import AssetRefError, select_asset_format
from unigym.camera_contract import CameraConfig
from unigym.core.quat import camera_isaac_to_mujoco
from unigym.props.articulation import validate_joints, validate_latch
from unigym.props.base import PropConfig
from unigym.scenes.articulation import ArticulationConfig, JointConfig, resolve_spawn_quat
from unigym.scenes.generators import build_payload, generator_schema
from unigym.scenes.primitives import (
    BoxShape,
    ContactIntentConfig,
    CylinderShape,
    PlaneShape,
    SphereShape,
)
from unigym.scenes.scene_ir import AssetInstance, Instance, Material, Scene

from ._layout import _ArticulationPlan, _CameraPlan, _PropPlan
from .camera import _CameraOwner
from .scene import UnsupportedSceneFeature

__all__: list[str] = []

_SUPPORTED_GENERATORS = ("box", "sphere", "cylinder", "plane")
_SUPPORTED_HINTS = (
    "timestep",
    "gravity",
    "integrator",
    "solver",
    "cone",
    "iterations",
    "impratio",
    "noslip_iterations",
)
_SUPPORTED_MATERIAL_SLOTS = ("rgba", "shininess", "reflectance", "texuniform", "texrepeat")
_SOLIMP_DEFAULT_TAIL = (0.001, 0.5, 2.0)
_SCENE_MODEL = (
    '<mujoco model="unigym_scene_{name}">\n'
    '  <compiler angle="radian"/>\n'
    "  <worldbody/>\n"
    "</mujoco>\n"
)


def _unsupported(field: str, feature: str, detail: str | None = None) -> UnsupportedSceneFeature:
    """Construct the domain error with a field/feature pair."""
    return UnsupportedSceneFeature(feature, field=field, detail=detail)


def _single_root(spec: mujoco.MjSpec, *, field: str, feature: str) -> mujoco.MjsBody:
    """Return an asset document's single root body, failing fast otherwise."""
    roots = list(spec.worldbody.bodies)
    if len(roots) != 1:
        raise _unsupported(
            field,
            feature,
            f"expected exactly one root body, found {len(roots)}",
        )
    root = roots[0]
    if not root.name:
        raise _unsupported(field, feature, "the root body is unnamed")
    return root


def _named_joints(spec: mujoco.MjSpec, *, field: str) -> tuple[str, ...]:
    """Return every named joint in declaration order."""
    names: list[str] = []
    for joint in spec.joints:
        if not joint.name:
            raise _unsupported(field, "unnamed joint", "the neutral contract is name-addressed")
        names.append(joint.name)
    return tuple(names)


def _named_actuators(spec: mujoco.MjSpec, *, field: str) -> tuple[str, ...]:
    """Return every named actuator in declaration order."""
    names: list[str] = []
    for actuator in spec.actuators:
        if not actuator.name:
            raise _unsupported(
                field, "unnamed actuator", "the native map is keyed by actuator name"
            )
        names.append(actuator.name)
    return tuple(names)


_SUPPORTED_PROP_TYPES = ("articulation", "free_articulation")
_UNSUPPORTED_PROP_ASSET_SUFFIXES = (".urdf", ".usd", ".usda", ".usdc")


def _prop_asset_path(prop: PropConfig) -> str | None:
    """Return a supported prop's declared MJCF asset path, if any."""
    if prop.type not in _SUPPORTED_PROP_TYPES:
        return None
    if prop.asset is None:
        return None
    return os.fspath(prop.asset)


def _subtree(root: mujoco.MjsBody) -> tuple[mujoco.MjsBody, ...]:
    """Return *root* and every nested body in declaration order."""
    bodies = [root]
    for child in root.bodies:
        bodies.extend(_subtree(child))
    return tuple(bodies)


def _root_sites(root: mujoco.MjsBody) -> tuple[str, ...]:
    """Return named sites belonging to a root body's subtree."""
    return tuple(site.name for body in _subtree(root) for site in body.sites if site.name)


def _root_geoms(root: mujoco.MjsBody) -> tuple[str, ...]:
    """Return named geoms belonging to a root body's subtree."""
    return tuple(geom.name for body in _subtree(root) for geom in body.geoms if geom.name)


def _root_cameras(root: mujoco.MjsBody) -> tuple[str, ...]:
    """Return named cameras belonging to a root body's subtree."""
    return tuple(camera.name for body in _subtree(root) for camera in body.cameras if camera.name)


def _camera_fovy(config: CameraConfig) -> float:
    """Horizontal FOV plus resolution -> MuJoCo vertical FOV in degrees."""
    tan_h = math.tan(math.radians(float(config.hfov_deg)) / 2.0)
    tan_v = tan_h * float(config.height) / float(config.width)
    return math.degrees(2.0 * math.atan(tan_v))


def _camera_quat(config: CameraConfig) -> NDArray[np.float64]:
    """Isaac mount-local wxyz -> MuJoCo camera wxyz through ``core.quat``."""
    return np.asarray(
        camera_isaac_to_mujoco(np.asarray(config.quaternion_wxyz, dtype=np.float64)),
        dtype=np.float64,
    )


def _subtree_body_names(root: mujoco.MjsBody, *, field: str) -> tuple[str, ...]:
    """Return every named body in a root body's subtree."""
    names: list[str] = []
    for body in _subtree(root):
        if not body.name:
            raise _unsupported(field, "unnamed body", "the neutral contract is name-addressed")
        names.append(body.name)
    return tuple(names)


def _root_joints(root: mujoco.MjsBody) -> tuple[str, ...]:
    """Return named joints declared directly on a root body's subtree."""
    return tuple(joint.name for body in _subtree(root) for joint in body.joints if joint.name)


def _number(value: JsonValue, *, field: str) -> float:
    """Read one finite numeric authoring value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _unsupported(field, "a finite numeric value", f"got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise _unsupported(field, "a finite numeric value", f"got {value!r}")
    return number


def _contact_kwargs(contact: ContactIntentConfig) -> dict[str, list[float] | int | float]:
    """Translate a neutral contact intent into MJCF geom keyword arguments."""
    kwargs: dict[str, list[float] | int | float] = {}
    if contact.friction is not None:
        kwargs["friction"] = [float(value) for value in contact.friction]
    if contact.condim is not None:
        kwargs["condim"] = int(contact.condim)
    if contact.priority is not None:
        kwargs["priority"] = int(contact.priority)
    if contact.solver_ref is not None:
        kwargs["solref"] = [float(value) for value in contact.solver_ref]
    if contact.solver_impedance is not None:
        curve = [float(value) for value in contact.solver_impedance]
        if len(curve) < 5:
            curve.extend(_SOLIMP_DEFAULT_TAIL[len(curve) - 2 :])
        kwargs["solimp"] = curve
    if contact.margin is not None:
        kwargs["margin"] = float(contact.margin)
    if contact.gap is not None:
        kwargs["gap"] = float(contact.gap)
    return kwargs


def _shape_size(shape: BoxShape | SphereShape | CylinderShape | PlaneShape) -> list[float]:
    """Map one neutral shape's dimensions onto the MuJoCo size slot."""
    if isinstance(shape, BoxShape):
        return [float(value) / 2.0 for value in shape.size]
    if isinstance(shape, SphereShape):
        return [float(shape.radius), 0.0, 0.0]
    if isinstance(shape, CylinderShape):
        return [float(shape.radius), float(shape.half_height), 0.0]
    return [float(shape.size[0]), float(shape.size[1]), 0.05]


def _shape_type(shape: BoxShape | SphereShape | CylinderShape | PlaneShape) -> int:
    """Return the MuJoCo geometry enum of one neutral shape."""
    if isinstance(shape, BoxShape):
        return int(mujoco.mjtGeom.mjGEOM_BOX)
    if isinstance(shape, SphereShape):
        return int(mujoco.mjtGeom.mjGEOM_SPHERE)
    if isinstance(shape, CylinderShape):
        return int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    return int(mujoco.mjtGeom.mjGEOM_PLANE)


@dataclass(frozen=True, slots=True)
class _GeneratedActuator:
    """One actuator to generate for a neutral actuation group."""

    name: str
    joint_name: str
    kind: str
    gain: float
    damping: float = 0.0
    effort_limit: float | None = None


class _MjSpecBuilder:
    """Private builder: neutral scene + articulations -> ``MjSpec`` + plans."""

    def __init__(self) -> None:
        self._materials: set[str] = set()
        self._adopted_options = False
        self._explicit_option_fields: set[str] = set()

    def build(
        self,
        scene: Scene,
        articulations: Sequence[ArticulationConfig],
        props: Sequence[PropConfig] = (),
    ) -> tuple[
        mujoco.MjSpec,
        tuple[_ArticulationPlan, ...],
        tuple[_PropPlan, ...],
        tuple[_CameraPlan, ...],
    ]:
        """Build one pre-compile spec and its explicit per-entity plans."""
        if not isinstance(scene, Scene):
            raise _unsupported("scene", "non-Scene input", type(scene).__name__)
        if not isinstance(articulations, Sequence) or isinstance(articulations, (str, bytes)):
            raise _unsupported("articulations", "a sequence of ArticulationConfig")
        if not articulations:
            raise _unsupported("articulations", "an empty articulation sequence")
        for articulation in articulations:
            if not isinstance(articulation, ArticulationConfig):
                raise _unsupported(
                    "articulations", "a non-ArticulationConfig entry", type(articulation).__name__
                )
        if not isinstance(props, Sequence) or isinstance(props, (str, bytes)):
            raise _unsupported("props", "a sequence of PropConfig")
        for prop in props:
            if not isinstance(prop, PropConfig):
                raise _unsupported("props", "a non-PropConfig entry", type(prop).__name__)
        names = [articulation.name for articulation in articulations]
        if len(set(names)) != len(names):
            raise _unsupported("articulations", "duplicate articulation names", repr(names))
        self._validate_prop_sources(scene, articulations, props)

        self._validate_scene(scene)
        spec = mujoco.MjSpec.from_string(_SCENE_MODEL.format(name=scene.name))
        self._apply_options(spec, scene)
        self._add_materials(spec, scene.materials)
        for instance in scene.instances:
            self._add_instance(spec, instance)
        articulation_plans = tuple(
            self._add_articulation(spec, articulation) for articulation in articulations
        )
        asset_prop_plans = tuple(
            self._add_asset_instance(spec, index, asset)
            for index, asset in enumerate(scene.asset_instances)
        )
        config_prop_plans = tuple(
            self._add_prop(spec, index, prop) for index, prop in enumerate(props)
        )
        prop_plans = asset_prop_plans + config_prop_plans
        camera_plans: list[_CameraPlan] = []
        for index, config in enumerate(scene.cameras):
            camera_plans.append(
                self._add_camera(
                    spec,
                    config,
                    owner="world",
                    owner_name=None,
                    field=f"scene.cameras[{index}]",
                    allowed_bodies=(),
                )
            )
        for articulation, articulation_plan in zip(articulations, articulation_plans):
            for index, config in enumerate(articulation.cameras):
                camera_plans.append(
                    self._add_camera(
                        spec,
                        config,
                        owner="articulation",
                        owner_name=articulation.name,
                        field=f"articulations[{articulation.name!r}].cameras[{index}]",
                        allowed_bodies=articulation_plan.body_names,
                    )
                )
        for index, (prop, prop_plan) in enumerate(zip(props, config_prop_plans)):
            for camera_index, config in enumerate(prop.cameras):
                camera_plans.append(
                    self._add_camera(
                        spec,
                        config,
                        owner="prop",
                        owner_name=prop.name,
                        field=f"props[{index}][{prop.name!r}].cameras[{camera_index}]",
                        allowed_bodies=prop_plan.body_names,
                    )
                )
        self._assert_unique_names(spec)
        return spec, articulation_plans, prop_plans, tuple(camera_plans)

    def _validate_prop_sources(
        self,
        scene: Scene,
        articulations: Sequence[ArticulationConfig],
        props: Sequence[PropConfig],
    ) -> None:
        """Reject duplicate identities and assets across the two prop sources."""
        prop_names = [prop.name for prop in props]
        if len(set(prop_names)) != len(prop_names):
            raise _unsupported("props", "duplicate prop names", repr(prop_names))
        asset_ids = [asset.id for asset in scene.asset_instances]
        if len(set(asset_ids)) != len(asset_ids):
            raise _unsupported("asset_instances", "duplicate asset instance ids", repr(asset_ids))
        name_conflicts = sorted(
            (set(prop_names) & set(asset_ids))
            | (set(prop_names) & {articulation.name for articulation in articulations})
        )
        if name_conflicts:
            raise _unsupported(
                "props",
                "duplicate prop names across Scene.asset_instances, props and articulations",
                repr(name_conflicts),
            )
        asset_paths: dict[str, str] = {}
        for asset in scene.asset_instances:
            path = asset.asset.mjcf
            if path is not None:
                asset_paths[os.path.abspath(os.fspath(path))] = asset.id
        duplicates: list[str] = []
        for prop in props:
            path = _prop_asset_path(prop)
            if path is None:
                continue
            key = os.path.abspath(path)
            if key in asset_paths:
                duplicates.append(key)
        if duplicates:
            raise _unsupported(
                "props",
                "duplicate prop assets across Scene.asset_instances and props",
                repr(sorted(duplicates)),
            )

    def _validate_scene(self, scene: Scene) -> None:
        """Reject the neutral scene features this slice has no mapping for."""
        if scene.slots:
            raise _unsupported("slots", "scene slot declarations")
        if scene.regions:
            raise _unsupported("regions", "scene region declarations")
        if scene.terrain is not None:
            raise _unsupported("terrain", "terrain generation")
        unknown_hints = sorted(set(scene.engine_hints) - set(_SUPPORTED_HINTS))
        if unknown_hints:
            raise _unsupported(
                "engine_hints",
                "engine hint keys without a MuJoCo mapping",
                repr(unknown_hints),
            )

    def _apply_options(self, spec: mujoco.MjSpec, scene: Scene) -> None:
        """Transfer the explicit engine options onto ``spec.option``."""
        option = spec.option
        hints = scene.engine_hints
        self._explicit_option_fields = {
            key for key in _SUPPORTED_HINTS if hints.get(key) is not None
        }
        if hints.get("timestep") is not None:
            option.timestep = _number(hints["timestep"], field="engine_hints.timestep")
        if hints.get("gravity") is not None:
            gravity = hints["gravity"]
            if not isinstance(gravity, (list, tuple)) or len(gravity) != 3:
                raise _unsupported("engine_hints.gravity", "a 3-vector gravity", repr(gravity))
            option.gravity = np.array(
                [_number(value, field="engine_hints.gravity") for value in gravity],
                dtype=np.float64,
            )
        if hints.get("integrator") is not None:
            option.integrator = int(getattr(mujoco.mjtIntegrator, str(hints["integrator"])))
        if hints.get("solver") is not None:
            option.solver = int(getattr(mujoco.mjtSolver, str(hints["solver"])))
        if hints.get("cone") is not None:
            option.cone = int(getattr(mujoco.mjtCone, str(hints["cone"])))
        if hints.get("iterations") is not None:
            option.iterations = int(_number(hints["iterations"], field="engine_hints.iterations"))
        if hints.get("impratio") is not None:
            option.impratio = _number(hints["impratio"], field="engine_hints.impratio")
        if hints.get("noslip_iterations") is not None:
            option.noslip_iterations = int(
                _number(hints["noslip_iterations"], field="engine_hints.noslip_iterations")
            )

    def _align_options(self, spec: mujoco.MjSpec, child: mujoco.MjSpec) -> None:
        """Adopt/align the model-global ``<option>`` across attached assets.

        MuJoCo's ``attach`` keeps the parent option and only warns on conflict.
        When the neutral scene declares no option value, the first articulation
        asset is the source of that global value; every later asset is aligned
        to it so the compiled scene has one explicit set of engine options.
        """
        fields = (
            "timestep",
            "gravity",
            "integrator",
            "solver",
            "cone",
            "iterations",
            "impratio",
            "noslip_iterations",
        )
        for name in fields:
            if not self._adopted_options and name not in self._explicit_option_fields:
                setattr(spec.option, name, getattr(child.option, name))
            setattr(child.option, name, getattr(spec.option, name))
        self._adopted_options = True

    def _add_materials(self, spec: mujoco.MjSpec, materials: Sequence[Material]) -> None:
        """Declare the scene materials; texture bindings are out of scope."""
        for material in materials:
            slots = dict(material.slots)
            unsupported = sorted(set(slots) - set(_SUPPORTED_MATERIAL_SLOTS))
            if unsupported:
                raise _unsupported(
                    f"materials[{material.name!r}].slots",
                    "material binding slots",
                    repr(unsupported),
                )
            kwargs = {}
            if slots.get("rgba") is not None:
                rgba = slots["rgba"]
                if not isinstance(rgba, (list, tuple)) or len(rgba) != 4:
                    raise _unsupported(
                        f"materials[{material.name!r}].slots.rgba",
                        "an rgba 4-vector",
                        repr(rgba),
                    )
                kwargs["rgba"] = [_number(value, field="material.rgba") for value in rgba]
            if slots.get("shininess") is not None:
                kwargs["shininess"] = _number(slots["shininess"], field="material.shininess")
            if slots.get("reflectance") is not None:
                kwargs["reflectance"] = _number(slots["reflectance"], field="material.reflectance")
            if slots.get("texuniform") is not None:
                texuniform = slots["texuniform"]
                if not isinstance(texuniform, bool):
                    raise _unsupported(
                        f"materials[{material.name!r}].slots.texuniform",
                        "a bool texuniform",
                        repr(texuniform),
                    )
                kwargs["texuniform"] = texuniform
            if slots.get("texrepeat") is not None:
                texrepeat = slots["texrepeat"]
                if not isinstance(texrepeat, (list, tuple)) or len(texrepeat) != 2:
                    raise _unsupported(
                        f"materials[{material.name!r}].slots.texrepeat",
                        "a 2-vector texrepeat",
                        repr(texrepeat),
                    )
                kwargs["texrepeat"] = [
                    _number(value, field="material.texrepeat") for value in texrepeat
                ]
            spec.add_material(name=material.name, **kwargs)
            self._materials.add(material.name)

    def _add_instance(self, spec: mujoco.MjSpec, instance: Instance) -> None:
        """Render one supported built-in primitive instance."""
        if instance.generator not in _SUPPORTED_GENERATORS:
            raise _unsupported(
                f"instances[{instance.id!r}].generator",
                f"generator {instance.generator!r}",
                f"supported generators are {list(_SUPPORTED_GENERATORS)}",
            )
        if instance.pose.frame != "world":
            raise _unsupported(
                f"instances[{instance.id!r}].pose.frame",
                "non-world instance poses",
                repr(instance.pose.frame),
            )
        schema = generator_schema(instance.generator)
        params = dict(instance.params)
        params.setdefault("name", instance.id)
        if "pos" in schema:
            params.setdefault("pos", tuple(instance.pose.xyz))
        if "quat" in schema:
            params.setdefault("quat", tuple(instance.pose.quat_wxyz))
        payload = build_payload(instance.generator, params)
        body = spec.worldbody.add_body(name=instance.id)
        for shape in payload.shapes:
            if shape.material not in self._materials:
                raise _unsupported(
                    f"instances[{instance.id!r}].params.material",
                    "material binding",
                    f"material {shape.material!r} is not declared in Scene.materials",
                )
            if not isinstance(shape, (BoxShape, SphereShape, CylinderShape, PlaneShape)):
                raise _unsupported(
                    f"instances[{instance.id!r}]",
                    "shape class",
                    type(shape).__name__,
                )
            kwargs = {
                "name": shape.name,
                "type": _shape_type(shape),
                "size": _shape_size(shape),
                "pos": [float(value) for value in shape.pos],
                "quat": [float(value) for value in shape.quat_wxyz],
                "material": shape.material,
                "group": 1 if shape.layer == "visual" else 0,
            }
            if shape.contact is not None:
                kwargs.update(_contact_kwargs(shape.contact))
            body.add_geom(**kwargs)

    def _add_articulation(
        self,
        spec: mujoco.MjSpec,
        config: ArticulationConfig,
    ) -> _ArticulationPlan:
        """Attach one MJCF articulation and return its build plan."""
        field = f"articulations[{config.name!r}]"
        if config.contacts is not None and config.contacts.mode != "none":
            raise _unsupported(
                f"{field}.contacts",
                "contact sensor inventory",
                "contact sensors belong to the deferred MuJoCo capabilities slice",
            )
        if config.model is None:
            raise _unsupported(f"{field}.model", "an articulation without an MJCF model")
        try:
            select_asset_format(config.model, ("mjcf",))
        except AssetRefError as exc:
            raise _unsupported(
                f"{field}.model",
                "articulation asset format",
                str(exc),
            ) from exc
        path = config.model.mjcf
        if path is None:
            raise _unsupported(f"{field}.model", "a missing MJCF asset path")
        child = mujoco.MjSpec.from_file(os.fspath(path))
        self._align_options(spec, child)
        root = _single_root(
            child,
            field=f"{field}.model",
            feature="a single-root articulation asset",
        )
        self._prepare_root(child, root, config, field)
        declared_joints = self._apply_joint_configs(child, config, field)
        actuator_names, software_joint_names = self._prepare_actuators(
            child, config, declared_joints, field
        )
        self._apply_effort_limits(child, config, declared_joints, field)

        joint_names = self._articulation_joint_names(child, declared_joints, field)
        body_names = _subtree_body_names(root, field=f"{field}.model")
        if root.name not in body_names:
            raise _unsupported(f"{field}.model", "root body is not in the body inventory")
        self._validate_body_bindings(config, body_names, field)
        spawn = config.spawn or {}
        frame = spec.worldbody.add_frame(name=f"__{config.name}_articulation_attach")
        if spawn.get("pos") is not None:
            position = spawn["pos"]
            if not isinstance(position, (list, tuple)) or len(position) != 3:
                raise _unsupported(f"{field}.spawn.pos", "a 3-vector spawn position")
            frame.pos = np.array(
                [_number(value, field=f"{field}.spawn.pos") for value in position],
                dtype=np.float64,
            )
        quaternion = resolve_spawn_quat(spawn)
        frame.quat = np.array([float(value) for value in quaternion], dtype=np.float64)
        spec.attach(child, prefix="", suffix="", frame=frame)

        return _ArticulationPlan(
            name=config.name,
            root_body=root.name,
            body_names=body_names,
            joint_names=joint_names,
            actuator_names=actuator_names,
            software_joint_names=software_joint_names,
            site_names=_root_sites(root),
            geom_names=_root_geoms(root),
            camera_names=_root_cameras(root),
            base_body=str(config.base_body) if config.base_body is not None else None,
            foot_bodies=(
                tuple(str(body) for body in config.foot_bodies)
                if config.foot_bodies is not None
                else None
            ),
            body_sets=(
                {
                    str(key): tuple(str(body) for body in bodies)
                    for key, bodies in config.body_sets.items()
                }
                if config.body_sets is not None
                else None
            ),
        )

    def _validate_body_bindings(
        self,
        config: ArticulationConfig,
        body_names: tuple[str, ...],
        field: str,
    ) -> None:
        """Reject declared body bindings that do not resolve in the asset."""
        known = set(body_names)
        if config.base_body is not None and str(config.base_body) not in known:
            raise _unsupported(
                f"{field}.base_body",
                "body binding",
                f"{str(config.base_body)!r} is not a body of this articulation",
            )
        for body in config.foot_bodies or ():
            if str(body) not in known:
                raise _unsupported(
                    f"{field}.foot_bodies",
                    "body binding",
                    f"{str(body)!r} is not a body of this articulation",
                )
        for set_name, bodies in (config.body_sets or {}).items():
            for body in bodies:
                if str(body) not in known:
                    raise _unsupported(
                        f"{field}.body_sets[{set_name!r}]",
                        "body binding",
                        f"{str(body)!r} is not a body of this articulation",
                    )

    def _prepare_root(
        self,
        child: mujoco.MjSpec,
        root: mujoco.MjsBody,
        config: ArticulationConfig,
        field: str,
    ) -> None:
        """Apply the free/fixed root policy and reject welded roots."""
        free_joints = [
            joint for joint in root.joints if int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if config.root == "welded":
            raise _unsupported(f"{field}.root", "welded articulation roots")
        if config.root == "fixed":
            if free_joints:
                raise _unsupported(
                    f"{field}.root",
                    "fixed root with a declared free joint",
                    "remove the free joint or declare root: free",
                )
            return
        if len(free_joints) > 1:
            raise _unsupported(f"{field}.root", "multiple free root joints")
        if not free_joints:
            root.add_freejoint(name=f"{root.name}__free")

    def _apply_joint_configs(
        self,
        child: mujoco.MjSpec,
        config: ArticulationConfig,
        field: str,
    ) -> tuple[str, ...]:
        """Apply the declared joint table and return its order."""
        non_free = [
            joint.name
            for joint in child.joints
            if int(joint.type) != int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        for name in non_free:
            if not name:
                raise _unsupported(f"{field}.joints", "unnamed joint")
        if not config.joints:
            if not non_free:
                raise _unsupported(
                    f"{field}.joints",
                    "an articulation with no scalar joints",
                )
            declared = tuple(non_free)
        else:
            declared = tuple(joint.name for joint in config.joints)
            if set(declared) != set(non_free):
                raise _unsupported(
                    f"{field}.joints",
                    "declared joint table does not match the asset joints",
                    f"declared {list(declared)!r}, asset {non_free!r}",
                )
        for joint_config in config.joints:
            joint = child.joint(joint_config.name)
            if joint is None:
                raise _unsupported(
                    f"{field}.joints[{joint_config.name!r}]",
                    "a joint missing from the MJCF asset",
                )
            self._apply_joint_config(joint, joint_config)
        for name in declared:
            joint = child.joint(name)
            if joint is None:
                raise _unsupported(f"{field}.joints[{name!r}]", "a missing MJCF joint")
            joint_type = int(joint.type)
            if joint_type not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise _unsupported(
                    f"{field}.joints[{name!r}]",
                    "a non-scalar articulation joint",
                    f"type {joint_type}",
                )
        return declared

    def _apply_joint_config(
        self,
        joint: mujoco.MjsJoint,
        config: JointConfig,
    ) -> None:
        """Apply one declared joint's reference, range and damping."""
        joint.ref = float(config.init)
        if config.range is not None:
            joint.range = np.array(
                [float(config.range[0]), float(config.range[1])], dtype=np.float64
            )
            joint.limited = int(mujoco.mjtLimited.mjLIMITED_TRUE)
        if config.damping is not None:
            joint.damping = np.array([float(config.damping), 0.0, 0.0], dtype=np.float64)
        # ``effort_limit`` is applied to matching compiled actuators after
        # actuation generation; a joint without one is rejected there.

    def _prepare_actuators(
        self,
        child: mujoco.MjSpec,
        config: ArticulationConfig,
        joint_names: tuple[str, ...],
        field: str,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Validate/generate native actuators and record software joints.

        Returns ``(actuator_names, software_joint_names)``.  ``standard_pd`` and
        ``computed_torque_pd`` are software laws: their joints are recorded on
        the descriptor and generate no MjSpec actuator.
        """
        if config.actuation is None:
            return _named_actuators(child, field=f"{field}.model"), ()
        existing = _named_actuators(child, field=f"{field}.model")
        if existing:
            raise _unsupported(
                f"{field}.actuation",
                "declared actuation mixed with asset actuators",
                f"asset declares {list(existing)!r}",
            )
        try:
            groups = resolve_group_joints(config.actuation, articulation=config.name)
        except ActuationError as exc:
            raise _unsupported(
                f"{field}.actuation",
                "actuation group resolution",
                str(exc),
            ) from exc
        generated: list[_GeneratedActuator] = []
        software_joint_names: list[str] = []
        for group in groups:
            try:
                validate_actuation_group(group.group, backend="mujoco")
            except ActuationError as exc:
                raise _unsupported(
                    f"{field}.actuation[{group.group.name!r}]",
                    "actuation law mapping",
                    str(exc),
                ) from exc
            missing = sorted(set(group.joint_names) - set(joint_names))
            if missing:
                raise _unsupported(
                    f"{field}.actuation[{group.group.name!r}].joints",
                    "unknown actuation joints",
                    repr(missing),
                )
            law = group.group.law
            if law in ("standard_pd", "computed_torque_pd"):
                software_joint_names.extend(group.joint_names)
            elif law == "direct_torque":
                for joint in group.joint_names:
                    generated.append(
                        _GeneratedActuator(
                            name=f"{config.name}__{joint}__torque",
                            joint_name=joint,
                            kind="torque",
                            gain=1.0,
                        )
                    )
            elif law == "direct_velocity":
                for joint in group.joint_names:
                    generated.append(
                        _GeneratedActuator(
                            name=f"{config.name}__{joint}__velocity",
                            joint_name=joint,
                            kind="velocity",
                            gain=1.0,
                        )
                    )
            elif law == "native_servo":
                params = group.group.params
                if params.get("kp") is None:
                    raise _unsupported(
                        f"{field}.actuation[{group.group.name!r}].kp",
                        "native_servo without kp",
                        "native_servo generates a native position actuator and "
                        "needs an explicit non-zero `params.kp`",
                    )
                kp = _number(params["kp"], field=f"{field}.actuation.kp")
                if kp == 0.0:
                    raise _unsupported(
                        f"{field}.actuation[{group.group.name!r}].kp",
                        "native_servo with zero kp",
                        "a zero-gain position actuator is rejected by the "
                        "compiled-actuator classifier",
                    )
                kd = _number(params.get("kd", 0.0), field=f"{field}.actuation.kd")
                if kd != 0.0:
                    raise _unsupported(
                        f"{field}.actuation[{group.group.name!r}].kd",
                        "native_servo with non-zero kd",
                        "the backend classifier accepts only a pure position "
                        "servo bias; a kd bias would be rejected at scene validation",
                    )
                for joint in group.joint_names:
                    generated.append(
                        _GeneratedActuator(
                            name=f"{config.name}__{joint}__position",
                            joint_name=joint,
                            kind="position",
                            gain=kp,
                        )
                    )
            else:
                raise _unsupported(
                    f"{field}.actuation[{group.group.name!r}]",
                    "actuation law mapping",
                    f"law {law!r} has no MjSpec or software-joint mapping",
                )
        for actuator in generated:
            self._add_generated_actuator(child, actuator)
        return (
            tuple(actuator.name for actuator in generated),
            tuple(software_joint_names),
        )

    def _add_generated_actuator(
        self,
        child: mujoco.MjSpec,
        actuator: _GeneratedActuator,
    ) -> None:
        """Add one native joint actuator with the declared target kind."""
        if actuator.kind == "torque":
            actuator_type = int(mujoco.mjtActuator.mjACTUATOR_MOTOR)
            gaintype = int(mujoco.mjtGain.mjGAIN_FIXED)
            gainprm = [1.0] + [0.0] * 9
            biastype = int(mujoco.mjtBias.mjBIAS_NONE)
            biasprm = [0.0] * 10
        elif actuator.kind == "velocity":
            actuator_type = int(mujoco.mjtActuator.mjACTUATOR_VELOCITY)
            gaintype = int(mujoco.mjtGain.mjGAIN_FIXED)
            gainprm = [actuator.gain] + [0.0] * 9
            biastype = int(mujoco.mjtBias.mjBIAS_AFFINE)
            biasprm = [0.0, 0.0, -actuator.gain] + [0.0] * 7
        else:
            actuator_type = int(mujoco.mjtActuator.mjACTUATOR_POSITION)
            gaintype = int(mujoco.mjtGain.mjGAIN_FIXED)
            gainprm = [actuator.gain] + [0.0] * 9
            biastype = int(mujoco.mjtBias.mjBIAS_AFFINE)
            biasprm = [0.0, -actuator.gain, -actuator.damping] + [0.0] * 7
        child.add_actuator(
            name=actuator.name,
            type=actuator_type,
            trntype=int(mujoco.mjtTrn.mjTRN_JOINT),
            target=actuator.joint_name,
            gaintype=gaintype,
            gainprm=gainprm,
            biastype=biastype,
            biasprm=biasprm,
            gear=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )

    def _apply_effort_limits(
        self,
        child: mujoco.MjSpec,
        config: ArticulationConfig,
        joint_names: tuple[str, ...],
        field: str,
    ) -> None:
        """Apply per-joint effort limits to every actuator targeting the joint."""
        limits = {
            joint.name: joint.effort_limit
            for joint in config.joints
            if joint.effort_limit is not None
        }
        if not limits:
            return
        for joint_name, limit in limits.items():
            if joint_name not in joint_names:
                continue
            targets = [
                actuator
                for actuator in child.actuators
                if actuator.trntype == int(mujoco.mjtTrn.mjTRN_JOINT)
                and actuator.target == joint_name
            ]
            if not targets:
                raise _unsupported(
                    f"{field}.joints[{joint_name!r}].effort_limit",
                    "effort_limit without a native actuator",
                )
            for actuator in targets:
                actuator.forcelimited = int(mujoco.mjtLimited.mjLIMITED_TRUE)
                actuator.forcerange = [-float(limit), float(limit)]

    def _articulation_joint_names(
        self,
        child: mujoco.MjSpec,
        declared: tuple[str, ...],
        field: str,
    ) -> tuple[str, ...]:
        """Return the descriptor's declared scalar-joint order."""
        if not declared:
            raise _unsupported(f"{field}.joints", "an articulation with no scalar joints")
        return declared

    def _add_prop(
        self,
        spec: mujoco.MjSpec,
        index: int,
        config: PropConfig,
    ) -> _PropPlan:
        """Attach one interactive ``PropConfig`` and return its build plan."""
        field = f"props[{index}][{config.name!r}]"
        if config.type not in _SUPPORTED_PROP_TYPES:
            raise _unsupported(
                f"{field}.type",
                f"prop type {config.type!r}",
                f"supported prop types are {list(_SUPPORTED_PROP_TYPES)}",
            )
        asset = config.asset
        if asset is None:
            raise _unsupported(f"{field}.asset", "a missing articulation asset path")
        suffix = os.path.splitext(os.fspath(asset))[1].lower()
        if suffix in _UNSUPPORTED_PROP_ASSET_SUFFIXES:
            raise _unsupported(
                f"{field}.asset",
                "prop asset format",
                f"{suffix!r} assets are not supported; provide an MJCF asset",
            )
        try:
            child = mujoco.MjSpec.from_file(os.fspath(asset))
        except ValueError as exc:
            raise _unsupported(f"{field}.asset", "MJCF prop asset", str(exc)) from exc
        self._align_options(spec, child)
        root = _single_root(child, field=f"{field}.asset", feature="a single-root prop asset")
        if list(child.worldbody.geoms):
            raise _unsupported(f"{field}.asset", "worldbody-level geometry in a prop asset")
        try:
            declared = validate_joints(config)
        except ValueError as exc:
            raise _unsupported(
                f"{field}.joints",
                "articulation prop joint declaration",
                str(exc),
            ) from exc
        try:
            latch = validate_latch(config, declared)
        except ValueError as exc:
            raise _unsupported(
                f"{field}.latch",
                "articulation prop latch declaration",
                str(exc),
            ) from exc
        is_free = config.type == "free_articulation"
        all_free = [
            joint for joint in child.joints if int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        root_free = [
            joint for joint in root.joints if int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if is_free:
            if len(all_free) != 1 or len(root_free) != 1 or len(list(root.joints)) != 1:
                raise _unsupported(
                    f"{field}.type",
                    "a free articulation asset without exactly one root free joint",
                    f"root joints {[(joint.name, int(joint.type)) for joint in root.joints]!r}",
                )
        elif all_free:
            raise _unsupported(
                f"{field}.type",
                "an anchored articulation asset with a free joint",
                "use type: free_articulation for a free root",
            )
        asset_joints = tuple(
            joint.name
            for joint in child.joints
            if int(joint.type) != int(mujoco.mjtJoint.mjJNT_FREE)
        )
        if any(not name for name in asset_joints):
            raise _unsupported(f"{field}.asset", "unnamed prop joint")
        missing = sorted(set(declared) - set(asset_joints))
        if missing:
            raise _unsupported(
                f"{field}.joints",
                "declared joints missing from the prop asset",
                repr(missing),
            )
        undeclared = sorted(set(asset_joints) - set(declared))
        if undeclared:
            raise _unsupported(
                f"{field}.joints",
                "prop asset joints not declared in PropConfig.joints",
                repr(undeclared),
            )
        for joint_name, params in declared.items():
            joint = child.joint(joint_name)
            if joint is None:
                raise _unsupported(
                    f"{field}.joints[{joint_name!r}]",
                    "a joint missing from the prop asset",
                )
            joint_type = int(joint.type)
            if joint_type not in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            ):
                raise _unsupported(
                    f"{field}.joints[{joint_name!r}]",
                    "a non-scalar prop joint",
                    f"type {joint_type}",
                )
            joint.ref = float(params["init"])
            if params.get("damping_declared"):
                joint.damping = np.array([float(params["damping"]), 0.0, 0.0], dtype=np.float64)
            declared_range = params["range"]
            if declared_range is not None:
                joint.range = np.array(
                    [float(declared_range[0]), float(declared_range[1])],
                    dtype=np.float64,
                )
                joint.limited = int(mujoco.mjtLimited.mjLIMITED_TRUE)
        actuated = [name for name, params in declared.items() if params["mode"] == "actuated"]
        if is_free and actuated:
            raise _unsupported(
                f"{field}.joints",
                "actuated free-articulation joints",
                "free-articulation props are passive-only in this slice",
            )
        existing_actuators = _named_actuators(child, field=f"{field}.asset")
        if existing_actuators and actuated:
            raise _unsupported(
                f"{field}.joints",
                "actuated prop joints mixed with asset actuators",
                f"asset declares {list(existing_actuators)!r}",
            )
        generated: list[_GeneratedActuator] = []
        for joint_name in actuated:
            params = declared[joint_name]
            generated.append(
                _GeneratedActuator(
                    name=f"{config.name}__{joint_name}__position",
                    joint_name=joint_name,
                    kind="position",
                    gain=float(params["stiffness"]),
                )
            )
        for actuator in generated:
            self._add_generated_actuator(child, actuator)
        self._apply_prop_effort_limits(child, declared, field)
        actuator_names = (
            tuple(actuator.name for actuator in generated) if generated else existing_actuators
        )
        body_names = _subtree_body_names(root, field=f"{field}.asset")
        frame = spec.worldbody.add_frame(name=f"__prop_{config.name}_attach")
        spec.attach(child, prefix="", suffix="", frame=frame)
        return _PropPlan(
            name=config.name,
            kind="free_articulation" if is_free else "articulation",
            is_free=is_free,
            root_body=root.name,
            body_names=body_names,
            joint_names=tuple(declared),
            actuator_names=actuator_names,
            site_names=_root_sites(root),
            geom_names=_root_geoms(root),
            camera_names=_root_cameras(root),
            latch=latch,
        )

    def _apply_prop_effort_limits(
        self,
        child: mujoco.MjSpec,
        declared: dict[str, dict],
        field: str,
    ) -> None:
        """Apply declared prop effort limits to matching child actuators."""
        for joint_name, params in declared.items():
            limit = params["effort_limit"]
            if limit is None:
                continue
            targets = [
                actuator
                for actuator in child.actuators
                if actuator.trntype == int(mujoco.mjtTrn.mjTRN_JOINT)
                and actuator.target == joint_name
            ]
            if not targets:
                if params["mode"] == "actuated":
                    raise _unsupported(
                        f"{field}.joints[{joint_name!r}].effort_limit",
                        "actuated joint effort_limit without a native actuator",
                    )
                continue
            for actuator in targets:
                actuator.forcelimited = int(mujoco.mjtLimited.mjLIMITED_TRUE)
                actuator.forcerange = [-float(limit), float(limit)]

    def _add_asset_instance(
        self,
        spec: mujoco.MjSpec,
        index: int,
        asset: AssetInstance,
    ) -> _PropPlan:
        """Attach one MJCF file asset instance as a static or free prop."""
        field = f"asset_instances[{index}][{asset.id!r}]"
        if asset.pose.frame != "world":
            raise _unsupported(f"{field}.pose.frame", "non-world asset poses")
        try:
            select_asset_format(asset.asset, ("mjcf",))
        except AssetRefError as exc:
            raise _unsupported(f"{field}.asset", "file-asset format", str(exc)) from exc
        path = asset.asset.mjcf
        if path is None:
            raise _unsupported(f"{field}.asset", "a missing MJCF asset path")
        child = mujoco.MjSpec.from_file(os.fspath(path))
        self._align_options(spec, child)
        root = _single_root(child, field=f"{field}.asset", feature="a single-root asset")
        if list(child.worldbody.geoms):
            raise _unsupported(f"{field}.asset", "worldbody-level geometry in an asset")
        free_joints = [
            joint for joint in root.joints if int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        all_free = [
            joint for joint in child.joints if int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if asset.kind == "static_rigid":
            if all_free or len(list(child.joints)) != 0:
                raise _unsupported(
                    f"{field}.kind",
                    "a static rigid asset with joints",
                    "use kind: dynamic_rigid for a free prop",
                )
            is_free = False
        else:
            if len(all_free) != 1 or len(free_joints) != 1:
                raise _unsupported(
                    f"{field}.kind",
                    "a dynamic rigid asset without exactly one root free joint",
                )
            for joint in child.joints:
                joint_type = int(joint.type)
                if joint_type in (
                    int(mujoco.mjtJoint.mjJNT_FREE),
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    continue
                raise _unsupported(
                    f"{field}.kind",
                    "a prop with non-scalar internal joints",
                    f"joint {joint.name!r} has type {joint_type}",
                )
            is_free = True
        if not asset.collision:
            for geom in child.geoms:
                geom.contype = 0
                geom.conaffinity = 0
        body_names = _subtree_body_names(root, field=f"{field}.asset")
        scalar_joints = tuple(
            name
            for name in _named_joints(child, field=f"{field}.asset")
            if name not in {joint.name for joint in all_free if joint.name}
        )
        actuator_names = _named_actuators(child, field=f"{field}.asset")
        site_names = _root_sites(root)
        geom_names = _root_geoms(root)
        camera_names = _root_cameras(root)
        frame = spec.worldbody.add_frame(name=f"__prop_{asset.id}_attach")
        frame.pos = np.array([float(value) for value in asset.pose.xyz], dtype=np.float64)
        frame.quat = np.array([float(value) for value in asset.pose.quat_wxyz], dtype=np.float64)
        spec.attach(child, prefix="", suffix="", frame=frame)
        return _PropPlan(
            name=asset.id,
            kind="rigid",
            is_free=is_free,
            root_body=root.name,
            body_names=body_names,
            joint_names=scalar_joints,
            actuator_names=actuator_names,
            site_names=site_names,
            geom_names=geom_names,
            camera_names=camera_names,
        )

    def _add_camera(
        self,
        spec: mujoco.MjSpec,
        config: CameraConfig,
        *,
        owner: _CameraOwner,
        owner_name: str | None,
        field: str,
        allowed_bodies: tuple[str, ...],
    ) -> _CameraPlan:
        """Validate mount ownership and inject one declared camera."""
        if "rgb" not in config.streams:
            raise _unsupported(
                field,
                "depth-only camera stream",
                "CameraFrame.rgb is required",
            )
        if owner == "world":
            if config.body is not None:
                raise _unsupported(
                    field,
                    "camera mount",
                    f"a world camera must not name a body, got {config.body!r}",
                )
            parent = spec.worldbody
            mount_body: str | None = None
        else:
            body = config.body
            if body is None:
                raise _unsupported(
                    field,
                    "camera mount",
                    "a body camera must name a body, got None",
                )
            if body not in allowed_bodies:
                raise _unsupported(
                    field,
                    "camera mount",
                    f"body {body!r} is not one of the declaring owner's bodies "
                    f"{list(allowed_bodies)!r}",
                )
            parent = spec.body(body)
            if parent is None:
                raise _unsupported(
                    field,
                    "camera mount",
                    f"body {body!r} did not resolve after attachment",
                )
            mount_body = body
        existing_camera_names = {camera.name for camera in spec.cameras if camera.name}
        if config.name in existing_camera_names:
            raise _unsupported(
                "scene",
                "duplicate camera names after attachment",
                repr(config.name),
            )
        parent.add_camera(
            name=config.name,
            pos=config.position,
            quat=[float(value) for value in _camera_quat(config)],
            fovy=_camera_fovy(config),
        )
        return _CameraPlan(
            name=config.name,
            owner=owner,
            owner_name=owner_name,
            mount_body=mount_body,
            config=config,
        )

    def _assert_unique_names(self, spec: mujoco.MjSpec) -> None:
        """Fail fast when attached subtrees collide in one MuJoCo namespace."""
        for kind, entries in (
            ("body", spec.bodies),
            ("joint", spec.joints),
            ("actuator", spec.actuators),
            ("camera", spec.cameras),
        ):
            names = [element.name for element in entries if element.name]
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise _unsupported(
                    "scene",
                    f"duplicate {kind} names after attachment",
                    repr(duplicates),
                )
