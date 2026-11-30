"""IsaacLab prop backend face.

The neutral ``unigym.props`` manager resolves this object through
:attr:`BackendBindings.prop_backend`; it owns the type -> handler registry, the
scene-cfg builder (``scene_fields``) and the lazy cfg-class resolver.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from unigym.props.base import PropHandler, PropConfig

from .handlers import (
    BallProp,
    BoxProp,
    FreeArticulationProp,
    GenericProp,
    PrimitiveProp,
    PropArticulation,
    UsdArticulationProp,
)
from .spawn import _build_actuators, _build_urdf_spawn, _build_usd_spawn, _resolve

if TYPE_CHECKING:  # pragma: no cover - typing-only
    import numpy as np
    from numpy.typing import NDArray

#: type -> handler class (the isaaclab handler registry)
_REGISTRY: dict[str, type[PropHandler]] = {
    "sphere": BallProp,
    "rigid_object": GenericProp,
    "usd": GenericProp,
    "articulation": PropArticulation,
    "usd_articulation": UsdArticulationProp,
    "free_articulation": FreeArticulationProp,
    "container": BoxProp,
    "table": BoxProp,
    "box": BoxProp,
    "cylinder": PrimitiveProp,
    "capsule": PrimitiveProp,
}

#: public compatibility name -> handler class
_CLASSES: dict[str, type[PropHandler]] = {
    cls.__name__: cls
    for cls in (
        BallProp,
        GenericProp,
        PropArticulation,
        UsdArticulationProp,
        FreeArticulationProp,
        BoxProp,
        PrimitiveProp,
    )
}


def _prop_handlers(env: object) -> list[PropHandler]:
    """The prop manager's handlers at call time (empty without a manager)."""
    manager = getattr(env, "prop_manager", None)
    return list(getattr(manager, "_handlers", None) or []) if manager is not None else []


def _detached_f64(value: object) -> "NDArray[np.float64]":
    """Detached CPU float64 numpy copy of a tensor-like value."""
    import numpy as np
    import torch

    return np.array(torch.as_tensor(value).detach().cpu().numpy(), dtype=np.float64, copy=True)


class IsaacLabPropBackend:
    """Prop backend face for ``isaaclab2`` (scene-cfg-first form)."""

    name = "isaaclab2"
    #: scene-cfg-first form; MjSpec injection is a no-op
    injects_mjspec = False
    handler_registry = _REGISTRY

    def handler_for(self, spec: PropConfig) -> type[PropHandler]:
        """Return the handler class declared for ``spec.type`` (fail fast)."""
        try:
            return _REGISTRY[spec.type]
        except KeyError:
            known = ", ".join(sorted(_REGISTRY))
            raise ValueError(
                f"prop {spec.name!r}: unknown type {spec.type!r} "
                f"(known: {known}); a plane is static scene geometry and "
                f"cannot be a dynamic prop body"
            ) from None

    def compat(self, name: str) -> type[PropHandler]:
        """Resolve a legacy public handler class name."""
        return _CLASSES[name]

    def build_handler(
        self, spec: PropConfig, *, num_envs: int, device: str, base_dir: str | None = None
    ) -> PropHandler:
        """Instantiate the declared handler for one spec."""
        return self.handler_for(spec)(spec, num_envs=num_envs, device=device, base_dir=base_dir)

    def resolve_classes(self, classes=None) -> dict:
        """The lazy isaaclab cfg-class table (compat for the director)."""
        return _resolve(classes)

    def scene_fields(self, manager, *, classes=None) -> dict:
        """``{scene_field: cfg}`` for the isaaclab scene cfg (pre-clone)."""
        c = self.resolve_classes(classes)
        fields: dict[str, Any] = {}
        for handler in manager._handlers:
            name, cfg = handler.setup_scene(classes=c)
            fields[f"prop_{name}"] = cfg
        return fields

    def get_world_poses_f64(
        self, env: object
    ) -> dict[str, tuple["NDArray[np.float64]", "NDArray[np.float64]"]]:
        """Detached f64 prop poses in env-major order (free and articulated).

        Reads each handler's live ``_asset.data`` root pose.  A handler with
        no spawned asset/data is skipped (no stale fallback).  IsaacLab 2
        quaternions are already wxyz; no reorder is needed.
        """
        out: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
        for handler in _prop_handlers(env):
            asset = getattr(handler, "_asset", None)
            data = getattr(asset, "data", None)
            if data is None:
                continue
            root_pos = getattr(data, "root_pos_w", None)
            root_quat = getattr(data, "root_quat_w", None)
            if root_pos is None or root_quat is None:
                continue
            out[handler.spec.name] = (_detached_f64(root_pos), _detached_f64(root_quat))
        return out

    def get_joint_states_f64(
        self, env: object
    ) -> dict[str, dict[str, dict[str, "NDArray[np.float64]"]]]:
        """Detached f64 articulated-prop joint pos/vel in env-major order.

        Only handlers with a spawned asset/data and declared joint names are
        reported; missing live data is skipped (no stale fallback).
        """
        out: dict[str, dict[str, dict[str, NDArray[np.float64]]]] = {}
        for handler in _prop_handlers(env):
            asset = getattr(handler, "_asset", None)
            data = getattr(asset, "data", None)
            names = [str(name) for name in getattr(asset, "joint_names", None) or []]
            if data is None or not names:
                continue
            joint_pos = getattr(data, "joint_pos", None)
            joint_vel = getattr(data, "joint_vel", None)
            if joint_pos is None or joint_vel is None:
                continue
            pos = _detached_f64(joint_pos)
            vel = _detached_f64(joint_vel)
            if (
                pos.ndim != 2
                or vel.ndim != 2
                or pos.shape[1] != len(names)
                or vel.shape[1] != len(names)
            ):
                raise ValueError(
                    f"prop {handler.spec.name!r}: joint state shapes {pos.shape}/{vel.shape} "
                    f"do not match {len(names)} declared joints"
                )
            out[handler.spec.name] = {
                name: {"pos": pos[:, index], "vel": vel[:, index]}
                for index, name in enumerate(names)
            }
        return out

    def inject_spec(self, manager, mjspec) -> None:
        """No-op: the isaaclab form is scene-cfg-first (see ``scene_fields``)."""
        del manager, mjspec


def build_isaaclab_prop_backend() -> IsaacLabPropBackend:
    """Registry factory: the isaaclab prop backend face."""
    return IsaacLabPropBackend()


__all__ = [
    "IsaacLabPropBackend",
    "build_isaaclab_prop_backend",
    "_build_actuators",
    "_build_urdf_spawn",
    "_build_usd_spawn",
    "_resolve",
]
