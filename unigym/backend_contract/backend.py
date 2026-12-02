"""The neutral ``Backend`` ABC: the only engine-access surface in the contract.

A backend exposes explicit typed reads and writes for the neutral quantities,
plus ``step``, ``on_reset`` and ``close``.  It also exposes immutable
capabilities/settings and pure scene/articulation/prop descriptors.  It never
owns observations, queries, policy timing, episode bookkeeping or reset
selection, and it has no generic read/write or native-handle escape hatch.

Every read/write method is concrete and raises ``NotImplementedError`` by
default.  A backend implements the quantities it supports and gates optional
ones on the matching capability bool.  Implementations validate arguments at
method entry with the contract validation helpers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from unigym.backend_contract.articulation import BackendArticulation
from unigym.backend_contract.capabilities import BackendCapabilities
from unigym.backend_contract.data import CameraFrame
from unigym.backend_contract.props import BackendProp
from unigym.backend_contract.scene import BackendScene
from unigym.backend_contract.settings import BackendSettings, EnvIds
from unigym.contact_contract import ContactBodyInfo, ContactPointInfo

__all__ = ["Backend"]


class Backend(ABC):
    """Engine owner: typed reads/writes plus step/on_reset/close and descriptors."""

    @property
    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """The backend's immutable capability flags."""

    @property
    @abstractmethod
    def settings(self) -> BackendSettings:
        """The backend's immutable identity, env shape and physics step."""

    @property
    @abstractmethod
    def scene(self) -> BackendScene:
        """The pure scene inventory."""

    @property
    @abstractmethod
    def articulations(self) -> Mapping[str, BackendArticulation]:
        """Articulation descriptors keyed by ``BackendArticulation.name``."""

    @property
    @abstractmethod
    def props(self) -> Mapping[str, BackendProp]:
        """Prop descriptors keyed by ``BackendProp.name``; empty iff unsupported."""

    def read_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return an articulation's ``(position, velocity)`` as ``(N, J)``.

        ``joint_names=None`` selects the articulation's declared joint order;
        otherwise the requested names fix the columns in request order.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.read_articulation_joint_state is not implemented"
        )

    def read_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return a prop's scalar-joint ``(position, velocity)`` as ``(N, J)``.

        ``joint_names=None`` selects the prop's declared joint order; a rigid
        prop has no joints and returns empty ``(N, 0)`` arrays.
        """
        raise NotImplementedError(f"{type(self).__name__}.read_prop_joint_state is not implemented")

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
        """Return ``(position, quaternion_wxyz, linear_velocity, angular_velocity)``."""
        raise NotImplementedError(f"{type(self).__name__}.read_root_state is not implemented")

    def read_body_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        body: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return one body's world ``(position, quaternion_wxyz)`` arrays."""
        raise NotImplementedError(f"{type(self).__name__}.read_body_pose is not implemented")

    def read_site_pose(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        site: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return one site's world ``(position, quaternion_wxyz)`` arrays."""
        raise NotImplementedError(f"{type(self).__name__}.read_site_pose is not implemented")

    def read_com_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(position, linear_velocity)`` for an entity's centre of mass."""
        raise NotImplementedError(f"{type(self).__name__}.read_com_state is not implemented")

    def read_contact_body(
        self,
        env_ids: EnvIds | Sequence[int] | None,
    ) -> ContactBodyInfo:
        """Return the L0 per-body contact snapshot; gated by contact_body_read."""
        raise NotImplementedError(f"{type(self).__name__}.read_contact_body is not implemented")

    def read_contact_points(
        self,
        env_ids: EnvIds | Sequence[int] | None,
    ) -> ContactPointInfo:
        """Return the L1 raw contact points; gated by contact_read."""
        raise NotImplementedError(f"{type(self).__name__}.read_contact_points is not implemented")

    def read_camera_frame(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        camera: str,
    ) -> CameraFrame:
        """Return a neutral camera frame; gated by ``capabilities.camera_read``."""
        raise NotImplementedError(f"{type(self).__name__}.read_camera_frame is not implemented")

    def read_jacobian(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        name: str,
    ) -> NDArray[np.float64]:
        """Return a ``(N, 6, J)`` world-frame Jacobian; gated by ``jacobian_read``."""
        raise NotImplementedError(f"{type(self).__name__}.read_jacobian is not implemented")

    def read_geometry_aabb(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
    ) -> NDArray[np.float64]:
        """Return a world axis-aligned box ``(N, 6)``; gated by ``geometry_read``."""
        raise NotImplementedError(f"{type(self).__name__}.read_geometry_aabb is not implemented")

    def read_geometry_distance(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        other: str,
    ) -> NDArray[np.float64]:
        """Return a minimum surface distance ``(N,)``; gated by ``geometry_read``."""
        raise NotImplementedError(
            f"{type(self).__name__}.read_geometry_distance is not implemented"
        )

    def write_articulation_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute articulation joint position/velocity; gated by ``state_write``."""
        raise NotImplementedError(
            f"{type(self).__name__}.write_articulation_joint_state is not implemented"
        )

    def write_prop_joint_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        prop: str,
        joint_names: Sequence[str],
        position: NDArray[np.float64],
        velocity: NDArray[np.float64] | None = None,
    ) -> None:
        """Write absolute prop scalar-joint position/velocity; gated by ``state_write``."""
        raise NotImplementedError(
            f"{type(self).__name__}.write_prop_joint_state is not implemented"
        )

    def write_root_state(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        name: str,
        position: NDArray[np.float64],
        quaternion_wxyz: NDArray[np.float64],
        linear_velocity: NDArray[np.float64],
        angular_velocity: NDArray[np.float64],
    ) -> None:
        """Write a world-frame root pose/velocity; gated by ``state_write``."""
        raise NotImplementedError(f"{type(self).__name__}.write_root_state is not implemented")

    def write_native_joint_position_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        """Write joint-position targets through the engine's native control path.

        ``target`` is ``(N, J)`` float64 in the explicit ``joint_names`` order.
        A backend without native position control raises
        ``CapabilityNotSupported``; a joint with no matching native path raises
        ``InvalidBackendRequest``.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.write_native_joint_position_target is not implemented"
        )

    def write_native_joint_velocity_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        """Write joint-velocity targets through the engine's native control path.

        ``target`` is ``(N, J)`` float64 in the explicit ``joint_names`` order.
        A backend without native velocity control raises
        ``CapabilityNotSupported``; a joint with no matching native path raises
        ``InvalidBackendRequest``.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.write_native_joint_velocity_target is not implemented"
        )

    def write_native_joint_torque_target(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        target: NDArray[np.float64],
    ) -> None:
        """Write joint-torque targets through the engine's native control path.

        ``target`` is ``(N, J)`` float64 in the explicit ``joint_names`` order.
        A backend without native torque control raises
        ``CapabilityNotSupported``; a joint with no matching native path raises
        ``InvalidBackendRequest``.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.write_native_joint_torque_target is not implemented"
        )

    def write_soft_joint_torque(
        self,
        env_ids: EnvIds | Sequence[int] | None,
        articulation: str,
        joint_names: Sequence[str],
        torque: NDArray[np.float64],
    ) -> None:
        """Apply a joint-space torque through the backend's software control path.

        ``torque`` is ``(N, J)`` float64 in the explicit ``joint_names`` order.
        The write persists until it is rewritten or ``on_reset`` clears it, so
        the caller must rewrite it every control tick.  Gated by
        ``soft_torque_control``.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.write_soft_joint_torque is not implemented"
        )

    def write_model_parameter(
        self,
        name: str,
        fields: Mapping[str, float | NDArray[np.float64]],
    ) -> None:
        """Write provisional model parameters; gated by ``model_edit``."""
        raise NotImplementedError(f"{type(self).__name__}.write_model_parameter is not implemented")

    @abstractmethod
    def step(self, steps: int = 1) -> None:
        """Advance every env by ``steps`` engine substeps of ``physics_dt``."""

    @abstractmethod
    def on_reset(self, env_ids: EnvIds) -> None:
        """Clear engine transients and recompute derived state for ``env_ids``."""

    @abstractmethod
    def close(self) -> None:
        """Release engine resources; idempotent."""

    def __enter__(self) -> Backend:
        """Return the backend for use in a ``with`` statement."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the backend when a ``with`` block exits."""
        self.close()
