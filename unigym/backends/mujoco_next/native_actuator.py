"""Native MuJoCo actuator config, classifier and compiled-map helpers.

This module owns the backend-local native actuator record, the classification
of compiled fixed-gain/bias actuators into native joint targets, and the
immutable compiled native actuator map.  The neutral contract never sees
actuator names or control indices.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import mujoco

from unigym.backend_contract import BackendInvariantError

from ._index import _object_id

__all__ = ["MujocoNativeActuatorConfig", "NativeTargetKind"]


NativeTargetKind = Literal["position", "velocity", "torque"]
_NATIVE_TARGET_KINDS: tuple[NativeTargetKind, ...] = ("position", "velocity", "torque")


@dataclass(frozen=True, slots=True)
class MujocoNativeActuatorConfig:
    """One compiled MuJoCo actuator that carries a native joint target.

    This is backend-local data: the neutral contract never sees actuator names
    or control indices.  ``ctrl_index`` is the actuator's first ``ctrl`` slot
    and ``gear`` is its compiled first gear ratio; ``ctrl_range`` is the
    compiled control range when the actuator is control-limited.
    """

    name: str
    joint_name: str
    target_kind: NativeTargetKind
    ctrl_index: int
    gear: float = 1.0
    ctrl_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise BackendInvariantError(
                f"native actuator name must be non-empty, got {self.name!r}"
            )
        if not isinstance(self.joint_name, str) or not self.joint_name:
            raise BackendInvariantError(
                f"native actuator joint_name must be non-empty, got {self.joint_name!r}"
            )
        if self.target_kind not in _NATIVE_TARGET_KINDS:
            raise BackendInvariantError(
                f"native actuator target_kind must be one of {_NATIVE_TARGET_KINDS!r}, "
                f"got {self.target_kind!r}"
            )
        if isinstance(self.ctrl_index, bool) or not isinstance(self.ctrl_index, int):
            raise BackendInvariantError(
                f"native actuator ctrl_index must be an int, got {type(self.ctrl_index).__name__}"
            )
        if self.ctrl_index < 0:
            raise BackendInvariantError(
                f"native actuator ctrl_index must be non-negative, got {self.ctrl_index!r}"
            )
        if isinstance(self.gear, bool) or not isinstance(self.gear, (int, float)):
            raise BackendInvariantError(
                f"native actuator gear must be a finite number, got {type(self.gear).__name__}"
            )
        gear = float(self.gear)
        if not math.isfinite(gear) or gear == 0.0:
            raise BackendInvariantError(
                f"native actuator gear must be finite and non-zero, got {gear!r}"
            )
        if self.ctrl_range is not None:
            lower, upper = self.ctrl_range
            if not isinstance(lower, (int, float)) or not isinstance(upper, (int, float)):
                raise BackendInvariantError(
                    f"native actuator ctrl_range must be a pair of numbers, got {self.ctrl_range!r}"
                )
            if (
                not math.isfinite(float(lower))
                or not math.isfinite(float(upper))
                or not float(lower) < float(upper)
            ):
                raise BackendInvariantError(
                    f"native actuator ctrl_range must be finite with lower < upper, "
                    f"got {self.ctrl_range!r}"
                )


def _require_native_actuators(
    value: Mapping[str, MujocoNativeActuatorConfig] | None,
    *,
    joint_names: tuple[str, ...],
) -> Mapping[str, MujocoNativeActuatorConfig] | None:
    """Return an immutable, consistent native actuator map, or ``None``."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise BackendInvariantError(
            f"native_actuators must be a mapping or None, got {type(value).__name__}"
        )
    if not value:
        raise BackendInvariantError(
            "native_actuators must be a non-empty mapping or None; use None for no native control"
        )
    joint_set = set(joint_names)
    pairs: set[tuple[str, str]] = set()
    result: dict[str, MujocoNativeActuatorConfig] = {}
    for key, config in value.items():
        if not isinstance(key, str) or not key:
            raise BackendInvariantError(
                f"native actuator keys must be non-empty str names, got {key!r}"
            )
        if not isinstance(config, MujocoNativeActuatorConfig):
            raise BackendInvariantError(
                f"native_actuators[{key!r}] must be a MujocoNativeActuatorConfig, "
                f"got {type(config).__name__}"
            )
        if config.name != key:
            raise BackendInvariantError(
                f"native actuator key {key!r} does not match config name {config.name!r}"
            )
        if config.joint_name not in joint_set:
            raise BackendInvariantError(
                f"native actuator {key!r} targets unknown joint {config.joint_name!r}; "
                f"available: {list(joint_names)!r}"
            )
        pair = (config.joint_name, config.target_kind)
        if pair in pairs:
            raise BackendInvariantError(
                f"multiple native {config.target_kind!r} actuators target joint "
                f"{config.joint_name!r}; the neutral joint-addressed path is ambiguous"
            )
        pairs.add(pair)
        result[key] = config
    return MappingProxyType(result)


def _native_target_kind(model: mujoco.MjModel, actuator: int) -> NativeTargetKind:
    """Classify one compiled actuator's native control law as a joint target kind.

    MuJoCo does not retain the XML shortcut tag, so the compiled fixed-gain and
    bias coefficients are the authority: ``bias=none`` with unit gain is a
    torque/force actuator, and an affine bias is a position or velocity servo
    only when it is exactly a shortcut signature.
    """
    gain = int(model.actuator_gaintype[actuator])
    bias = int(model.actuator_biastype[actuator])
    gain_scale = float(model.actuator_gainprm[actuator, 0])
    if gain != int(mujoco.mjtGain.mjGAIN_FIXED):
        raise BackendInvariantError(
            "the mujoco_next backend supports only fixed-gain actuators; "
            f"actuator id {actuator} has gain type {gain}"
        )
    if bias == int(mujoco.mjtBias.mjBIAS_NONE):
        if gain_scale != 1.0:
            raise BackendInvariantError(
                "a native torque actuator must compile with gainprm[0] == 1 so "
                f"ctrl is a joint-space torque; actuator id {actuator} has "
                f"gainprm[0] {gain_scale!r}"
            )
        return "torque"
    if bias == int(mujoco.mjtBias.mjBIAS_AFFINE):
        biasprm = model.actuator_biasprm[actuator]
        offset = float(biasprm[0])
        position_coeff = float(biasprm[1])
        velocity_coeff = float(biasprm[2])
        if offset == 0.0:
            if position_coeff != 0.0 and velocity_coeff == 0.0 and gain_scale == -position_coeff:
                return "position"
            if velocity_coeff != 0.0 and position_coeff == 0.0 and gain_scale == -velocity_coeff:
                return "velocity"
    raise BackendInvariantError(
        "the mujoco_next backend supports only native position, velocity or "
        f"torque actuators; actuator id {actuator} has gain type {gain}, "
        f"bias type {bias}, gainprm[0] {gain_scale!r} and "
        f"biasprm {[float(value) for value in model.actuator_biasprm[actuator, :3]]!r}"
    )


def _native_map(
    model: mujoco.MjModel,
    actuator_names: tuple[str, ...],
    joint_names: tuple[str, ...],
) -> Mapping[str, MujocoNativeActuatorConfig] | None:
    """Resolve compiled actuators into the backend-local native map."""
    if not actuator_names:
        return None
    joint_name_by_id = {
        _object_id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name, kind="joint"): name
        for name in joint_names
    }
    result: dict[str, MujocoNativeActuatorConfig] = {}
    seen: set[tuple[str, str]] = set()
    for name in actuator_names:
        actuator = _object_id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), name, kind="actuator")
        transmission = int(model.actuator_trntype[actuator])
        if transmission != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise BackendInvariantError(
                "the mujoco_next backend supports only joint-transmission "
                f"actuators; actuator {name!r} uses transmission {transmission}"
            )
        joint_id = int(model.actuator_trnid[actuator, 0])
        joint_name = joint_name_by_id.get(joint_id)
        if joint_name is None:
            raise BackendInvariantError(
                "the mujoco_next backend requires actuators to target a declared "
                f"scalar joint; actuator {name!r} targets joint id {joint_id}"
            )
        if int(model.actuator_ctrlnum[actuator]) != 1:
            raise BackendInvariantError(
                "the mujoco_next backend supports only single-input actuators; "
                f"actuator {name!r} has {int(model.actuator_ctrlnum[actuator])} ctrl inputs"
            )
        target_kind = _native_target_kind(model, actuator)
        pair = (joint_name, target_kind)
        if pair in seen:
            raise BackendInvariantError(
                f"multiple native {target_kind!r} actuators target joint {joint_name!r}; "
                "the neutral joint-addressed path is ambiguous"
            )
        seen.add(pair)
        ctrl_range = (
            (
                float(model.actuator_ctrlrange[actuator, 0]),
                float(model.actuator_ctrlrange[actuator, 1]),
            )
            if bool(model.actuator_ctrllimited[actuator])
            else None
        )
        result[name] = MujocoNativeActuatorConfig(
            name=name,
            joint_name=joint_name,
            target_kind=target_kind,
            ctrl_index=int(model.actuator_ctrladr[actuator]),
            gear=float(model.actuator_gear[actuator, 0]),
            ctrl_range=ctrl_range,
        )
    return MappingProxyType(result)
