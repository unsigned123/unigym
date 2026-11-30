"""Camera section parsing for a run.

This module owns the ``cameras:`` grammar plus the ``observations.camera``
selection and recorder references.  The manager factory consumes the resulting
:class:`CameraConfig`; it never parses raw config.  The package stays
numpy/torch-only at import time (no backend import).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from unigym._typing import JsonValue, is_json_object

from .base import CameraRigConfig, fold_declared_intervals

if TYPE_CHECKING:
    from unigym.robots.base import RobotProfile

__all__ = [
    "CameraConfig",
    "mount_body_cameras",
    "parse_camera_config",
]


@dataclass(frozen=True)
class CameraConfig:
    """The parsed camera request (declarations + selection + refs)."""

    declared: tuple[CameraRigConfig, ...]
    obs_names: frozenset[str]
    enable_cameras: bool
    refs: frozenset[str]
    #: The policy control rate folded into declared intervals; the manager's
    #: wall render scheduler uses the same value.
    policy_hz: float | None = None


def mount_body_cameras(
    cameras: JsonValue,
    profiles: Mapping[str, RobotProfile],
    asset_formats: Mapping[str, str],
) -> JsonValue:
    """Fill each body camera's explicit mount from the effective profile.

    The run layer owns the effective profile, so a ``body`` rig that declares
    neither ``attach`` nor an explicit ``prim_path`` receives the profile's
    ``base_body`` native name as its explicit ``attach``.  There is no
    implicit mount: a profile without a base body leaves the camera untouched
    and the backend boundary fails with the declared body names.
    """
    if not isinstance(cameras, list) or not cameras:
        return cameras
    profile_name, profile = next(iter(profiles.items()), (None, None))
    if profile is None or profile_name is None or profile.base_body is None:
        return cameras
    asset_format = asset_formats.get(profile_name)
    if not asset_format:
        return cameras
    native = profile.body_bindings[profile.base_body].names.get(asset_format)
    if not native:
        return cameras
    out: list[JsonValue] = []
    for entry in cameras:
        rig_value = entry.get("rig") if is_json_object(entry) else None
        if not is_json_object(entry) or not is_json_object(rig_value):
            out.append(entry)
            continue
        rig = dict(rig_value)
        rtype = str(rig.get("type", "")).strip().lower()
        if rtype != "body" or str(rig.get("attach") or "").strip():
            out.append(entry)
            continue
        if rig.get("prim_path") is not None:
            out.append(entry)
            continue
        rig["attach"] = native
        updated = dict(entry)
        updated["rig"] = rig
        out.append(updated)
    return out


def parse_camera_config(
    cameras: JsonValue,
    *,
    obs_cameras: Iterable[str],
    enable_cameras: bool,
    recorder_ref: str | None,
    policy_hz: float | None,
    config_path: str,
) -> CameraConfig:
    """Parse ``cameras:`` + ``observations.camera`` + the recorder reference.

    Ownership is limited to the section grammar and name selection: duplicate
    declared names and observation camera names that are not declared fail
    fast.  The backend capability gate (``--enable_cameras``) and recorder
    RGB/ref validation stay in their factories.
    """
    declared = tuple(fold_declared_intervals(cameras, policy_hz))
    names = [spec.name for spec in declared]
    duplicate = sorted({name for name in names if names.count(name) > 1})
    if duplicate:
        raise ValueError(f"{config_path}: duplicate camera names in yaml cameras: {duplicate}")
    obs_names = frozenset(str(name) for name in (obs_cameras or ()))
    available = {spec.name for spec in declared}
    unknown = sorted(obs_names - available)
    if unknown:
        raise ValueError(
            f"{config_path}: observations.camera names unknown cameras {unknown}; "
            f"declared cameras: {sorted(available)}"
        )
    refs = frozenset({str(recorder_ref)}) if recorder_ref else frozenset()
    return CameraConfig(
        declared=declared,
        obs_names=obs_names,
        enable_cameras=bool(enable_cameras),
        refs=refs,
        policy_hz=policy_hz,
    )


def policy_hz(policy_dt: float | None) -> float | None:
    """The wall render scheduler's clock (camera_contract §16).

    ``1 / policy_dt`` where ``policy_dt`` is the EFFECTIVE policy period
    (binding-declared or the adapter fallback); None when no positive period
    is declared (probe doubles).
    """
    dt = float(policy_dt or 0.0)
    return (1.0 / dt) if dt > 0 else None
