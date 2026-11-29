"""Camera, contact, recorder, director and event construction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue, is_json_object
from unigym.recorder import build_recorder

from unigym.run._config import _config_dict, _lighting_json, _policy_hz

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.backends.compose import BackendRuntime
    from unigym.cameras.manager import CameraManager
    from unigym.contacts.manager import ContactManager
    from unigym.env.obs import ObservationConfig
    from unigym.props.base import PropManager
    from unigym.recorder import Recorder
    from unigym.robots.base import RobotProfile
    from unigym.run.spec import RunSpec


class _SensingBundle(TypedDict):
    camera_manager: CameraManager | None
    contact_manager: ContactManager | None
    effective_lighting: JsonValue
    director_cfg: dict[str, JsonValue] | None
    events_cfg: object | None
    """Backend-built DR events object; opaque to the run layer."""
    recorder: Recorder | None
    """The sync output recorder; ``None`` for an external-only build."""


def _fixture_prop_names(prop_manager: PropManager | None) -> set[str]:
    """Contact-owner fixture classification for the declared props.

    Anchored articulated props (``articulation`` / ``usd_articulation``) are
    fixtures; every free/rigid kind -- including ``free_articulation`` -- is an
    object.  A fixture ref for a free prop therefore fails inventory resolution
    with candidates instead of silently flipping ownership.
    """
    if prop_manager is None:
        return set()
    return {s.name for s in prop_manager.specs if s.type in ("articulation", "usd_articulation")}


def _camera_base_mount(
    cameras_cfg: JsonValue,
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
    if not isinstance(cameras_cfg, list) or not cameras_cfg:
        return cameras_cfg
    profile_name, profile = next(iter(profiles.items()), (None, None))
    if profile is None or profile_name is None or profile.base_body is None:
        return cameras_cfg
    asset_format = asset_formats.get(profile_name)
    if not asset_format:
        return cameras_cfg
    native = profile.body_bindings[profile.base_body].names.get(asset_format)
    if not native:
        return cameras_cfg
    out: list[JsonValue] = []
    for entry in cameras_cfg:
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


def _build_sensing(
    spec: RunSpec,
    cfg: dict[str, JsonValue],
    runtime: BackendRuntime,
    device: str,
    num_envs: int,
    profiles: Mapping[str, RobotProfile],
    asset_formats: Mapping[str, str],
    articulation_body_sets: Mapping[str, Mapping[str, tuple[str, ...]]],
    contact_assets: Mapping[str, str],
    adapter: Adapter,
    policy_dt: float,
    prop_manager: PropManager | None,
    observations: ObservationConfig,
    *,
    with_recorder: bool,
) -> _SensingBundle:
    """Step 2: camera/contact managers + lighting/director/events/recorder.

    ``with_recorder`` is false only for an external-only build: the recorder is
    a sync output resource and must not be constructed there.
    """
    backend_label = runtime.spec.name
    # camera manager built from the declared cameras + observations.camera
    # (sensors must join the scene cfg prior to cloning; also feeds the
    # backend capability gate).  Requires --enable_cameras (kit camera
    # pipeline); depth alias obs keys are served only by an explicitly
    # declared ``depth`` camera.
    # An enabled recorder's camera_ref is passed as a ref so a video-only
    # rig (not consumed by the adapter) is instantiated too.
    from unigym.cameras import build_camera_manager
    from unigym.contacts import build_contact_manager

    rec_cfg = _config_dict(cfg.get("recorder")) or {}
    rec_ref = rec_cfg.get("camera_ref") if rec_cfg.get("enabled") else None
    cameras_cfg = _camera_base_mount(cfg.get("cameras"), profiles, asset_formats)
    camera_face = runtime.bindings.camera_backend
    rig_builder = camera_face() if camera_face is not None else None
    camera_manager = build_camera_manager(
        cameras_cfg,
        observations.camera,
        enable_cameras=spec.enable_cameras,
        refs=[rec_ref] if rec_ref else None,
        backend=backend_label,
        policy_hz=_policy_hz(policy_dt),
        num_envs=num_envs,
        rig_builder=rig_builder,
    )
    if camera_manager is not None:
        print(
            f"[collect] cameras enabled: {camera_manager.names} "
            f"(keys: {sorted(str(k) for k in camera_manager.camera_keys())})",
            flush=True,
        )
    # contact manager built from the declared contact groups, BEFORE the
    # env (its ContactSensorCfgs must join the scene cfg prior to cloning on
    # isaaclab; docs/contracts/contacts_contract.md).  No ``contacts:`` section ->
    # None -> zero code paths in the env (baseline protocol).
    # Every group body is an explicit typed {owner: ...} ref; the run layer
    # supplies the articulation order/body-set table and the declared prop
    # names, and the backend resolves refs against its native inventory.
    contact_manager = build_contact_manager(
        cfg.get("contacts"),
        backend=backend_label,
        device=device,
        articulation_names=tuple(art.name for art in spec.articulations),
        articulation_body_sets=articulation_body_sets,
        prop_names=([s.name for s in prop_manager.specs] if prop_manager is not None else None),
        articulated_props=(_fixture_prop_names(prop_manager) if prop_manager is not None else None),
        contact_assets=dict(contact_assets),
        contact_factory=runtime.bindings.contact_backend,
    )
    if contact_manager is not None and prop_manager is not None:
        # object props used as contact sensors must activate the physics
        # contact reporter before the scene spawn (IsaacLab2 spawner form).
        prop_manager.require_contact_sensors(contact_manager.referenced_prop_names())
    # default lights: a textured usd prop on isaaclab without scene
    # fill light renders as a black silhouette -- when the config declares
    # NO env.lighting and a usd prop is present, enable dome + distant by
    # default (an explicit env.lighting section always wins verbatim;
    # dome_intensity: 0 disables the fill light).
    env_section = _config_dict(cfg.get("env")) or {}
    effective_lighting: JsonValue = env_section.get("lighting")
    if (
        effective_lighting is None
        and runtime.spec.default_lighting is not None
        and prop_manager is not None
        and prop_manager.has_usd_props
    ):
        effective_lighting = _lighting_json(runtime.spec.default_lighting)
        print(
            "[collect] usd prop default lights: dome 600 + distant " "(override via env.lighting)",
            flush=True,
        )
    observations.validate(
        articulations=[art.name for art in spec.articulations],
        contacts=[spec.name for spec in (contact_manager.specs if contact_manager else ())],
        objects=(prop_manager.names if prop_manager is not None else ()),
        cameras=(camera_manager.names if camera_manager is not None else ()),
        sites=None,
    )
    if contact_manager is not None:
        print(
            f"[collect] contacts enabled: "
            f"{[s.name for s in contact_manager.specs]} "
            f"(keys: {sorted(contact_manager.keys())})",
            flush=True,
        )
    # director mode : the --direct flag is the ONLY opt-in face.
    # director_cfg rides into the env builders so the mujoco spec-side
    # injection (gripper mocap body + weld slots) happens pre-compile;
    # without --direct it stays None and the model is byte-identical.
    director_cfg: dict[str, JsonValue] | None = None
    if spec.direct:
        director_cfg = {"enabled": True}
        gripper = (_config_dict(cfg.get("director")) or {}).get("gripper")
        if gripper:
            director_cfg["gripper"] = gripper
        print(
            "[collect] director mode ON (--direct): direct.* commands "
            "enabled; episodes touched by commands are marked directed",
            flush=True,
        )
    events_cfg: object | None = None
    randomization = _config_dict(cfg.get("randomization")) or {}
    events_section = randomization.get("events")
    if events_section:
        if runtime.bindings.build_events is None:
            raise ValueError(
                f"the '{backend_label}' backend does not implement " "randomization.events"
            )
        events_factory = runtime.bindings.build_events()
        events_cfg = events_factory(events_section)
    # the recorder binds an explicitly declared in-scene camera
    # only (recorder.camera_ref REQUIRED; no self-built camera path).  The
    # camera_manager MUST be built before this call (above).  An external-only
    # build owns no recorder: the caller records output.
    recorder: Recorder | None = None
    if with_recorder:
        recorder = build_recorder(rec_cfg, num_envs=num_envs, camera_manager=camera_manager)
        if recorder.enabled:
            print(
                f"[collect] camera recording enabled "
                f"(ref {recorder.camera_ref}, env {recorder.record_env}, "
                f"interval {recorder.record_interval})",
                flush=True,
            )
    return {
        "camera_manager": camera_manager,
        "contact_manager": contact_manager,
        "effective_lighting": effective_lighting,
        "director_cfg": director_cfg,
        "events_cfg": events_cfg,
        "recorder": recorder,
    }
