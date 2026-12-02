"""Declared-camera rendering through the real ``mujoco_next`` backend."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from unigym.assets.asset_ref import AssetRef
from unigym.backend_contract import (
    BackendClosedError,
    BackendInvariantError,
    InvalidBackendRequest,
    UnknownEntityError,
)
from unigym.backends.mujoco_next import MujocoBackend, MujocoScene
from unigym.backends.mujoco_next.camera import (
    MujocoRenderTarget,
    _MujocoRenderer,
)
from unigym.camera_contract import CameraConfig
from unigym.core.quat import lookat
from unigym.scenes.articulation import ArticulationConfig
from unigym.scenes.scene_ir import Scene

ROBOT = """
<mujoco model="camera_render_robot">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1"/>
    <body name="base" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom name="base_geom" type="box" size="0.1 0.1 0.1" mass="2"/>
      <body name="arm" pos="0 0 0.15">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom name="arm_geom" type="capsule" fromto="0 0 0 0 0 0.3" size="0.04" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

WIDTH = 64
HEIGHT = 48
WORLD_POSITION = (2.0, 0.0, 1.0)


def _write_robot(tmp_path: Path) -> Path:
    path = tmp_path / "robot.xml"
    path.write_text(ROBOT, encoding="utf-8")
    return path


def _world_camera() -> CameraConfig:
    quaternion = tuple(float(value) for value in lookat(WORLD_POSITION, (0.0, 0.0, 0.5)))
    return CameraConfig(
        name="world",
        body=None,
        position=WORLD_POSITION,
        quaternion_wxyz=quaternion,
        width=WIDTH,
        height=HEIGHT,
        hfov_deg=80.0,
    )


def _body_camera(*, far_clip: float = 100.0) -> CameraConfig:
    return CameraConfig(
        name="wrist",
        body="arm",
        position=(0.25, 0.0, 0.1),
        quaternion_wxyz=(0.0, 0.0, 0.0, 1.0),
        width=WIDTH,
        height=HEIGHT,
        hfov_deg=80.0,
        near_clip=0.001,
        far_clip=far_clip,
        streams=("rgb", "depth"),
    )


def _scene(
    tmp_path: Path,
    *,
    with_cameras: bool = True,
    far_clip: float = 100.0,
) -> MujocoScene:
    articulation = ArticulationConfig(
        name="robot",
        model=AssetRef(mjcf=str(_write_robot(tmp_path))),
        root="free",
        cameras=(_body_camera(far_clip=far_clip),) if with_cameras else (),
    )
    scene = Scene(name="camera_reads", cameras=(_world_camera(),) if with_cameras else ())
    return MujocoScene.from_descriptions(scene, [articulation])


def _camera_id(model: mujoco.MjModel, name: str) -> int:
    return int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_CAMERA), name))


def _oracle(
    model: mujoco.MjModel,
    live: mujoco.MjData,
    camera_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    renderer = mujoco.Renderer(model, width=WIDTH, height=HEIGHT)
    data = mujoco.MjData(model)
    data.qpos[:] = live.qpos
    data.qvel[:] = live.qvel
    mujoco.mj_forward(model, data)
    camera = _camera_id(model, camera_name)
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    depth = np.asarray(renderer.render(), dtype=np.float64).copy()
    renderer.disable_depth_rendering()
    renderer.close()
    return rgb, depth


def _live(backend: MujocoBackend, env: int = 0) -> mujoco.MjData:
    # Backend-lane tests need the live data for an independent GL oracle; the
    # neutral contract has no data accessor and no test-only production hook.
    return backend._datas[env]


def test_capabilities_mirror_declared_cameras(tmp_path: Path) -> None:
    backend = MujocoBackend(_scene(tmp_path))
    try:
        capabilities = backend.capabilities
        assert capabilities.camera_read is True
        assert capabilities.camera_rgb is True
        assert capabilities.camera_depth is True
    finally:
        backend.close()


def test_capabilities_stay_false_without_declared_cameras(tmp_path: Path) -> None:
    backend = MujocoBackend(_scene(tmp_path, with_cameras=False))
    try:
        capabilities = backend.capabilities
        assert capabilities.camera_read is False
        assert capabilities.camera_rgb is False
        assert capabilities.camera_depth is False
    finally:
        backend.close()


def test_capabilities_report_depth_only_when_a_camera_declares_it(tmp_path: Path) -> None:
    articulation = ArticulationConfig(
        name="robot",
        model=AssetRef(mjcf=str(_write_robot(tmp_path))),
        root="free",
    )
    scene = MujocoScene.from_descriptions(
        Scene(name="rgb_only", cameras=(_world_camera(),)),
        [articulation],
    )
    backend = MujocoBackend(scene)
    try:
        capabilities = backend.capabilities
        assert capabilities.camera_read is True
        assert capabilities.camera_rgb is True
        assert capabilities.camera_depth is False
    finally:
        backend.close()


def test_world_camera_rgb_matches_the_direct_renderer(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    backend = MujocoBackend(scene)
    try:
        frame = backend.read_camera_frame(None, "world")
        assert frame.rgb.shape == (1, HEIGHT, WIDTH, 3)
        assert frame.rgb.dtype == np.uint8
        assert frame.rgb.flags.c_contiguous
        assert frame.depth is None
        oracle_rgb, _ = _oracle(scene.model, _live(backend), "world")
        np.testing.assert_array_equal(frame.rgb[0], oracle_rgb)
    finally:
        backend.close()


def test_body_camera_rgb_and_raw_depth_match_the_direct_renderer(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    backend = MujocoBackend(scene)
    try:
        frame = backend.read_camera_frame(None, "wrist")
        assert frame.rgb.shape == (1, HEIGHT, WIDTH, 3)
        assert frame.depth is not None
        assert frame.depth.shape == (1, HEIGHT, WIDTH)
        assert frame.depth.dtype == np.float64
        assert frame.depth.flags.c_contiguous
        oracle_rgb, oracle_depth = _oracle(scene.model, _live(backend), "wrist")
        np.testing.assert_array_equal(frame.rgb[0], oracle_rgb)
        np.testing.assert_array_equal(frame.depth[0], oracle_depth)
    finally:
        backend.close()


def test_depth_beyond_far_clip_becomes_inf(tmp_path: Path) -> None:
    scene = _scene(tmp_path, far_clip=0.01)
    backend = MujocoBackend(scene)
    try:
        frame = backend.read_camera_frame(None, "wrist")
        _, raw_depth = _oracle(scene.model, _live(backend), "wrist")
        expected = raw_depth.copy()
        mask = expected > 0.01
        assert mask.any()
        expected[mask] = np.inf
        assert frame.depth is not None
        np.testing.assert_array_equal(frame.depth[0], expected)
    finally:
        backend.close()


def test_env_major_order_and_empty_selection(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    backend = MujocoBackend(scene, num_envs=2)
    try:
        backend.write_root_state(
            None,
            "robot",
            np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]], dtype=np.float64),
            np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
            np.zeros((2, 3), dtype=np.float64),
            np.zeros((2, 3), dtype=np.float64),
        )
        forward = backend.read_camera_frame(None, "wrist")
        assert forward.rgb.shape == (2, HEIGHT, WIDTH, 3)
        assert forward.depth is not None
        assert forward.depth.shape == (2, HEIGHT, WIDTH)
        for env in range(2):
            oracle_rgb, oracle_depth = _oracle(scene.model, _live(backend, env), "wrist")
            np.testing.assert_array_equal(forward.rgb[env], oracle_rgb)
            np.testing.assert_array_equal(forward.depth[env], oracle_depth)

        reversed_frame = backend.read_camera_frame([1, 0], "wrist")
        np.testing.assert_array_equal(reversed_frame.rgb[0], forward.rgb[1])
        np.testing.assert_array_equal(reversed_frame.rgb[1], forward.rgb[0])

        empty = backend.read_camera_frame([], "wrist")
        assert empty.rgb.shape == (0, HEIGHT, WIDTH, 3)
        assert empty.depth is not None
        assert empty.depth.shape == (0, HEIGHT, WIDTH)
    finally:
        backend.close()


def test_world_camera_is_shared_across_envs(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    backend = MujocoBackend(scene, num_envs=2)
    try:
        frame = backend.read_camera_frame(None, "world")
        assert frame.rgb.shape == (2, HEIGHT, WIDTH, 3)
        np.testing.assert_array_equal(frame.rgb[0], frame.rgb[1])
        assert scene.get_camera("world").owner == "world"
        assert scene.owner_of_camera("world") is None
    finally:
        backend.close()


def test_body_camera_tracks_state_after_on_reset(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    backend = MujocoBackend(scene)
    try:
        backend.write_root_state(
            None,
            "robot",
            np.array([[0.4, 0.0, 0.6]], dtype=np.float64),
            np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1, 3), dtype=np.float64),
        )
        backend.write_articulation_joint_state(
            None,
            "robot",
            ("shoulder",),
            np.array([[0.4]], dtype=np.float64),
        )
        backend.on_reset(np.array([0], dtype=np.int64))
        frame = backend.read_camera_frame(None, "wrist")
        oracle_rgb, oracle_depth = _oracle(scene.model, _live(backend), "wrist")
        np.testing.assert_array_equal(frame.rgb[0], oracle_rgb)
        assert frame.depth is not None
        np.testing.assert_array_equal(frame.depth[0], oracle_depth)
    finally:
        backend.close()


def test_unknown_camera_and_invalid_env_ids_fail_before_rendering(tmp_path: Path) -> None:
    backend = MujocoBackend(_scene(tmp_path))
    try:
        with pytest.raises(UnknownEntityError) as error:
            backend.read_camera_frame(None, "nope")
        assert error.value.entity_kind == "camera"
        assert "world" in error.value.available

        with pytest.raises(InvalidBackendRequest) as invalid:
            backend.read_camera_frame([0, 0], "nope")
        assert invalid.value.field == "env_ids"
    finally:
        backend.close()


def test_renderer_cache_reuses_and_close_clears_it(tmp_path: Path) -> None:
    backend = MujocoBackend(_scene(tmp_path))
    try:
        backend.read_camera_frame(None, "world")
        assert len(backend._renderers) == 1
        backend.read_camera_frame(None, "world")
        assert len(backend._renderers) == 1
        backend.read_camera_frame(None, "wrist")
        assert len(backend._renderers) == 2
    finally:
        backend.close()
    assert backend._renderers == {}


def test_post_close_read_raises_backend_closed(tmp_path: Path) -> None:
    backend = MujocoBackend(_scene(tmp_path))
    backend.close()
    backend.close()
    with pytest.raises(BackendClosedError):
        backend.read_camera_frame(None, "world")


def test_close_surfaces_renderer_failure_and_still_clears_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = MujocoBackend(_scene(tmp_path))
    backend.read_camera_frame(None, "world")

    def _fail_close(self: mujoco.Renderer) -> None:
        raise RuntimeError("close failed")

    monkeypatch.setattr(mujoco.Renderer, "close", _fail_close)
    with pytest.raises(BackendInvariantError) as error:
        backend.close()

    message = str(error.value)
    assert "camera_reads" in message
    assert "world" in message
    assert "close failed" in message
    assert backend._renderers == {}
    assert backend._datas == ()


def test_no_gl_failure_is_a_teaching_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = MujocoBackend(_scene(tmp_path))

    def _no_gl(*_args: int, **_kwargs: int) -> None:
        raise RuntimeError("no GL context")

    monkeypatch.setattr(mujoco, "Renderer", _no_gl)
    try:
        with pytest.raises(BackendInvariantError) as error:
            backend.read_camera_frame(None, "world")
        message = str(error.value)
        assert "world" in message
        assert "mujoco" in message
        assert "no GL context" in message
        assert "MUJOCO_GL=egl" in message
    finally:
        backend.close()


def test_renderer_rejects_a_foreign_target_and_intrinsic_drift(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    renderer = _MujocoRenderer(
        scene.model,
        camera_name="world",
        width=WIDTH,
        height=HEIGHT,
    )
    other_model = mujoco.MjModel.from_xml_string(ROBOT)
    other_data = mujoco.MjData(other_model)
    try:
        with pytest.raises(BackendInvariantError, match="different compiled model"):
            renderer.render(
                MujocoRenderTarget(other_model, other_data),
                0,
                width=WIDTH,
                height=HEIGHT,
                streams=("rgb",),
            )
        with pytest.raises(BackendInvariantError, match="created for"):
            renderer.render(
                MujocoRenderTarget(scene.model, mujoco.MjData(scene.model)),
                0,
                width=WIDTH + 1,
                height=HEIGHT,
                streams=("rgb",),
            )
        with pytest.raises(BackendInvariantError, match="requires an 'rgb' stream"):
            renderer.render(
                MujocoRenderTarget(scene.model, mujoco.MjData(scene.model)),
                0,
                width=WIDTH,
                height=HEIGHT,
                streams=("depth",),
            )
    finally:
        renderer.close()


def test_camera_reads_are_physically_neutral(tmp_path: Path) -> None:
    scene = _scene(tmp_path)
    backend = MujocoBackend(scene)
    try:
        data = _live(backend)
        before = (
            data.qpos.copy(),
            data.qvel.copy(),
            data.qacc.copy(),
            data.qacc_warmstart.copy(),
            data.xpos.copy(),
            data.xquat.copy(),
        )
        backend.read_camera_frame(None, "wrist")
        after = (
            data.qpos,
            data.qvel,
            data.qacc,
            data.qacc_warmstart,
            data.xpos,
            data.xquat,
        )
        for expected, actual in zip(before, after):
            np.testing.assert_array_equal(expected, actual)
    finally:
        backend.close()

    reading = MujocoBackend(scene)
    quiet = MujocoBackend(scene)
    try:
        for _ in range(3):
            reading.step()
            reading.read_camera_frame(None, "wrist")
            quiet.step()
        np.testing.assert_array_equal(_live(reading).qpos, _live(quiet).qpos)
    finally:
        reading.close()
        quiet.close()
