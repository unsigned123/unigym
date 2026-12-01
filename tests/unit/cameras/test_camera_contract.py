"""Neutral ``CameraConfig`` field validation and immutability."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from unigym.camera_contract import CAMERA_STREAMS, CameraConfig


def _camera(**overrides):
    kwargs = {
        "name": "front",
        "body": None,
        "position": (0.0, 0.0, 1.0),
        "quaternion_wxyz": (0.0, 0.0, 0.0, 1.0),
        "width": 640,
        "height": 480,
        "hfov_deg": 60.0,
    }
    kwargs.update(overrides)
    return CameraConfig(**kwargs)


def test_camera_config_defaults_are_rgb_with_default_clips() -> None:
    """An omitted projection detail defaults to rgb with the stock clip range."""
    camera = _camera()

    assert camera.streams == ("rgb",)
    assert camera.near_clip == 0.1
    assert camera.far_clip == 20.0


def test_camera_config_normalises_vectors_and_streams_to_tuples() -> None:
    """List inputs are stored as float tuples and stream tuples in order."""
    camera = _camera(
        position=[1, 2, 3],
        quaternion_wxyz=[0, 0, 0, 1],
        streams=["depth", "rgb"],
    )

    assert camera.position == (1.0, 2.0, 3.0)
    assert camera.quaternion_wxyz == (0.0, 0.0, 0.0, 1.0)
    assert camera.streams == ("depth", "rgb")
    assert all(isinstance(value, float) for value in camera.position)


def test_camera_config_is_frozen() -> None:
    """Mutarion of a camera declaration is rejected."""
    camera = _camera()

    with pytest.raises(FrozenInstanceError):
        setattr(camera, "width", 800)


def test_camera_config_accepts_a_body_mount() -> None:
    """A body name is accepted as given; body existence is a builder concern."""
    camera = _camera(body="base")

    assert camera.body == "base"


@pytest.mark.parametrize("name", ["", " front", "front ", "front/left", 1])
def test_camera_config_rejects_bad_name(name: object) -> None:
    """A camera name must be a non-empty trimmed string without '/'."""
    with pytest.raises(ValueError, match="name"):
        _camera(name=name)


@pytest.mark.parametrize("body", ["", " base", "base ", 1])
def test_camera_config_rejects_bad_body(body: object) -> None:
    """A body must be None or a non-empty trimmed string."""
    with pytest.raises(ValueError, match="body"):
        _camera(body=body)


@pytest.mark.parametrize(
    "position",
    [
        (0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        "abc",
    ],
)
def test_camera_config_rejects_wrong_position_length(position: object) -> None:
    """A position must contain exactly three numbers."""
    with pytest.raises(ValueError, match="position"):
        _camera(position=position)


@pytest.mark.parametrize(
    "position",
    [
        (0.0, 0.0, float("nan")),
        (0.0, float("inf"), 0.0),
        (float("-inf"), 0.0, 0.0),
    ],
)
def test_camera_config_rejects_non_finite_position(
    position: tuple[float, float, float],
) -> None:
    """A position component must be finite."""
    with pytest.raises(ValueError, match="position"):
        _camera(position=position)


@pytest.mark.parametrize(
    "quaternion_wxyz",
    [
        (0.0, 0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, float("nan")),
    ],
)
def test_camera_config_rejects_bad_quaternion(
    quaternion_wxyz: tuple[float, ...],
) -> None:
    """A quaternion must be four finite numbers with unit-ish norm."""
    with pytest.raises(ValueError, match="quaternion_wxyz"):
        _camera(quaternion_wxyz=quaternion_wxyz)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("width", 0),
        ("width", -1),
        ("width", True),
        ("width", 640.0),
        ("height", 0),
        ("height", -1),
        ("height", True),
        ("height", 480.0),
    ],
)
def test_camera_config_rejects_bad_resolution(field: str, value: object) -> None:
    """Resolution width and height must be positive ints, never bools."""
    with pytest.raises(ValueError, match=field):
        _camera(**{field: value})


@pytest.mark.parametrize(
    "hfov_deg",
    [0.0, 180.0, -1.0, float("nan"), float("inf")],
)
def test_camera_config_rejects_bad_fov(hfov_deg: float) -> None:
    """Horizontal FOV must be finite and strictly between 0 and 180 degrees."""
    with pytest.raises(ValueError, match="hfov_deg"):
        _camera(hfov_deg=hfov_deg)


@pytest.mark.parametrize(
    ("near_clip", "far_clip"),
    [
        (0.0, 1.0),
        (-1.0, 1.0),
        (1.0, 1.0),
        (2.0, 1.0),
        (float("nan"), 1.0),
        (0.1, float("inf")),
        (0.1, 0.0),
    ],
)
def test_camera_config_rejects_bad_clip_range(near_clip: float, far_clip: float) -> None:
    """Clip planes must be positive, finite and ordered near < far."""
    with pytest.raises(ValueError, match="clip"):
        _camera(near_clip=near_clip, far_clip=far_clip)


@pytest.mark.parametrize(
    "streams",
    [
        (),
        ("rgb", "lidar"),
        ("rgb", "rgb"),
    ],
)
def test_camera_config_rejects_bad_streams(streams: tuple[object, ...]) -> None:
    """Streams must be non-empty, known and duplicate-free."""
    with pytest.raises(ValueError, match="streams"):
        _camera(streams=streams)


def test_camera_config_rejects_a_string_streams_value() -> None:
    """A string is a sequence but not a valid stream collection."""
    with pytest.raises(ValueError, match="streams"):
        _camera(streams="rgb")


def test_camera_config_exposes_known_streams() -> None:
    """The neutral stream vocabulary is explicit and ordered."""
    assert CAMERA_STREAMS == ("rgb", "depth")
