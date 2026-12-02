"""RendererCapabilities is a strict frozen camera-contract value."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import unigym.camera_contract as contract
from unigym.camera_contract import RendererCapabilities


def test_renderer_capabilities_default_streams_are_false() -> None:
    """A renderer declares no stream until it says so."""
    capabilities = RendererCapabilities(backend="mujoco")

    assert capabilities.rgb is False
    assert capabilities.depth is False


def test_renderer_capabilities_round_trips_and_is_frozen() -> None:
    """The value keeps its declared streams and rejects mutation."""
    capabilities = RendererCapabilities(backend="mujoco", rgb=True, depth=True)

    assert capabilities.backend == "mujoco"
    assert capabilities.rgb is True
    assert capabilities.depth is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        capabilities.rgb = False


@pytest.mark.parametrize("backend", ["", " mujoco", "mujoco ", 1, None])
def test_renderer_capabilities_rejects_invalid_backend(backend: str | int | None) -> None:
    """The backend name must be a non-empty trimmed string."""
    with pytest.raises(ValueError, match="backend"):
        RendererCapabilities(backend=backend)


@pytest.mark.parametrize("field", ["rgb", "depth"])
@pytest.mark.parametrize("bad", [1, 0, "yes", None, np.bool_(True)])
def test_renderer_capabilities_rejects_non_bool_streams(
    field: str, bad: bool | int | str | None
) -> None:
    """A stream flag must be an exact bool, not a truthy substitute."""
    with pytest.raises(ValueError, match=field):
        RendererCapabilities(backend="mujoco", **{field: bad})


def test_renderer_capabilities_is_exported_by_camera_contract() -> None:
    """The camera contract owns and exports the renderer capability value."""
    assert contract.RendererCapabilities is RendererCapabilities
    assert "RendererCapabilities" in contract.__all__
