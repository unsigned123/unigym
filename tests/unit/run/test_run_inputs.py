"""The construction-input snapshot freezes into the spec exactly once."""

from __future__ import annotations

from unigym._typing import JsonValue
from unigym.run.api import Run


def _cfg() -> dict[str, JsonValue]:
    """A small valid config that needs no runtime."""
    return {
        "run_name": "r",
        "seed": 0,
        "env": {"backend": "mujoco", "num_envs": 1},
        "world_base": {"mjcf": "model.xml"},
        "collect": {"steps": 1},
        "articulations": [{"name": "arm", "joints": [{"name": "shoulder"}]}],
        "action_spec": [
            {
                "name": "arm",
                "articulation": "arm",
                "joints": ["shoulder"],
                "target": "position",
                "role": "body",
            }
        ],
        "policies": [{"adapter": "manual", "groups": [["arm", "arm"]]}],
        "observations": {"robot": ["arm"]},
    }


def test_spec_freeze_drops_the_construction_inputs() -> None:
    run = Run(_cfg(), runner="sync")
    assert run._inputs is not None
    _ = run.spec
    assert run._inputs is None
    for name in (
        "_raw_cfg",
        "_num_envs",
        "_seed",
        "_backend",
        "_steps",
        "_output_dir",
        "_camera_set",
        "_pack_runtime",
        "_world",
        "_runner_kind",
    ):
        assert not hasattr(run, name), name


def test_from_spec_starts_with_no_construction_inputs() -> None:
    source = Run(_cfg(), runner="sync")
    spec, sync = source._freeze()
    run = Run._from_spec(spec, sync)
    assert run._inputs is None
    assert run.spec is spec
