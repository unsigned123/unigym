"""The additive ``pack_runtime=`` keyword on the run construction surface."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from unigym._typing import JsonValue
from unigym.errors import ConfigError
from unigym.pack_api import discover
from unigym.run.api import Run, load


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


def test_constructor_accepts_the_keyword_without_changing_the_config() -> None:
    """``pack_runtime=`` is an additive constructor keyword."""
    cfg = _cfg()

    run = Run(cfg, pack_runtime=discover([]), runner="sync")

    assert run.spec.cfg["run_name"] == "r"
    assert run.spec.cfg["world_base"] == {"mjcf": "model.xml"}


def test_constructor_requires_an_explicit_runner_kind() -> None:
    """The runner kind has no default; every constructor advertises it."""
    assert inspect.signature(Run).parameters["runner"].default is inspect.Parameter.empty
    assert (
        inspect.signature(Run.from_config).parameters["runner"].default is inspect.Parameter.empty
    )
    assert inspect.signature(load).parameters["runner"].default is inspect.Parameter.empty


def test_constructor_rejects_an_unknown_runner_kind() -> None:
    """Only the two canonical runner kinds are accepted."""
    dynamic_kind = json.loads('"gym"')
    with pytest.raises(ConfigError, match="runner kind"):
        Run(_cfg(), runner=dynamic_kind)


def test_from_config_and_load_accept_the_keyword(tmp_path: Path) -> None:
    """Both lazy loaders share the additive keyword."""
    path = tmp_path / "run.yaml"
    path.write_text(
        "\n".join(
            [
                "run_name: r",
                "seed: 0",
                "env: {backend: mujoco, num_envs: 1}",
                "world_base: {mjcf: model.xml}",
                "collect: {steps: 1}",
                "articulations: [{name: arm, joints: [{name: shoulder}]}]",
                "action_spec:",
                "  - {name: arm, articulation: arm, joints: [shoulder],",
                "     target: position, role: body}",
                "observations: {robot: [arm]}",
                "policies:",
                "  - {adapter: manual, groups: [[arm, arm]]}",
            ]
        ),
        encoding="utf-8",
    )
    runtime = discover([])

    from_config = Run.from_config(path, pack_runtime=runtime, runner="sync")
    loaded = load(path, pack_runtime=runtime, runner="sync")

    assert from_config.spec.cfg["run_name"] == "r"
    assert loaded.spec.cfg["run_name"] == "r"


def test_constructor_rejects_the_removed_episode_length_keyword() -> None:
    """The old clock keyword is a teaching error, never an ignored override."""
    with pytest.raises(ConfigError, match=r"episode_length_s=.*was removed"):
        Run(_cfg(), episode_length_s=10.0, runner="sync")
