"""Conformance: the preset resolves the canonical MuJoCo block with no fallback."""

from __future__ import annotations

from unigym.scene_presets import BackendBinding, apply_scene_preset

BASE_CFG = {
    "scene_preset": {
        "provider": "acme.table_top",
        "params": {"style": 1},
        "backend_params": {
            "mujoco": {"initializer": {"type": "mujoco_init", "params": {}}},
        },
    },
    "env": {"backend": "mujoco"},
}


def _binding() -> BackendBinding:
    return BackendBinding(
        name="mujoco",
        asset_formats=("mjcf",),
        backend_param_keys=frozenset({"base", "initializer"}),
        known_backends=("mujoco",),
    )


def test_same_preset_selects_the_canonical_backend_block() -> None:
    mujoco = apply_scene_preset(BASE_CFG, binding=_binding())

    assert mujoco["env"]["params"]["initializer"]["type"] == "mujoco_init"


def test_absent_backend_block_is_empty_not_a_family_fallback() -> None:
    cfg = {
        "scene_preset": {
            "provider": "acme.table_top",
            "backend_params": {},
        }
    }

    mujoco = apply_scene_preset(cfg, binding=_binding())

    assert "initializer" not in mujoco["env"]["params"]
