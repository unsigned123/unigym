"""Explicit run-identity fact assembly."""

from __future__ import annotations

from unigym.core.identity import (
    RobotIdentity,
    build_run_identity,
    initializer_reset_seed,
    world_id,
)


def test_world_id_prefers_a_declared_identifier():
    """A path string or the first known world key is the stable id."""
    assert world_id("world.xml") == "world.xml"
    assert world_id({"mjcf": "world.xml"}) == "world.xml"
    assert world_id({"name": "arena", "mjcf": "world.xml"}) == "arena"
    assert world_id(None) is None


def test_initializer_reset_seed_reads_initializer_then_legacy_reset():
    """The scene-preset initializer seed wins; the legacy reset block is next."""
    env = {"params": {"initializer": {"params": {"seed": 7}}}}
    assert initializer_reset_seed(env) == 7
    assert initializer_reset_seed({"params": {"reset": {"seed": 3}}}) == 3
    assert initializer_reset_seed({"params": {"initializer": {"params": {}}}}) is None
    assert initializer_reset_seed({}) is None


def test_build_run_identity_assembles_every_fact():
    """The factory maps explicit facts onto the frozen identity."""
    identity = build_run_identity(
        backend="mujoco",
        device="cpu",
        num_envs=2,
        seed=5,
        policy_dt=0.02,
        sim_dt=0.005,
        reset_seed=7,
        world_id="world.xml",
        articulations=(("arm", "fixture_arm"),),
        observation_schema_version=2,
        model_revision=3,
    )

    assert identity.articulations == (RobotIdentity("arm", "fixture_arm"),)
    assert identity.reset_seed == 7
    assert identity.world_id == "world.xml"
    assert identity.observation_schema_version == 2
    assert identity.model_revision == 3
