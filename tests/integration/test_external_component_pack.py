"""Integration: an external component pack builds, runs and closes in one run."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import torch

from unigym.actuators.ir import ActuationGroup
from unigym.assets.asset_ref import AssetRef
from unigym.errors import ConfigError
from unigym.pack_api import discover
from unigym.robots.base import BodyBinding, RobotProfile
from unigym.run.api import Run
from unigym.runtime.actions import NamedAction, OrderedActionConfig, PolicyBinding
from unigym.world import World

_JOINTS = ("shoulder", "elbow")
_TINY_ARM = Path(__file__).resolve().parents[1] / "_support" / "data" / "tiny_arm.xml"
_PACK_ROOT = Path(__file__).resolve().parents[1] / "_support" / "packs" / "acme_component"
_ACTION_SPEC = OrderedActionConfig.from_mapping(
    [
        {
            "name": "tiny",
            "articulation": "tiny",
            "joints": list(_JOINTS),
            "target": "position",
            "role": "body",
        }
    ]
)
_POLICIES = (PolicyBinding.from_mapping({"adapter": "acme_zero", "groups": [["tiny", "tiny"]]}),)


def _profile() -> RobotProfile:
    return RobotProfile(
        name="tiny",
        joint_sets={"body": _JOINTS},
        default_joint_pos={"shoulder": 0.1, "elbow": -0.2},
        assets=AssetRef(mjcf=str(_TINY_ARM)),
        extra_action_sets={},
        base_body="base",
        foot_bodies=(),
        body_sets={},
        body_bindings={"base": BodyBinding("base", {"mjcf": "base"})},
        actuation=(
            ActuationGroup(
                name="body",
                law="standard_pd",
                joint_set="body",
                gains={"kp": 20.0, "kd": 1.0},
            ),
        ),
    )


class _ZeroAdapter:
    """A real adapter that emits a zero position action every tick."""

    generates_command = False

    def __init__(self, control_dt=0.02, obs_dim=0, num_envs=1, device="cpu", **kwargs):
        del kwargs
        self._control_dt = float(control_dt)
        self._obs_dim = int(obs_dim)
        self._num_envs = int(num_envs)
        self._device = device

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def control_dt(self) -> float:
        return self._control_dt

    def compute_obs(self, obs, env):
        del obs
        return torch.zeros(int(env.num_envs), self._obs_dim, device=env.device)

    def act(self, obs):
        del obs
        return torch.zeros(self._num_envs, len(_JOINTS), device=self._device)

    def postprocess_action(self, raw):
        return (
            NamedAction(
                articulation="tiny",
                values=raw,
                joint_names=_JOINTS,
                kind="position",
            ),
        )

    def on_reset(self, env_ids):
        del env_ids


@pytest.fixture(scope="module")
def runtime():
    from unigym.adapters import (
        Adapter,
        register_adapter,
        restore_adapter_registry,
        snapshot_adapter_registry,
    )
    from unigym.components.registry import (
        restore_component_profiles,
        restore_component_registry,
        snapshot_component_profiles,
        snapshot_component_registry,
    )
    from unigym.registration import RegistrationPhase, enter_phase

    class ZeroAdapter(_ZeroAdapter, Adapter):
        pass

    snapshot = snapshot_adapter_registry()
    components = snapshot_component_registry()
    component_profiles = snapshot_component_profiles()
    enter_phase(RegistrationPhase.ACTIVATE)
    register_adapter("acme_zero", ZeroAdapter)
    loader = discover([_PACK_ROOT])
    loader.activate_all()
    try:
        yield loader
    finally:
        restore_adapter_registry(snapshot)
        restore_component_registry(components)
        restore_component_profiles(component_profiles)


@pytest.fixture
def pack_module(runtime):
    del runtime
    module = importlib.import_module("acme_component_pack")
    module.TICK_COUNT = 0
    module.CLOSE_COUNT = 0
    module.BUILD_ORDER.clear()
    module.CONFIGURE_CALLS.clear()
    module.FACTORY_CALLS.clear()
    return module


def _run(runtime, *, runner: str = "sync", inspect: bool = True, **selector) -> Run:
    return Run(
        world=World.flat(),
        robot=_profile(),
        backend="mujoco",
        observations={"robot": ["tiny"]},
        action_spec=_ACTION_SPEC,
        policies=_POLICIES,
        adapter="acme_zero",
        steps=2,
        inspect=inspect,
        runner=runner,
        pack_runtime=runtime,
        **selector,
    )


def _assert_core_record(out_dir: str) -> None:
    shards = sorted(Path(out_dir).glob("shard_*.npz"))
    assert len(shards) == 1, shards


def test_run_selects_the_component_by_name(runtime, pack_module) -> None:
    """Selecting by name builds one external component and one core writer."""
    run = _run(runtime, components=[{"name": "acme_component.counter"}])
    out_dir: str | None = None
    try:
        with run:
            run.build(inspect=True)
            out_dir = run.out_dir
            assert list(run.steps(2))
            values = run.runner.values
            assert "component/acme_component.counter/ticks" in values
            assert "component/acme_component.observer/seen" not in values
    finally:
        run.close()

    assert out_dir is not None
    _assert_core_record(out_dir)
    assert pack_module.CLOSE_COUNT == 1


def test_run_selects_the_component_by_profile(runtime, pack_module) -> None:
    """A profile expands to the ordered stack and both components run once."""
    run = _run(runtime, component_profile="acme_component.stack")
    out_dir: str | None = None
    try:
        with run:
            run.build(inspect=True)
            out_dir = run.out_dir
            assert list(run.steps(2))
            values = run.runner.values
            assert "component/acme_component.counter/ticks" in values
            assert values.get("component/acme_component.observer/seen") == {"seen": True}
    finally:
        run.close()

    assert out_dir is not None
    _assert_core_record(out_dir)
    assert pack_module.CLOSE_COUNT == 2


def test_contact_option_configures_the_backend_before_the_factory(runtime, pack_module) -> None:
    """A contact option runs the callback before the factory and enables capture."""
    run = _run(
        runtime,
        components=[{"name": "acme_component.counter", "options": {"contact": True}}],
    )
    try:
        run.build(inspect=True)
        assert pack_module.CONFIGURE_CALLS == ["acme_component.counter"]
        assert pack_module.BUILD_ORDER == ["configure", "factory"]
        capabilities = run.backend.capabilities
        assert capabilities.contact_body_read is True
        assert capabilities.contact_read is False
        assert capabilities.contact_detail_read is False
    finally:
        run.close()


def test_callback_without_the_option_requests_nothing(runtime, pack_module) -> None:
    """A selected callback with no contact option leaves every capability off."""
    run = _run(runtime, components=[{"name": "acme_component.counter"}])
    try:
        run.build(inspect=True)
        assert pack_module.CONFIGURE_CALLS == ["acme_component.counter"]
        capabilities = run.backend.capabilities
        assert capabilities.contact_body_read is False
        assert capabilities.contact_read is False
        assert capabilities.contact_detail_read is False
    finally:
        run.close()


def test_external_runner_runs_the_callback_before_the_backend(runtime, pack_module) -> None:
    """The caller-driven runner path runs the callback before backend construction."""
    run = _run(
        runtime,
        runner="external",
        inspect=False,
        components=[{"name": "acme_component.counter", "options": {"contact": True}}],
    )
    try:
        run.build()
        assert pack_module.BUILD_ORDER == ["configure", "factory"]
        assert run.backend.capabilities.contact_body_read is True
    finally:
        run.close()


def test_raising_callback_fails_the_build_before_the_factory(runtime, pack_module) -> None:
    """A raising callback fails the build before any factory call or component tick."""
    run = _run(
        runtime,
        components=[{"name": "acme_component.counter", "options": {"raise_configure": True}}],
    )
    with pytest.raises(ConfigError, match="configure boom"):
        run.build(inspect=True)

    assert pack_module.CONFIGURE_CALLS == ["acme_component.counter"]
    assert pack_module.FACTORY_CALLS == []
    assert pack_module.TICK_COUNT == 0
    run.close()


def test_raising_factory_after_the_backend_fails_the_build(runtime, pack_module) -> None:
    """A post-backend factory failure fails the build before any component tick."""
    run = _run(
        runtime,
        components=[{"name": "acme_component.counter", "options": {"raise_factory": True}}],
    )
    with pytest.raises(ConfigError, match="factory boom"):
        run.build(inspect=True)

    assert pack_module.BUILD_ORDER == ["configure", "factory"]
    assert pack_module.TICK_COUNT == 0
    run.close()
