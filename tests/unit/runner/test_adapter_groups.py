"""Runner action validation over the explicit adapter joint-target partition."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests._support.fakes.backend import FakeBackend
from unigym.adapters.manual import ManualAdapter
from unigym.core.identity import RunIdentity
from unigym.runner.sync import SyncRunner, _adapter_joint_targets_for
from unigym.runtime.actions import ActionGroupValue, NamedAction, OrderedActionGroup
from unigym.terminations import TerminationGroup


def _named(articulation="arm", joints=("shoulder",), kind="position", rows=1):
    return NamedAction(
        articulation=articulation,
        values=torch.zeros(rows, len(joints)),
        joint_names=tuple(joints),
        kind=kind,
    )


def _runner(adapter_joint_targets):
    return SyncRunner(
        total_steps=1,
        adapter=SimpleNamespace(_unigym_name="manual"),
        sampler=None,
        term_group=TerminationGroup(),
        env=FakeBackend(),
        sink=SimpleNamespace(),
        adapter_joint_targets=adapter_joint_targets,
    )


def test_adapter_joint_targets_for_reads_the_explicit_partition():
    """An explicit build partition is normalized and returned for the adapter."""
    env = FakeBackend()
    partitions = {"manual": {("arm", "shoulder"): "position"}}

    assert _adapter_joint_targets_for(env, "manual", partitions) == {
        ("arm", "shoulder"): "position"
    }


@pytest.mark.parametrize(
    ("targets", "match"),
    [
        pytest.param({"arm": "position"}, "must be an .* tuple", id="string-key"),
        pytest.param({("arm",): "position"}, "must be an .* tuple", id="short-key"),
        pytest.param({("arm", "shoulder"): "illegal"}, "illegal target kind", id="bad-kind"),
    ],
)
def test_adapter_joint_targets_for_rejects_malformed_partitions(targets, match):
    """Malformed adapter partitions fail with a teaching error."""
    env = FakeBackend()
    partitions = {"manual": targets}

    with pytest.raises(ValueError, match=match):
        _adapter_joint_targets_for(env, "manual", partitions)


def test_sync_runner_from_build_rejects_multiple_policy_adapters():
    """SyncRunner v0 is single-adapter; a composite adapter is required."""
    env = FakeBackend()
    adapter_groups = {
        "a": (("arm", "arm"),),
        "b": (("arm", "hand"),),
    }

    with pytest.raises(ValueError, match="exactly one policy adapter"):
        SyncRunner.from_build(
            env,
            adapter=SimpleNamespace(_unigym_name="manual"),
            sampler=None,
            termination=TerminationGroup(),
            total_steps=1,
            sink=SimpleNamespace(),
            writer=None,
            logger=None,
            recorder=None,
            replay=None,
            values=None,
            rewind_providers=[],
            stop_when=None,
            run_identity=RunIdentity(
                backend="mujoco", device="cpu", num_envs=1, seed=0, policy_dt=0.02, sim_dt=0.005
            ),
            adapter_groups=adapter_groups,
            reset_on_termination=False,
        )


def test_adapter_joint_targets_for_selects_only_the_named_partition():
    """One adapter's partition is not merged with another policy's joints."""
    env = FakeBackend()
    partitions = {
        "a": {("arm", "shoulder"): "position"},
        "b": {("arm", "finger"): "position"},
    }

    assert _adapter_joint_targets_for(env, "a", partitions) == {("arm", "shoulder"): "position"}


def test_validate_targets_accepts_the_declared_joint():
    """The matching joint-addressed entry passes validation."""
    runner = _runner({("arm", "shoulder"): "position"})

    runner._validate_targets((_named(),))  # no raise


def test_validate_targets_accepts_split_and_merged_entries():
    """A group may be split across entries or merged into one same-kind entry."""
    runner = _runner(
        {
            ("arm", "shoulder"): "position",
            ("arm", "elbow"): "position",
            ("arm", "finger"): "position",
        }
    )

    split = (
        _named(joints=("shoulder",)),
        _named(joints=("elbow", "finger")),
    )
    merged = (_named(joints=("finger", "shoulder", "elbow")),)

    runner._validate_targets(split)  # no raise
    runner._validate_targets(merged)  # no raise


def test_validate_targets_accepts_separate_entries_for_two_articulations():
    """go1/legs + go2/legs are distinct joint partitions (same joint names)."""
    runner = _runner({("go1", "hip"): "position", ("go2", "hip"): "position"})

    runner._validate_targets((_named("go1", ("hip",)), _named("go2", ("hip",))))  # no raise


def test_validate_targets_accepts_a_permuted_entry():
    """A group's columns may arrive in a different (named) order."""
    runner = _runner({("arm", "shoulder"): "position", ("arm", "elbow"): "position"})

    runner._validate_targets((_named(joints=("elbow", "shoulder")),))  # no raise


def test_validate_targets_rejects_a_duplicate_joint():
    """Two entries addressing the same joint are ambiguous."""
    runner = _runner({("arm", "shoulder"): "position"})

    with pytest.raises(ValueError, match="addressed more than once"):
        runner._validate_targets((_named(), _named()))


def test_validate_targets_rejects_an_unknown_joint():
    """A joint outside the adapter-owned partition fails naming the joint."""
    runner = _runner({("arm", "shoulder"): "position"})

    with pytest.raises(ValueError, match="unknown action joint 'elbow'"):
        runner._validate_targets((_named(joints=("elbow",)),))


def test_validate_targets_rejects_a_wrong_kind():
    """A kind mismatch fails naming articulation, joint and expected kind."""
    runner = _runner({("arm", "shoulder"): "position"})

    with pytest.raises(ValueError, match="joint 'shoulder'.*kind 'velocity'"):
        runner._validate_targets((_named(kind="velocity"),))


def test_validate_targets_rejects_a_missing_joint():
    """Every adapter-owned joint must be covered exactly once."""
    runner = _runner({("arm", "shoulder"): "position", ("arm", "elbow"): "position"})

    with pytest.raises(ValueError, match="unaddressed.*'elbow'"):
        runner._validate_targets((_named(),))


def test_validate_targets_rejects_a_non_named_action_entry():
    """Every sequence entry must be a NamedAction, not a duck-typed object."""
    runner = _runner({("arm", "shoulder"): "position"})

    with pytest.raises(TypeError, match="must be a NamedAction"):
        runner._validate_targets((object(),))


def test_validate_targets_rejects_a_mapping():
    """A mapping action payload is not a sequence of NamedAction."""
    runner = _runner({("arm", "shoulder"): "position"})

    with pytest.raises(TypeError, match="expected a sequence of NamedAction"):
        runner._validate_targets({"arm": _named()})


class _CaptureSink:
    """Minimal sink recording every bundle handed to ``on_step``."""

    def __init__(self):
        self.bundles: list[dict] = []

    def on_step(self, t, bundle):
        self.bundles.append(bundle)

    def on_episode_end(self, env_ids, bundle):
        pass

    def on_step_end(self, t, bundle):
        pass

    def on_run_end(self):
        return {}


def _tick_runner(action_groups):
    sink = _CaptureSink()
    env = FakeBackend()
    env.action_groups = () if action_groups is None else tuple(action_groups)
    runner = SyncRunner(
        total_steps=1,
        adapter=ManualAdapter(),
        sampler=None,
        term_group=TerminationGroup(),
        env=env,
        sink=sink,
        adapter_joint_targets={("arm", "shoulder"): "position"},
    )
    return runner, sink


def test_sync_runner_exposes_the_authoring_projection():
    """bundle[\"action_group_values\"] is the effective-group projection."""
    group = OrderedActionGroup("body", "arm", ("shoulder",), "position")
    runner, sink = _tick_runner((group,))

    runner.tick((_named(rows=1),))

    projection = sink.bundles[0]["action_group_values"]
    assert isinstance(projection, tuple)
    assert len(projection) == 1
    assert isinstance(projection[0], ActionGroupValue)
    assert projection[0].group == group
    assert projection[0].values.tolist() == [[0.0]]


def test_sync_runner_reports_no_projection_without_an_authoring_table():
    """Test doubles without effective groups expose an explicit None."""
    runner, sink = _tick_runner(None)

    runner.tick((_named(rows=1),))

    assert "action_group_values" in sink.bundles[0]
    assert sink.bundles[0]["action_group_values"] is None
