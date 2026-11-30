"""Action-authoring partitions derived from explicit action specs and policies."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from unigym.runtime.action_plan import (
    build_adapter_groups,
    build_adapter_joint_targets,
    build_effective_action_groups,
    effective_policy_dt,
)
from unigym.runtime.actions import (
    OrderedActionGroup,
    OrderedActionConfig,
    PolicyBinding,
)
from unigym.runtime.controllers import ControlRuntime, body_controls


def _binding(groups, adapter="a", control_dt=None):
    return PolicyBinding(adapter=adapter, groups=tuple(groups), control_dt=control_dt)


def _runtime(name, role, joints=("shoulder",), target="position", adapter="manual"):
    return ControlRuntime(
        name=name,
        adapter=adapter,
        articulation="arm",
        joint_names=joints,
        q0=tuple(0.0 for _ in joints),
        target=target,
        role=role,
    )


def _prop_control(name="door", joints=("hinge",), articulation="arm"):
    return ControlRuntime(
        name=name,
        adapter="prop",
        articulation=articulation,
        joint_names=joints,
        q0=tuple(0.0 for _ in joints),
        drive="position_servo",
        target="position",
        required=False,
        prop=True,
    )


def _spec(*groups):
    return SimpleNamespace(
        action_spec=OrderedActionConfig(tuple(groups)),
        policies=tuple(
            _binding(((group.articulation, group.name),), adapter="a") for group in groups
        ),
    )


def test_body_role_selects_the_body_row_not_the_name():
    """Body selection uses the explicit role, not articulation-name equality."""
    body = _runtime("legs", "body")
    aux = _runtime("arm", "aux")
    env = SimpleNamespace(controls={("arm", "legs"): body, ("arm", "arm"): aux})

    assert body_controls(env) == [body]


def test_build_adapter_groups_partitions_policies_by_identity():
    """The config policies partition yields canonical (articulation, group) tuples."""
    policies = (
        _binding((("arm", "arm"), ("arm", "hand")), adapter="a"),
        _binding((("dog", "legs"),), adapter="b"),
    )

    assert build_adapter_groups(policies) == {
        "a": (("arm", "arm"), ("arm", "hand")),
        "b": (("dog", "legs"),),
    }


def test_build_adapter_groups_rejects_a_group_claimed_by_two_policies():
    """An action group cannot belong to two policies."""
    policies = (
        _binding((("arm", "arm"),), adapter="a"),
        _binding((("arm", "arm"),), adapter="b"),
    )

    with pytest.raises(ValueError, match="claimed by two policies"):
        build_adapter_groups(policies)


def test_build_adapter_joint_targets_derives_joint_kind_partition():
    """Every group joint becomes one adapter-owned (articulation, joint) row."""
    group = OrderedActionGroup("body", "arm", ("shoulder", "elbow"), "position")
    spec = _spec(group)

    assert build_adapter_joint_targets(spec.action_spec, spec.policies, adapter_name=None) == {
        "a": {("arm", "shoulder"): "position", ("arm", "elbow"): "position"}
    }


def test_build_adapter_joint_targets_rejects_an_undeclared_group():
    """A policy binding naming a missing action group fails loudly."""
    group = OrderedActionGroup("body", "arm", ("shoulder",), "position")
    action_spec = OrderedActionConfig((group,))
    policies = (_binding((("arm", "missing"),), adapter="a"),)

    with pytest.raises(ValueError, match="undeclared action group"):
        build_adapter_joint_targets(action_spec, policies, adapter_name=None)


def test_build_adapter_joint_targets_includes_prop_controls():
    """Prop control joints join the emitting adapter's partition."""
    group = OrderedActionGroup("body", "arm", ("shoulder",), "position")
    action_spec = OrderedActionConfig((group,))
    policies = (_binding((("arm", "body"),), adapter="a"),)

    targets = build_adapter_joint_targets(
        action_spec,
        policies,
        adapter_name="a",
        controls={("arm", "door"): _prop_control()},
    )

    assert targets == {"a": {("arm", "shoulder"): "position", ("arm", "hinge"): "position"}}


def test_build_adapter_joint_targets_rejects_a_prop_robot_joint_collision():
    """A prop joint may not shadow a robot joint of the same articulation."""
    group = OrderedActionGroup("body", "arm", ("shoulder",), "position")
    action_spec = OrderedActionConfig((group,))
    policies = (_binding((("arm", "body"),), adapter="a"),)

    with pytest.raises(ValueError, match="already owns"):
        build_adapter_joint_targets(
            action_spec,
            policies,
            adapter_name="a",
            controls={("arm", "door"): _prop_control(joints=("shoulder",))},
        )


def test_build_effective_action_groups_appends_prop_groups_as_aux():
    """The consumer table is authored groups first, then prop groups as aux."""
    group = OrderedActionGroup("body", "arm", ("shoulder",), "position", role="body")
    action_spec = OrderedActionConfig((group,))

    groups = build_effective_action_groups(action_spec, controls=[_prop_control()])

    assert [g.name for g in groups] == ["body", "door"]
    assert groups[1].articulation == "arm"
    assert groups[1].joints == ("hinge",)
    assert groups[1].target == "position"
    assert groups[1].role == "aux"


def test_build_effective_action_groups_rejects_a_name_collision():
    """A prop control reusing an authored identity is ambiguous."""
    group = OrderedActionGroup("door", "arm", ("shoulder",), "position")
    action_spec = OrderedActionConfig((group,))

    with pytest.raises(ValueError, match="declared twice"):
        build_effective_action_groups(action_spec, controls=[_prop_control(name="door")])


def test_effective_policy_dt_binding_wins_over_the_adapter_fallback():
    """A binding-declared control_dt is authoritative over the adapter's."""
    policies = (_binding((("arm", "body"),), adapter="a", control_dt=0.01),)

    assert effective_policy_dt(
        policies, adapter_name="a", adapter_control_dt=0.02
    ) == pytest.approx(0.01)


def test_effective_policy_dt_uses_the_adapter_fallback_when_undeclared():
    """Without a binding period the adapter's own control_dt is used."""
    policies = (_binding((("arm", "body"),), adapter="a"),)

    assert effective_policy_dt(
        policies, adapter_name="a", adapter_control_dt=0.02
    ) == pytest.approx(0.02)
