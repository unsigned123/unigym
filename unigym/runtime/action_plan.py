"""Action-authoring partitions derived from the declared action groups.

These helpers turn an :class:`~unigym.runtime.actions.OrderedActionConfig` and
its :class:`~unigym.runtime.actions.PolicyBinding` tuple into the adapter
ownership/target tables and the consumer-side action-group table.  Every input
is explicit: the run build extracts the spec fields before calling, so this
module never depends on the run layer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from unigym.runtime.actions import (
    OrderedActionGroup,
    OrderedActionConfig,
    PolicyBinding,
    resolve_control_dt,
)
from unigym.runtime.controllers import control_rows

if TYPE_CHECKING:
    from unigym.runtime.controllers import ControlRuntime

__all__ = [
    "build_adapter_groups",
    "build_adapter_joint_targets",
    "build_effective_action_groups",
    "effective_policy_dt",
]


def effective_policy_dt(
    policies: Sequence[PolicyBinding],
    *,
    adapter_name: str,
    adapter_control_dt: float | None,
) -> float:
    """The run's effective policy period (bindings win over the adapter).

    The single sync adapter owns the tick clock: every ``policies`` binding
    naming it may declare ``control_dt``, and that value is authoritative over
    ``adapter_control_dt`` (the explicit fallback when the binding omits it).
    Conflicting binding values fail loud.
    """
    return resolve_control_dt(policies, adapter_name, adapter_control_dt)


def build_adapter_groups(
    policies: Sequence[PolicyBinding],
) -> dict[str, tuple[tuple[str, str], ...]]:
    """``{adapter_name: tuple[(articulation, group), ...]}`` from policies.

    This is the authoritative policy partition: the config's ``policies:``
    bindings name exactly which action group each adapter drives.  Group
    identity is ``(articulation, name)``.  One group cannot be claimed by two
    policies; profile-derived extra groups and articulated props are NOT
    implicitly added here (an adapter that emits them must have them declared
    as action groups and bound to a policy).
    """
    groups: dict[str, list[tuple[str, str]]] = {}
    owners: dict[tuple[str, str], str] = {}
    for binding in policies:
        for identity in binding.groups:
            prev = owners.get(identity)
            if prev is not None:
                raise ValueError(
                    f"action group {identity!r} is claimed by two policies: "
                    f"{prev!r} and {binding.adapter!r}"
                )
            owners[identity] = str(binding.adapter)
            groups.setdefault(str(binding.adapter), []).append(identity)
    return {owner: tuple(keys) for owner, keys in groups.items()}


def build_adapter_joint_targets(
    action_spec: OrderedActionConfig,
    policies: Sequence[PolicyBinding],
    *,
    adapter_name: str | None,
    controls: Mapping[tuple[str, str], ControlRuntime] | Sequence[ControlRuntime] | None = None,
) -> dict[str, dict[tuple[str, str], str]]:
    """``{adapter_name: {(articulation, joint): target_kind}}`` from policies.

    This is the authoring/validation partition: every joint driven by an
    action group bound to an adapter is owned by that adapter with the group's
    target kind.  When *controls* is supplied, every actuated prop control's
    joints join the emitting adapter's partition (the config's ``action_spec``
    cannot name backend-declared props).  Backend routing never reads it.
    """
    groups = {(group.articulation, group.name): group for group in action_spec.groups}
    targets: dict[str, dict[tuple[str, str], str]] = {}
    for binding in policies:
        owned = targets.setdefault(str(binding.adapter), {})
        for identity in binding.groups:
            group = groups.get(identity)
            if group is None:
                raise ValueError(
                    f"policy binding adapter {binding.adapter!r} references "
                    f"undeclared action group {identity!r}; declared groups: "
                    f"{sorted(groups)}"
                )
            for joint in group.joints:
                key = (group.articulation, joint)
                previous = owned.get(key)
                if previous is not None:
                    raise ValueError(
                        f"adapter {binding.adapter!r} joint target {key!r} is "
                        f"declared more than once"
                    )
                owned[key] = group.target
    if controls is None or not adapter_name:
        return targets
    owned = targets.setdefault(str(adapter_name), {})
    for control in control_rows(controls):
        if not getattr(control, "prop", False):
            continue
        for joint in control.joint_names:
            key = (str(control.articulation), str(joint))
            if key in owned:
                raise ValueError(
                    f"prop control {control.name!r} declares joint {key!r}, which "
                    f"adapter {adapter_name!r} already owns"
                )
            owned[key] = str(control.target)
    return targets


def build_effective_action_groups(
    action_spec: OrderedActionConfig,
    controls: Mapping[tuple[str, str], ControlRuntime] | Sequence[ControlRuntime] | None = None,
) -> tuple[OrderedActionGroup, ...]:
    """The consumer-side action table: authored groups + declared prop groups.

    Prop groups are backend-declared, so ``RunConfig.action_spec`` cannot name
    them.  They are appended explicitly to preserve the historical
    ``action_target/<prop>`` recording columns.  The result is authoring /
    metadata only -- no backend routes physics through it.  A prop control whose
    ``(articulation, name)`` identity collides with an authored group fails
    loud (the backend control tables already reject the same collision).
    """
    groups = list(action_spec.groups)
    seen = {(group.articulation, group.name) for group in groups}
    for control in control_rows(controls):
        if not getattr(control, "prop", False):
            continue
        identity = (str(control.articulation), str(control.name))
        if identity in seen:
            raise ValueError(
                f"effective action group {identity!r} is declared twice "
                f"(authored action_spec vs backend prop control); action group "
                f"names must be unique per articulation"
            )
        seen.add(identity)
        groups.append(
            OrderedActionGroup(
                name=control.name,
                articulation=control.articulation,
                joints=tuple(control.joint_names),
                target=control.target,
                role="aux",
            )
        )
    return tuple(groups)
