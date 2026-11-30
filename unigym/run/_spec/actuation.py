"""Run-authoring adapter over the neutral actuation mechanics.

``unigym.actuators.ir`` owns the actuation-group mechanics.  This module
adapts the run's articulation/action declarations to those mechanics; it stays
in the run authoring layer because the adapter consumes
:class:`~unigym.scenes.articulation.ArticulationConfig`, and ``unigym.actuators``
must not import the scene vocabulary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from unigym.actuators.ir import (
    ResolvedActuationGroup,
    resolve_actuation_groups,
    validate_actuation_group,
)
from unigym.robots.base import RobotProfile
from unigym.runtime.actions import OrderedActionConfig
from unigym.scenes.articulation import ArticulationConfig

__all__ = ["build_actuation_plans"]


def build_actuation_plans(
    articulations: Sequence[ArticulationConfig],
    profiles: Mapping[str, RobotProfile],
    action_spec: OrderedActionConfig,
    backend: str,
) -> dict[str, tuple[ResolvedActuationGroup, ...]]:
    """Resolve each driven articulation's actuation plan (exactly-once).

    The coverage universe is the action-group driven joints of each
    articulation; passive joints are excluded and every driven joint must be
    covered by exactly one declared group.
    """
    driven_by_articulation: dict[str, list[str]] = {}
    for group in action_spec.groups:
        driven = driven_by_articulation.setdefault(group.articulation, [])
        for joint in group.joints:
            if joint not in driven:
                driven.append(joint)
    plans: dict[str, tuple[ResolvedActuationGroup, ...]] = {}
    for art in articulations:
        driven = driven_by_articulation.get(art.name, [])
        if not driven:
            continue
        profile = profiles.get(art.name)
        groups = art.actuation
        if groups is None and profile is not None and profile.actuation:
            groups = profile.actuation
        if groups is None or not groups:
            raise ValueError(
                f"articulation {art.name!r} declares driven joints but no "
                f"`actuation`; declare at least one ActuationGroup covering "
                f"the driven joints {driven} (there is no implicit default law)"
            )
        joint_sets = dict(profile.joint_sets) if profile is not None else None
        resolved = resolve_actuation_groups(
            groups,
            articulation=art.name,
            joints=tuple(driven),
            joint_sets=joint_sets,
            passive_joints=art.passive_joints,
        )
        for row in resolved:
            validate_actuation_group(row.group, backend=backend)
        plans[art.name] = resolved
    return plans
