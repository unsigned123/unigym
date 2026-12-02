"""Robot/adapter wiring for a live run.

Profile, asset-format and contact-table selection live in
:mod:`unigym.run._spec.robot`; this module only wires the selected data into
the neutral env and constructs the adapter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

from unigym._typing import JsonValue
from unigym.run._config import _config_dict
from unigym.run._spec.robot import (
    contact_declarations,
    control_profiles,
)
from unigym.runtime.action_plan import effective_policy_dt

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.assets.plan import AssetResolver
    from unigym.backends.compose import BackendRuntime
    from unigym.robots.base import RobotProfile
    from unigym.run.spec import RunConfig


class RobotSetup(TypedDict):
    profile: RobotProfile
    profiles: dict[str, RobotProfile]
    asset_formats: dict[str, str]
    adapter: Adapter
    policy_dt: float
    articulation_body_sets: dict[str, dict[str, tuple[str, ...]]]
    contact_assets: dict[str, str]


def build_robot_setup(
    spec: RunConfig,
    cfg: dict[str, JsonValue],
    runtime: BackendRuntime,
    device: str,
    num_envs: int,
    asset_plan: AssetResolver | None,
) -> RobotSetup:
    """Step 1: policy profile(s) + adapter."""
    # Every robot factory returns neutral data; the runner consumes it directly.
    builds = control_profiles(
        spec.articulations,
        spec.action_spec,
        runtime.spec,
        spec.robot_profiles,
    )
    if not builds:
        raise ValueError(
            "no profile-backed control articulation: declare an `action_spec:` "
            "group over a registered robot articulation (split authoring "
            "shape) | hint: e.g. action_spec: [{name: g1, articulation: g1, "
            "joints: [...], target: position, role: body}] plus a policies: "
            "binding {adapter: <name>, groups: [[g1, g1]]}"
        )
    first_name = next(iter(builds))
    profile = builds[first_name].profile
    profiles = {name: build.profile for name, build in builds.items()}
    from unigym.adapters import build_adapter

    adapter_section = _config_dict(cfg.get("adapter"))
    if adapter_section is None:
        raise TypeError("run config 'adapter' section must be a mapping")
    adapter = build_adapter(adapter_section, num_envs=num_envs, device=device)
    # hierarchical adapters generate their own command each step ->
    # no command sampler; the self-generated command is recorded instead.
    articulation_body_sets, contact_assets = contact_declarations(
        builds,
        asset_plan=asset_plan,
    )
    adapter_name = (
        spec.adapter_name or getattr(adapter, "_unigym_name", None) or type(adapter).__name__
    )
    policy_dt = effective_policy_dt(
        spec.policies,
        adapter_name=str(adapter_name),
        adapter_control_dt=getattr(adapter, "control_dt", None),
    )
    return {
        "profile": profile,
        "profiles": profiles,
        "asset_formats": {name: build.asset_format for name, build in builds.items()},
        "adapter": adapter,
        "policy_dt": policy_dt,
        "articulation_body_sets": articulation_body_sets,
        "contact_assets": contact_assets,
    }
