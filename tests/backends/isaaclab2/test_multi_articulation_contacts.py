"""Two real articulations own independent contact groups on the dog lane."""

from __future__ import annotations

from unigym.backends.compose import backend_runtime

import pytest
from unigym.contacts.config import parse_contact_config

pytestmark = [
    pytest.mark.sim,
    pytest.mark.usefixtures("simulation_app", "g1_pack"),
    pytest.mark.requires_test_packs("g1", "isaaclab_cartpole"),
]

CARTPOLE = "cartpole"
G1 = "g1"


def _cartpole_profile():
    from unigym.robots.base import RobotProfile

    joints = ("slider_to_cart", "cart_to_pole")
    return RobotProfile(
        name=CARTPOLE,
        joint_sets={"body": joints},
        default_joint_pos={joint: 0.0 for joint in joints},
        assets=None,
        extra_action_sets={},
        base_body=None,
        foot_bodies=(),
        body_sets={},
        body_bindings={},
    )


def _cartpole_spec():
    from unigym.actuators import ActuationGroup
    from unigym.scenes.articulation import ArticulationConfig

    return ArticulationConfig(
        name=CARTPOLE,
        actuation=(
            ActuationGroup(
                name=CARTPOLE,
                law="standard_pd",
                joints=("slider_to_cart", "cart_to_pole"),
                gains={"kp": 1.0, "kd": 0.1},
            ),
        ),
    )


def _g1_profile():
    from unigym.robots import build_robot_profile

    return build_robot_profile({"name": G1})


def _g1_actuation(profile):
    from unigym.actuators import ActuationGroup

    order = list(profile.joint_sets["body"])
    legs = [name for name in order if "hip" in name or "knee" in name]
    feet = [name for name in order if "ankle" in name]
    waist = [name for name in order if name.startswith("waist_")]
    arms = [name for name in order if "shoulder" in name or "elbow" in name or "wrist" in name]
    assert len(legs) + len(feet) + len(waist) + len(arms) == len(order)

    def group(name, joints, kp, kd, effort):
        return ActuationGroup(
            name=name,
            law="standard_pd",
            joints=tuple(joints),
            gains={
                "kp": {joint: kp for joint in joints},
                "kd": {joint: kd for joint in joints},
            },
            effort_limit={joint: effort for joint in joints},
        )

    return (
        group("legs", legs, 100.0, 2.0, 139.0),
        group("feet", feet, 40.0, 1.0, 50.0),
        group("waist", waist, 200.0, 5.0, 88.0),
        group("arms", arms, 40.0, 1.0, 25.0),
    )


def _g1_spec(g1_usd, profile):
    from unigym.assets.asset_ref import AssetRef
    from unigym.scenes.articulation import ArticulationConfig

    return ArticulationConfig(
        name=G1,
        model=AssetRef(usd=str(g1_usd)),
        actuation=_g1_actuation(profile),
        passive_joints=tuple(profile.joint_sets["hand"]),
    )


def _g1_realization(spec, profile):
    from unigym.backends.isaaclab2.robots import build_robot_realization

    return build_robot_realization(profile, spec=spec, params={}, asset_plan=None)


def _action(name, profile):
    from unigym.runtime.actions import OrderedActionGroup

    return OrderedActionGroup(
        name=name,
        articulation=name,
        joints=tuple(profile.joint_sets["body"]),
        target="position",
        role="body",
    )


def test_two_real_articulations_read_independent_per_articulation_contact_all(
    g1_usd, cartpole_usd, cartpole_articulation_cfg
):
    """Each articulation expands its own pre-clone inventory; never one union."""
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg

    from unigym.adapters.manual import ManualAdapter
    from unigym.backends.isaaclab2.env import IsaaclabEnv
    from unigym.env.obs import ObservationConfig
    from unigym.backends.isaaclab2.body_inventory import robot_body_inventory
    from unigym.contacts.manager import build_contact_manager
    from unigym.actuators.ir import resolve_actuation_groups
    from unigym.runtime.actions import OrderedActionConfig, PolicyBinding
    from unigym.runtime.controllers import build_control_runtimes

    cart_profile = _cartpole_profile()
    g1_profile = _g1_profile()
    cart_spec = _cartpole_spec()
    g1_spec = _g1_spec(g1_usd, g1_profile)
    g1_realization = _g1_realization(g1_spec, g1_profile)

    manager = build_contact_manager(
        parse_contact_config(
            [
                {
                    "name": "cart_all",
                    "sensor_refs": [{"owner": "robot", "articulation": CARTPOLE, "body": "*"}],
                    "frame": "world",
                },
                {
                    "name": "humanoid_all",
                    "sensor_refs": [{"owner": "robot", "articulation": G1, "body": "*"}],
                    "frame": "world",
                },
                {
                    "name": "humanoid_feet",
                    "sensor_refs": [
                        {
                            "owner": "robot",
                            "articulation": G1,
                            "body": "left_ankle_roll_link",
                        },
                        {
                            "owner": "robot",
                            "articulation": G1,
                            "body": "right_ankle_roll_link",
                        },
                    ],
                    "frame": "world",
                },
            ],
            config_path="<test>",
        ),
        backend="isaaclab2",
        contact_factory=backend_runtime("isaaclab2").bindings.contact_backend,
        articulation_names=(CARTPOLE, G1),
        contact_assets={CARTPOLE: str(cartpole_usd), G1: str(g1_usd)},
    )
    assert manager is not None

    cart_action = _action(CARTPOLE, cart_profile)
    g1_action = _action(G1, g1_profile)
    plans = {
        CARTPOLE: resolve_actuation_groups(
            cart_spec.actuation,
            articulation=CARTPOLE,
            joints=cart_action.joints,
        ),
        G1: resolve_actuation_groups(
            g1_spec.actuation,
            articulation=G1,
            joints=g1_action.joints,
            passive_joints=g1_spec.passive_joints,
        ),
    }
    controls = build_control_runtimes(
        OrderedActionConfig((cart_action, g1_action)),
        (
            PolicyBinding(
                adapter="manual",
                groups=((CARTPOLE, CARTPOLE), (G1, G1)),
            ),
        ),
        (cart_spec, g1_spec),
        {CARTPOLE: cart_profile, G1: g1_profile},
        plans,
    )
    terrain_cfg = {
        "ground": AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    }
    sim_utils.create_new_stage()
    env = IsaaclabEnv(
        robot_profile=cart_profile,
        adapter=ManualAdapter(),
        terrain_cfg=terrain_cfg,
        num_envs=1,
        decimation=4,
        sim_dt=0.005,
        device="cuda:0",
        articulations=(cart_spec, g1_spec),
        observations=ObservationConfig(robot=(CARTPOLE, G1)),
        controls=controls,
        profiles={CARTPOLE: cart_profile, G1: g1_profile},
        robot_realizations={CARTPOLE: cartpole_articulation_cfg, G1: g1_realization},
        contact_manager=manager,
    )
    try:
        cart_inventory = robot_body_inventory(cartpole_usd)
        g1_inventory = robot_body_inventory(g1_usd)
        assert len(g1_inventory.bodies) == 46
        assert len(g1_inventory.bodies) > len(cart_inventory.bodies)
        g1_paths = list(g1_inventory.paths())
        assert "left_hand/left_hand_index_0_link" in g1_paths
        assert "left_hand/left_hand_palm_link" in g1_paths
        assert "right_hand/right_hand_palm_link" in g1_paths

        cart_live = [str(name) for name in env.scene["robot"].data.body_names]
        g1_live = [str(name) for name in env.scene["robot_g1"].data.body_names]
        assert len(cart_live) == len(cart_inventory.bodies)
        assert len(g1_live) == 46
        assert "left_hand_palm_link" in g1_live
        assert "right_hand_palm_link" in g1_live

        assert manager.backend.group_axes(manager.specs[0]) == (len(cart_live), 0)
        assert manager.backend.group_axes(manager.specs[1]) == (len(g1_live), 0)
        assert manager.backend.group_axes(manager.specs[2]) == (2, 0)

        cart_names = set(cart_live)
        g1_names = set(g1_live)
        assert cart_names.isdisjoint(g1_names)

        cart_fields = manager.backend._fields["cart_all"][0]
        cart_sensor_names = [
            str(name) for field in cart_fields for name in env.scene[field].body_names
        ]
        assert set(cart_sensor_names) == cart_names
        assert any("/Robot/" in env.scene[field].cfg.prim_path for field in cart_fields)

        g1_fields = manager.backend._fields["humanoid_all"][0]
        assert len(g1_fields) == 3
        g1_sensor_paths = [env.scene[field].cfg.prim_path for field in g1_fields]
        assert any(path.endswith("/Robot_g1/(.*)") for path in g1_sensor_paths)
        assert any(path.endswith("/Robot_g1/left_hand/(.*)") for path in g1_sensor_paths)
        assert any(path.endswith("/Robot_g1/right_hand/(.*)") for path in g1_sensor_paths)
        g1_sensor_names = [str(name) for field in g1_fields for name in env.scene[field].body_names]
        assert len(g1_sensor_names) == 46
        assert len(set(g1_sensor_names)) == len(g1_sensor_names)
        assert set(g1_sensor_names) == g1_names

        values = manager.read()
        assert tuple(values["contact/cart_all"].shape) == (1, len(cart_live), 3)
        assert tuple(values["contact/humanoid_all"].shape) == (1, len(g1_live), 3)
        assert tuple(values["contact/humanoid_feet"].shape) == (1, 2, 3)
        assert tuple(values["contact/cart_all"].shape) != (
            1,
            len(cart_live) + len(g1_live),
            3,
        )

        assert env.reset_all().tolist() == [0]
        after_reset = manager.read()
        assert tuple(after_reset["contact/cart_all"].shape) == (1, len(cart_live), 3)
        assert tuple(after_reset["contact/humanoid_all"].shape) == (1, len(g1_live), 3)
        assert tuple(after_reset["contact/humanoid_feet"].shape) == (1, 2, 3)
    finally:
        env.close()
