"""MuJoCo contact-manifold query behavior over a declared contact group."""

from __future__ import annotations

from unigym.backends.compose import backend_runtime

from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from unigym.backends.mujoco.query import MujocoQuery
from unigym.contacts.manager import build_contact_manager
from unigym.props import build_prop_manager
from unigym.query import ObjectRef, QueryReferenceError, QueryStaleError
from unigym.runtime.actions import NamedAction
from unigym.contacts.config import parse_contact_config

PROP_CRATE = """    <body name="Prop_crate" pos="0.3 0 0.05">
      <freejoint/>
      <geom name="crate_geom" type="box" size="0.05 0.05 0.05" mass="0.5"/>
    </body>"""

PROP_DECOY = """    <body name="Prop_decoy" pos="-0.3 0 0.05">
      <freejoint/>
      <geom name="decoy_geom" type="box" size="0.05 0.05 0.05" mass="0.5"/>
    </body>"""


def _mjcf(tmp_path: Path) -> Path:
    from tests.backends.mujoco.conftest import tiny_mjcf_source

    source = tiny_mjcf_source().replace("  </worldbody>", PROP_CRATE + "\n  </worldbody>", 1)
    path = tmp_path / "query_contacts.xml"
    path.write_text(source, encoding="utf-8")
    return path


def _mjcf_with_decoy(tmp_path: Path) -> Path:
    from tests.backends.mujoco.conftest import tiny_mjcf_source

    source = tiny_mjcf_source().replace(
        "  </worldbody>", PROP_CRATE + "\n" + PROP_DECOY + "\n  </worldbody>", 1
    )
    path = tmp_path / "query_contacts_scan.xml"
    path.write_text(source, encoding="utf-8")
    return path


def _manager(groups=None):
    manager = build_contact_manager(
        parse_contact_config(
            groups
            or [
                {
                    "name": "crate_floor",
                    "sensor_refs": [{"owner": "object", "name": "crate"}],
                    "filter_refs": [{"owner": "environment", "body": "world"}],
                    "frame": "world",
                }
            ],
            config_path="<test>",
        ),
        backend="mujoco",
        contact_factory=backend_runtime("mujoco").bindings.contact_backend,
        articulation_names=("tiny",),
        prop_names=["crate"],
    )
    assert manager is not None
    return manager


def _step(env, steps: int = 5) -> None:
    action = NamedAction.zeros(env.num_envs, "tiny", ("elbow", "shoulder"), "position")
    for _ in range(steps):
        env.step((action,))


def _env(tiny_env_factory, tmp_path, manager, num_envs: int = 1):
    return tiny_env_factory(mjcf=_mjcf(tmp_path), contact_manager=manager, num_envs=num_envs)


def _prop_manager():
    """Declare a free crate prop so the scratch can move it through the public face."""
    return build_prop_manager(
        {
            "types": [
                {
                    "name": "crate",
                    "type": "box",
                    "size": [0.1, 0.1, 0.1],
                    "aabb": {
                        "center": [0.0, 0.0, 0.05],
                        "half_extents": [0.05, 0.05, 0.05],
                    },
                    "placement": {
                        "mode": "fixed",
                        "x_range": [0.5, 0.5],
                        "y_range": [0.0, 0.0],
                        "z_range": [0.3, 0.3],
                    },
                }
            ]
        },
        num_envs=1,
        env_spacing=2.0,
        device="cpu",
        backend="mujoco",
        prop_backend=backend_runtime("mujoco").bindings.prop_backend,
        mujoco_prop_backend=backend_runtime("mujoco").bindings.prop_backend,
    )


def _scratch_env(tiny_env_factory):
    """Build a one-env crate scene and settle the crate onto the floor."""
    env = tiny_env_factory(prop_manager=_prop_manager(), contact_manager=_manager())
    _step(env, 60)
    return env


def test_manifold_reads_the_declared_group_contact(tiny_env_factory, tmp_path) -> None:
    """Active crate/world contacts are returned with neutral body/geom names."""
    manager = _manager()
    env = _env(tiny_env_factory, tmp_path, manager)
    _step(env)

    manifold = MujocoQuery(env).contacts.manifold("crate_floor")

    assert manifold.group == "crate_floor"
    assert manifold.env_ids.tolist() == [0]
    assert manifold.points
    point = manifold.points[0]
    assert {point.body1, point.body2} == {"Prop_crate", "world"}
    assert {point.geom1, point.geom2} == {"crate_geom", "floor"}
    assert point.env_id == 0
    assert point.normal_w is not None
    assert point.frame_w is not None
    assert point.friction_force_w is not None
    assert tuple(point.pos_w.shape) == (3,)
    assert tuple(point.normal_w.shape) == (3,)
    assert tuple(point.frame_w.shape) == (3, 3)
    assert tuple(point.friction_force_w.shape) == (3,)
    assert point.normal_force_n > 0.0
    assert point.separation_m <= 1e-3


def test_manifold_force_frame_and_sign_match_the_contact_list(tiny_env_factory, tmp_path) -> None:
    """Force is the geom2-body force in the contact frame, rotated to world."""
    manager = _manager()
    env = _env(tiny_env_factory, tmp_path, manager)
    _step(env)
    point = MujocoQuery(env).contacts.manifold("crate_floor").points[0]

    data = env.mj_data
    contact_id = point.contact_id
    expected = np.zeros(6, dtype=np.float64)
    mujoco.mj_contactForce(env.mj_model, data, contact_id, expected)
    frame = np.asarray(data.contact.frame)[contact_id].reshape(3, 3)
    assert point.frame_w is not None
    assert point.normal_w is not None
    assert point.friction_force_w is not None

    np.testing.assert_allclose(point.pos_w.numpy(), data.contact.pos[contact_id])
    np.testing.assert_allclose(point.frame_w.numpy(), frame)
    np.testing.assert_allclose(point.normal_w.numpy(), frame[0])
    assert point.normal_force_n == pytest.approx(float(expected[0]))
    assert point.separation_m == pytest.approx(float(data.contact.dist[contact_id]))
    tangential = np.array([0.0, expected[1], expected[2]], dtype=np.float64)
    np.testing.assert_allclose(point.friction_force_w.numpy(), frame.T @ tangential)


def test_manifold_never_scans_contacts_outside_the_group(tiny_env_factory, tmp_path) -> None:
    """A contact group with no active pair returns an empty manifold."""
    manager = _manager(
        [
            {
                "name": "crate_floor",
                "sensor_refs": [{"owner": "object", "name": "crate"}],
                "filter_refs": [{"owner": "environment", "body": "world"}],
                "frame": "world",
            },
            {
                "name": "tip_floor",
                "sensor_refs": [{"owner": "robot", "articulation": "tiny", "body": "tip"}],
                "filter_refs": [{"owner": "environment", "body": "world"}],
                "frame": "world",
            },
        ]
    )
    env = _env(tiny_env_factory, tmp_path, manager)
    _step(env)
    query = MujocoQuery(env)

    assert query.contacts.manifold("crate_floor").points
    empty = query.contacts.manifold("tip_floor")
    assert empty.points == ()
    assert empty.group == "tip_floor"


def test_manifold_selects_one_env(tiny_env_factory, tmp_path) -> None:
    """The env selection limits both the contact read and the output ids."""
    manager = _manager()
    env = _env(tiny_env_factory, tmp_path, manager, num_envs=2)
    _step(env)

    manifold = MujocoQuery(env).contacts.manifold("crate_floor", env=1)

    assert manifold.env_ids.tolist() == [1]
    assert manifold.points
    assert {point.env_id for point in manifold.points} == {1}


def test_unknown_group_names_the_declared_groups(tiny_env_factory, tmp_path) -> None:
    """An unknown group is a reference error, never an empty manifold."""
    env = _env(tiny_env_factory, tmp_path, _manager())
    _step(env)

    with pytest.raises(QueryReferenceError, match=r"ghost.*crate_floor"):
        MujocoQuery(env).contacts.manifold("ghost")


def test_manifold_after_query_close_is_stale(tiny_env_factory, tmp_path) -> None:
    """A closed query handle rejects contact reads."""
    env = _env(tiny_env_factory, tmp_path, _manager())
    _step(env)
    query = MujocoQuery(env)
    query.close()

    with pytest.raises(QueryStaleError, match="stale"):
        query.contacts.manifold("crate_floor")


def test_contact_jacobian_and_wrench_are_native(tiny_env_factory, tmp_path) -> None:
    """P1A-2 declares the contact constraint rows and wrench as native."""
    env = _env(tiny_env_factory, tmp_path, _manager())
    query = MujocoQuery(env)

    assert query.capabilities.supports("contacts.manifold") == "native"
    assert query.capabilities.supports("contacts.jacobian") == "native"
    assert query.capabilities.supports("contacts.wrench_to_joint") == "native"
    query.require("contacts.jacobian", "contacts.wrench_to_joint")


def test_manifold_result_is_a_detached_copy(tiny_env_factory, tmp_path) -> None:
    """Mutating a returned point never mutates the live MjData."""
    env = _env(tiny_env_factory, tmp_path, _manager())
    _step(env)
    point = MujocoQuery(env).contacts.manifold("crate_floor").points[0]
    contact_id = point.contact_id
    original = float(env.mj_data.contact.pos[contact_id][0])

    point.pos_w[0] = 123.0

    assert float(env.mj_data.contact.pos[contact_id][0]) == original


def test_scratch_contacts_follow_writes_and_leave_live_contacts_untouched(
    tiny_env_factory,
) -> None:
    """A scratch contact manifold tracks scratch writes while the live contacts stay put."""
    env = _scratch_env(tiny_env_factory)
    query = MujocoQuery(env)
    live_ncon = int(env.mj_data.ncon)
    live_contacts = np.asarray(env.mj_data.contact.pos[:live_ncon]).copy()
    live_pose = query.state.object_state(ObjectRef("crate"))
    live_pos = live_pose.pos_w[0].clone()
    live_quat = live_pose.quat_wxyz[0].clone()
    away = live_pos.clone()
    away[2] += 1.0

    with query.scratch(0) as scratch:
        assert scratch.contacts().manifold("crate_floor").points

        scratch.set_root_state("crate", pos_w=away, quat_wxyz=live_quat)
        scratch.forward()
        assert scratch.contacts().manifold("crate_floor").points == ()
        assert int(env.mj_data.ncon) == live_ncon
        np.testing.assert_allclose(
            np.asarray(env.mj_data.contact.pos[:live_ncon]),
            live_contacts,
        )

        scratch.set_root_state("crate", pos_w=live_pos, quat_wxyz=live_quat)
        scratch.forward()
        assert scratch.contacts().manifold("crate_floor").points

    with pytest.raises(QueryStaleError, match="scratch"):
        scratch.contacts().manifold("crate_floor")


def test_scratch_contact_jacobian_reads_the_scratch_constraint_rows(tiny_env_factory) -> None:
    """A scratch manifold point maps to scratch constraint rows in the articulation layout."""
    env = _scratch_env(tiny_env_factory)
    query = MujocoQuery(env)

    with query.scratch(0) as scratch:
        contacts = scratch.contacts()
        point = contacts.manifold("crate_floor").points[0]
        jacobian = contacts.jacobian(point, "tiny")
        wrench = contacts.wrench_to_joint(point, "tiny")

    assert jacobian.frame == "contact"
    assert jacobian.layout.articulation == "tiny"
    assert jacobian.rows.shape[0] > 0
    assert jacobian.rows.shape[1] == jacobian.layout.nv
    assert jacobian.layout.nv < env.mj_model.nv
    assert tuple(wrench.shape) == (jacobian.layout.nv,)
    assert torch.isfinite(wrench).all()


def test_scan_reads_active_contacts_without_a_declared_group(tiny_env_factory, tmp_path) -> None:
    """A scene with no contacts: section still scans its active contacts."""
    env = tiny_env_factory(mjcf=_mjcf(tmp_path), contact_manager=None)
    _step(env)
    query = MujocoQuery(env)

    assert env.contact_manager is None
    manifold = query.contacts.scan()

    assert manifold.group == "*"
    assert manifold.env_ids.tolist() == [0]
    assert manifold.points
    assert all(point.group == "*" for point in manifold.points)
    bodies = {name for point in manifold.points for name in (point.body1, point.body2)}
    assert {"Prop_crate", "world"} <= bodies
    assert query.capabilities.supports("contacts.scan") == "native"


def test_scan_returns_grouped_and_ungrouped_contacts(tiny_env_factory, tmp_path) -> None:
    """The scan includes contacts outside the declared contact group."""
    env = tiny_env_factory(mjcf=_mjcf_with_decoy(tmp_path), contact_manager=_manager())
    _step(env)
    query = MujocoQuery(env)

    grouped = query.contacts.manifold("crate_floor")
    scanned = query.contacts.scan()

    assert grouped.points
    assert not any("Prop_decoy" in (point.body1, point.body2) for point in grouped.points)
    assert any("Prop_decoy" in (point.body1, point.body2) for point in scanned.points)
    assert any("Prop_crate" in (point.body1, point.body2) for point in scanned.points)
    assert len(scanned.points) > len(grouped.points)
    assert all(point.group == "*" for point in scanned.points)


def test_scan_preserves_env_order_and_empty_selection(tiny_env_factory, tmp_path) -> None:
    """The scan follows the requested env order and returns an empty selection."""
    env = _env(tiny_env_factory, tmp_path, _manager(), num_envs=2)
    _step(env)
    query = MujocoQuery(env)

    manifold = query.contacts.scan(env=[1, 0])
    order = {env_id: index for index, env_id in enumerate([1, 0])}
    point_order = [order[point.env_id] for point in manifold.points]

    assert manifold.env_ids.tolist() == [1, 0]
    assert manifold.points
    assert point_order == sorted(point_order)

    empty = query.contacts.scan(env=[])
    assert empty.group == "*"
    assert empty.env_ids.numel() == 0
    assert empty.points == ()


def test_scratch_scan_follows_writes_and_leaves_live_contacts_untouched(
    tiny_env_factory,
) -> None:
    """A scratch scan tracks scratch contacts while the live contact list stays put."""
    env = _scratch_env(tiny_env_factory)
    query = MujocoQuery(env)
    live_ncon = int(env.mj_data.ncon)
    live_contacts = np.asarray(env.mj_data.contact.pos[:live_ncon]).copy()
    live_pose = query.state.object_state(ObjectRef("crate"))
    live_pos = live_pose.pos_w[0].clone()
    live_quat = live_pose.quat_wxyz[0].clone()
    away = live_pos.clone()
    away[2] += 1.0

    with query.scratch(0) as scratch:
        before = scratch.contacts().scan()
        assert before.group == "*"
        assert before.points

        scratch.set_root_state("crate", pos_w=away, quat_wxyz=live_quat)
        scratch.forward()
        after = scratch.contacts().scan()
        assert not any("Prop_crate" in (point.body1, point.body2) for point in after.points)
        assert int(env.mj_data.ncon) == live_ncon
        np.testing.assert_allclose(
            np.asarray(env.mj_data.contact.pos[:live_ncon]),
            live_contacts,
        )

        scratch.set_root_state("crate", pos_w=live_pos, quat_wxyz=live_quat)
        scratch.forward()
        restored = scratch.contacts().scan()
        assert any("Prop_crate" in (point.body1, point.body2) for point in restored.points)

    with pytest.raises(QueryStaleError, match="scratch"):
        scratch.contacts().scan()


def _reference_contacts(env, *, sensor_body=None, filter_body=None):
    """The direct ``MjData`` + ``mj_contactForce`` contact reference rows."""
    data = env.mj_data
    model = env.mj_model
    rows = []
    for contact_id in range(int(data.ncon)):
        geom1 = int(data.contact.geom[contact_id, 0])
        geom2 = int(data.contact.geom[contact_id, 1])
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        if sensor_body is not None:
            if body1 == sensor_body:
                other = body2
            elif body2 == sensor_body:
                other = body1
            else:
                continue
            if filter_body is not None:
                if other != filter_body:
                    continue
            elif other == sensor_body:
                continue
        force = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, contact_id, force)
        frame = np.asarray(data.contact.frame[contact_id], dtype=np.float64).reshape(3, 3)
        tangential = np.array([0.0, force[1], force[2]], dtype=np.float64)
        rows.append(
            {
                "contact_id": contact_id,
                "body1": model.body(body1).name or f"<unnamed:body:{body1}>",
                "body2": model.body(body2).name or f"<unnamed:body:{body2}>",
                "geom1": model.geom(geom1).name or None,
                "geom2": model.geom(geom2).name or None,
                "pos": np.asarray(data.contact.pos[contact_id], dtype=np.float64),
                "normal": frame[0],
                "frame": frame,
                "separation": float(data.contact.dist[contact_id]),
                "normal_force": float(force[0]),
                "friction": frame.T @ tangential,
            }
        )
    return rows


def _assert_points_equal(manifold, expected) -> None:
    """Assert every projected field equals the direct MjData reference."""
    assert len(manifold.points) == len(expected)
    for point, reference in zip(manifold.points, expected):
        assert point.group == manifold.group
        assert point.env_id == 0
        assert point.contact_id == reference["contact_id"]
        assert point.body1 == reference["body1"]
        assert point.body2 == reference["body2"]
        assert point.geom1 == reference["geom1"]
        assert point.geom2 == reference["geom2"]
        np.testing.assert_array_equal(point.pos_w.numpy(), reference["pos"])
        np.testing.assert_array_equal(point.normal_w.numpy(), reference["normal"])
        np.testing.assert_array_equal(point.frame_w.numpy(), reference["frame"])
        assert point.separation_m == pytest.approx(reference["separation"])
        assert point.normal_force_n == pytest.approx(reference["normal_force"])
        np.testing.assert_array_equal(point.friction_force_w.numpy(), reference["friction"])


def test_manifold_projection_is_field_exact_against_the_mjdata_reference(
    tiny_env_factory, tmp_path
) -> None:
    """A manifold's fields equal the direct MjData + mj_contactForce reference."""
    env = _env(tiny_env_factory, tmp_path, _manager())
    _step(env)
    model = env.mj_model
    expected = _reference_contacts(
        env,
        sensor_body=int(model.body("Prop_crate").id),
        filter_body=int(model.body("world").id),
    )

    manifold = MujocoQuery(env).contacts.manifold("crate_floor")

    _assert_points_equal(manifold, expected)
    assert manifold.points


def test_scan_projection_is_field_exact_against_the_mjdata_reference(
    tiny_env_factory, tmp_path
) -> None:
    """A scan's fields equal the direct MjData + mj_contactForce reference."""
    env = tiny_env_factory(mjcf=_mjcf_with_decoy(tmp_path), contact_manager=_manager())
    _step(env)

    scanned = MujocoQuery(env).contacts.scan()

    _assert_points_equal(scanned, _reference_contacts(env))
    assert scanned.points


def _effective_contact_rows(model, dim: int) -> int:
    """The direct friction-cone row count for one contact dimension."""
    cone = int(model.opt.cone)
    if cone == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        return dim
    if cone == int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
        return max(1, 2 * (dim - 1))
    raise AssertionError(f"unexpected friction cone {cone}")


def _contact_layout_columns(env, layout):
    """The articulation DOF columns the contact rows are scoped to."""
    art = env.articulations["tiny"]
    columns: list[int] = []
    if layout.base_dofs:
        assert art.free_dof_adr is not None
        columns.extend(range(int(art.free_dof_adr), int(art.free_dof_adr) + 6))
    columns.extend(int(env.mj_model.joint(name).dofadr.item()) for name in layout.joint_names)
    assert len(columns) == layout.nv
    return columns


def _direct_contact_block(env, point, columns):
    """The direct dense ``efc_J`` block and ``efc_force`` slice for one point."""
    data = env.mj_data
    model = env.mj_model
    address = int(data.contact.efc_address[point.contact_id])
    rows = _effective_contact_rows(model, int(data.contact.dim[point.contact_id]))
    dense = np.asarray(data.efc_J, dtype=np.float64).reshape(int(data.nefc), int(model.nv))
    force = np.asarray(data.efc_force, dtype=np.float64).reshape(-1)[address : address + rows]
    return dense[address : address + rows, :][:, columns], force


def _tip_manager():
    """Declare the arm tip against the world floor for a nonzero row block."""
    return build_contact_manager(
        parse_contact_config(
            [
                {
                    "name": "tip_floor",
                    "sensor_refs": [{"owner": "robot", "articulation": "tiny", "body": "tip"}],
                    "filter_refs": [{"owner": "environment", "body": "world"}],
                    "frame": "world",
                }
            ],
            config_path="<test>",
        ),
        backend="mujoco",
        contact_factory=backend_runtime("mujoco").bindings.contact_backend,
        articulation_names=("tiny",),
    )


def _tip_env(tiny_env_factory, tmp_path):
    """Build a tiny arm env that has settled its tip onto the floor."""
    env = _env(tiny_env_factory, tmp_path, _tip_manager())
    _step(env, 30)
    return env


def test_contact_jacobian_and_wrench_match_the_direct_efc_rows(tiny_env_factory, tmp_path) -> None:
    """A manifold point's rows/force equal the direct ``efc_J``/``efc_force``."""
    env = _tip_env(tiny_env_factory, tmp_path)
    query = MujocoQuery(env)
    point = query.contacts.manifold("tip_floor").points[0]

    jacobian = query.contacts.jacobian(point, "tiny")
    wrench = query.contacts.wrench_to_joint(point, "tiny")

    columns = _contact_layout_columns(env, jacobian.layout)
    block, force = _direct_contact_block(env, point, columns)
    assert np.count_nonzero(block) > 0
    np.testing.assert_array_equal(jacobian.rows.numpy(), block)
    np.testing.assert_array_equal(wrench.numpy(), block.T @ force)
    assert float(np.linalg.norm(wrench.numpy())) > 0.0


def test_scratch_contact_jacobian_and_wrench_match_the_direct_efc_rows(
    tiny_env_factory,
) -> None:
    """A scratch manifold point reads the scratch copy's dense constraint rows."""
    env = tiny_env_factory(contact_manager=_tip_manager())
    _step(env, 30)
    query = MujocoQuery(env)
    live_point = query.contacts.manifold("tip_floor").points[0]
    live_jacobian = query.contacts.jacobian(live_point, "tiny")

    with query.scratch(0) as scratch:
        point = scratch.contacts().manifold("tip_floor").points[0]
        jacobian = scratch.contacts().jacobian(point, "tiny")
        wrench = scratch.contacts().wrench_to_joint(point, "tiny")

    columns = _contact_layout_columns(env, live_jacobian.layout)
    block, force = _direct_contact_block(env, live_point, columns)
    assert np.count_nonzero(block) > 0
    assert jacobian.layout == live_jacobian.layout
    np.testing.assert_array_equal(jacobian.rows.numpy(), block)
    np.testing.assert_array_equal(wrench.numpy(), block.T @ force)
