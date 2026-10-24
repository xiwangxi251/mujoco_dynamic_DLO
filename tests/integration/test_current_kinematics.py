"""Geometry/Jacobians follow integrated state without mutating live caches."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig
from panda_cable_grasp.env.kinematics import current_kinematics
from panda_cable_grasp.env.table_execution_guard import TableGeometry


def live_state(base):
    data = base.data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(base.model, spec))
    mujoco.mj_getState(base.model, data, state, spec)
    arrays = {key: getattr(data, key).copy() for key in (
        'qacc', 'qfrc_bias', 'qfrc_actuator', 'actuator_force', 'efc_force',
        'geom_xpos', 'geom_xmat', 'xpos', 'xmat', 'subtree_com', 'cdof')}
    contacts = [(c.dist, c.pos.copy(), c.frame.copy(), c.efc_address)
                for c in data.contact]
    return state, arrays, contacts


def assert_same_state(before, after):
    np.testing.assert_array_equal(before[0], after[0])
    for key in before[1]:
        np.testing.assert_array_equal(before[1][key], after[1][key], err_msg=key)
    assert len(before[2]) == len(after[2])
    for a, b in zip(before[2], after[2]):
        assert a[0] == b[0] and a[3] == b[3]
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])


def expected_points(base, geometry, oracle):
    rows = []
    jp, jr = np.zeros((3, base.model.nv)), np.zeros((3, base.model.nv))
    for geom, vertices in geometry.meshes:
        world = vertices @ oracle.geom_xmat[geom].reshape(3, 3).T + oracle.geom_xpos[geom]
        valid = world[np.all(np.abs(world[:, :2]-geometry.xy) <= geometry.half, axis=1)]
        if not len(valid):
            continue
        point = valid[np.argmin(valid[:, 2])]
        mujoco.mj_jac(base.model, oracle, jp, jr, point, int(base.model.geom_bodyid[geom]))
        rows.append((geom, point[2]-geometry.top, jp[2, base.arm_dof_adr].copy(),
                     jp[2] @ oracle.qvel))
    return rows


@pytest.mark.parametrize('robot', ['nero', 'panda'])
@pytest.mark.parametrize('profile', ['enhanced6_bounded_dls_v1', 'enhanced7_continuous_v1'])
def test_geometry_and_hand_jacobian_match_full_forward_after_each_physics_step(robot, profile):
    base = CableGraspEnv(EnvConfig(robot=robot, controller_profile=profile,
        table_execution_guard_enabled=True, arm_acceleration_limit_enabled=True))
    try:
        base.reset(seed=17)
        base.data.time = 1.
        geometry = TableGeometry(base)
        oracle = mujoco.MjData(base.model)
        original_step = base._physics_step
        errors, samples = [], []

        def inspect_step():
            result = original_step()
            before = live_state(base)
            mujoco.mj_copyData(oracle, base.model, base.data)
            mujoco.mj_forward(base.model, oracle)
            ids = [g for g, _ in geometry.meshes]
            errors.append(float(np.max(np.abs(base.data.geom_xpos[ids]-oracle.geom_xpos[ids]))))
            actual = geometry.points()
            expected = expected_points(base, geometry, oracle)
            assert [r[0] for r in actual] == [r[0] for r in expected]
            assert expected
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a[1], b[1], atol=1e-12, rtol=0)
                np.testing.assert_allclose(a[2], b[2], atol=1e-12, rtol=0)
                np.testing.assert_allclose(a[3], b[3], atol=1e-12, rtol=0)
            jp, jr = np.zeros((3, base.model.nv)), np.zeros((3, base.model.nv))
            tcp = (oracle.xpos[base.hand_id]
                   + oracle.xmat[base.hand_id].reshape(3, 3) @ base.GRASP_CENTER_LOCAL)
            mujoco.mj_jac(base.model, oracle, jp, jr, tcp, base.hand_id)
            actual_jp, actual_jr = base._hand_jacobian()
            np.testing.assert_allclose(actual_jp, jp, atol=1e-12, rtol=0)
            np.testing.assert_allclose(actual_jr, jr, atol=1e-12, rtol=0)
            assert_same_state(before, live_state(base))
            samples.append(len(actual))
            return result

        base._physics_step = inspect_step
        for _ in range(5):
            request = base.ready_ctrl.copy()
            request[:3] += [.08, -.04, .03]
            base.step(request)
        assert len(samples) == 50
        assert max(errors) > 1e-8  # Test really exercised stale live geometry.
        scratch = base._current_kinematics_data
        base.reset(seed=18)
        geometry.points()
        assert base._current_kinematics_data is scratch
        mujoco.mj_copyData(oracle, base.model, base.data)
        mujoco.mj_forward(base.model, oracle)
        np.testing.assert_allclose(scratch.geom_xpos, oracle.geom_xpos, atol=1e-12, rtol=0)
    finally:
        base.close()


def test_unchanged_time_state_and_mocap_edits_refresh_reusable_snapshot():
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><joint name="joint" type="hinge" axis="0 0 1"/>
        <geom type="box" size=".1 .02 .02" pos=".2 0 0"/></body>
      <body mocap="true"><geom type="sphere" size=".01"/></body>
      </worldbody></mujoco>''')
    base = SimpleNamespace(model=model, data=mujoco.MjData(model))
    mujoco.mj_forward(model, base.data)
    scratch = current_kinematics(base)
    old = scratch.geom_xpos.copy()
    base.data.qpos[0] = .7
    base.data.qvel[0] = .4
    base.data.mocap_pos[0] = [.1, .2, .3]
    base.data.mocap_quat[0] = [np.cos(.2), 0, np.sin(.2), 0]
    before = live_state(base)
    assert current_kinematics(base) is scratch
    assert not np.array_equal(scratch.geom_xpos, old)
    oracle = mujoco.MjData(model)
    mujoco.mj_copyData(oracle, model, base.data)
    mujoco.mj_forward(model, oracle)
    for key in ('geom_xpos', 'geom_xmat', 'subtree_com', 'cdof', 'qvel'):
        np.testing.assert_allclose(getattr(scratch, key), getattr(oracle, key), atol=1e-12, rtol=0)
    assert scratch.time == 0.
    assert_same_state(before, live_state(base))
