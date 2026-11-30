"""Exact final gains, gain-cache coherence, and unchanged physical envelope."""
import numpy as np
import pytest
from panda_cable_grasp.env.environment import (
    CableGraspEnv,EnvConfig,NERO_REFERENCE_KP,NERO_REFERENCE_KD,
)

@pytest.mark.parametrize('profile,kp,kd',[
    ('reference_v1',NERO_REFERENCE_KP,NERO_REFERENCE_KD),
])
def test_exact_pd_gains_reset_and_reconfiguration(profile,kp,kd):
    b=CableGraspEnv(EnvConfig(robot='nero',controller_profile='enhanced7_continuous_v1',
        nero_pd_gain_profile=profile,table_execution_guard_enabled=True))
    try:
        ids=b.arm_actuator_ids
        for seed in (15,16):
            b.reset(seed=seed);b.configure_controller_profile('enhanced7_continuous_v1')
            np.testing.assert_array_equal(b.model.actuator_gainprm[ids,0],kp)
            np.testing.assert_array_equal(b.model.actuator_biasprm[ids,1],-np.asarray(kp))
            np.testing.assert_array_equal(b.model.actuator_biasprm[ids,2],-np.asarray(kd))
    finally:b.close()

def test_profile_change_refreshes_guard_without_resetting_history_or_force_limits():
    b=CableGraspEnv(EnvConfig(robot='nero',controller_profile='enhanced7_continuous_v1',
        table_execution_guard_enabled=True,nero_pd_gain_profile='reference_v1'))
    try:
        b.step(b.ready_ctrl.copy());g=b._table_execution_guard
        q,v,position,velocity=b.data.qpos.copy(),b.data.qvel.copy(),g.position.copy(),g.velocity.copy()
        force=b.model.actuator_forcerange.copy();mass=b.model.body_mass.copy();gains=b.model.actuator_gainprm.copy()
        b.configure_nero_pd_gains('reference_v1')
        np.testing.assert_array_equal(g.kp,NERO_REFERENCE_KP);np.testing.assert_array_equal(g.kv,NERO_REFERENCE_KD)
        for actual,expected in [(b.data.qpos,q),(b.data.qvel,v),(g.position,position),(g.velocity,velocity),
                (b.model.actuator_forcerange,force),(b.model.body_mass,mass)]:np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(b.model.actuator_gainprm[b.gripper_actuator_id],gains[b.gripper_actuator_id])
        assert b._gravity_ff_enabled
    finally:b.close()

def test_invalid_profile_rejected():
    with pytest.raises(ValueError,match='nero_pd_gain_profile'):EnvConfig(nero_pd_gain_profile='unknown')
