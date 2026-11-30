"""Final-reference continuity, coordinated safety, and explicit overrides."""
from types import SimpleNamespace
import numpy as np
import pytest

from panda_cable_grasp.env.execution_reference import (
    AffineSpeedBall, ContinuousExecutionGuard, project_constraints,
)


def fake_base():
    gain = np.zeros((8, 10));gain[:7, 0] = 10.
    bias = np.zeros_like(gain);bias[:7, 2] = -1.
    return SimpleNamespace(
        data=SimpleNamespace(qpos=np.zeros(7),qvel=np.zeros(7),ctrl=np.zeros(8),time=0.),
        model=SimpleNamespace(actuator_gainprm=gain,actuator_biasprm=bias,
            actuator_ctrlrange=np.tile([-3., 3.],(8, 1)),jnt_range=np.tile([-3., 3.],(7, 1)),
            opt=SimpleNamespace(timestep=.002)),
        arm_actuator_ids=np.arange(7),arm_joint_ids=np.arange(7),arm_qpos_adr=np.arange(7),arm_dof_adr=np.arange(7),
        _arm_velocity_limits=np.ones(7),_arm_acceleration_limits=np.full(7, 10.),
        config=SimpleNamespace(table_execution_guard_enabled=True,low_level_velocity_guard_fraction=1.,
            arm_acceleration_limit_enabled=True,hand_cartesian_velocity_limit_enabled=False))


def guard():
    base = fake_base()
    return base, ContinuousExecutionGuard(base,geometry=SimpleNamespace(points=lambda: []))


def test_affine_cartesian_speed_projection_and_nullspace():
    matrix = np.c_[np.eye(3),np.zeros((3, 4))]
    ball = AffineSpeedBall(matrix,np.array([1., 0., 0.]),1.)
    target = np.array([2., 0., 0., 5., 6., 7., 8.])
    projected = ball.project(target)
    assert ball.residual(projected) < 1e-8
    np.testing.assert_allclose(projected,[0., 0., 0., 5., 6., 7., 8.],atol=1e-8)


def test_projection_coordinates_box_halfspace_and_cartesian_ball():
    ball = AffineSpeedBall(np.c_[np.eye(3),np.zeros((3, 4))],np.zeros(3),.5)
    A = np.eye(7)[[0]]
    target, feasible = project_constraints(np.ones(7),-np.ones(7),np.ones(7),A,np.array([.2]),[ball])
    assert feasible and target[0] >= .2-1e-6 and ball.residual(target)<1e-6
    assert np.max(np.abs(target)) <= 1.+1e-6


def test_continuous_reference_obeys_acceleration_through_target_reversal():
    b, g = guard();previous = np.zeros(7);previous_velocity = np.zeros(7)
    for k in range(120):
        requested = np.r_[np.full(7, .2 if k<60 else -.2), .7]
        before_q, before_v = b.data.qpos.copy(), b.data.qvel.copy()
        target = g.project(requested)
        np.testing.assert_array_equal(b.data.qpos,before_q)
        np.testing.assert_array_equal(b.data.qvel,before_v)
        velocity = (target[:7]-previous)/.002
        assert np.max(np.abs(velocity)) <= 1.+1e-6
        assert np.max(np.abs((velocity-previous_velocity)/.002)) <= 10.+1e-4
        assert target[7] == .7
        b.data.qpos[:] = target[:7];b.data.qvel[:] = velocity
        previous = target[:7].copy();previous_velocity = velocity
    assert g.acceleration_relaxations == 0 and g.infeasible_steps == 0


def test_speed_threshold_crossing_does_not_restore_far_target():
    b, g = guard();g.position[:] = .05;g.velocity[:] = .3
    previous = g.position.copy()
    for speed in (1.001, .999, 1.001, .999):
        b.data.qvel[:] = speed
        target = g.project(np.r_[np.full(7, .2), .4])
        assert np.max(np.abs(target[:7]-previous)) <= .002+1e-7
        assert np.min(target[:7]) > .04
        previous = target[:7].copy()


def test_measured_cartesian_speed_feedback_is_coordinated_with_table():
    b, g = guard()
    J = np.c_[np.eye(3),np.zeros((3, 4))]
    b._hand_jacobian = lambda:(J,np.zeros_like(J))
    b.config.hand_cartesian_velocity_limit_enabled = True
    b.config.hand_linear_velocity_limit = .1;b.config.hand_angular_velocity_limit = 1.
    b.data.qvel[0] = .2
    target = g.project(np.r_[np.ones(7), .6])
    servo = g.kp/g.kv*(target[:7]-b.data.qpos)
    assert np.linalg.norm(J@servo) <= .1+1e-6
    assert servo[0] < 0. and g.last_velocity_active
    assert target[7] == .6


def test_table_constraint_can_override_smoothness_but_is_never_filtered_afterwards():
    b, g = guard();normal = np.eye(7)[0]
    target = g.project(np.zeros(8),[(0,.0015,normal,-.2)])
    A, lower, _ = g.constraints([(0,.0015,normal,-.2)])
    servo = g.kp/g.kv*(target[:7]-b.data.qpos)
    assert np.all(A@servo >= lower-2e-6)
    assert g.acceleration_relaxations == 1 and g.reference_speed_overrides == 1
    assert g.last_stage == 2 and g.last_table_residual <= 2e-6


def test_infeasible_table_and_position_intersection_continues_with_reported_residual():
    b, g = guard();q = b.data.qpos.copy();v = b.data.qvel.copy();previous = g.position.copy()
    target = g.project(np.zeros(8),[(0,.0015,np.zeros(7),-.2)])
    np.testing.assert_array_equal(b.data.qpos,q);np.testing.assert_array_equal(b.data.qvel,v)
    assert np.isfinite(target).all()
    assert g.recovering and g.last_stage == 4
    assert g.last_table_residual > 0.
    assert g.last_recovery_kind == 'execution_min_violation'
    assert g.infeasible_steps == 1


@pytest.mark.parametrize('robot',['nero','panda'])
def test_environment_routes_final_target_and_resets_history(robot):
    from panda_cable_grasp.env.environment import CableGraspEnv,EnvConfig
    b = CableGraspEnv(EnvConfig(robot=robot,controller_profile='enhanced7_continuous_v1',
        table_execution_guard_enabled=True,arm_acceleration_limit_enabled=True))
    try:
        b.reset(seed=15)
        gains = b.model.actuator_gainprm.copy();forces = b.model.actuator_forcerange.copy()
        b.step(b.ready_ctrl.copy());g = b._table_execution_guard
        assert isinstance(g,ContinuousExecutionGuard) and g.steps == b.config.frame_skip
        assert b.info()['continuous_execution_reference_enabled']
        np.testing.assert_array_equal(b.model.actuator_gainprm,gains)
        np.testing.assert_array_equal(b.model.actuator_forcerange,forces)
        b.reset(seed=15)
        assert g.steps == 0 and g.infeasible_steps == 0
        np.testing.assert_array_equal(g.position,b.ready_ctrl[:7]);np.testing.assert_array_equal(g.velocity,np.zeros(7))
        b.config.continuous_execution_reference_enabled=False
        b.step(b.ready_ctrl.copy())
        assert type(b._table_execution_guard).__name__ == 'TableExecutionGuard'
    finally:b.close()
