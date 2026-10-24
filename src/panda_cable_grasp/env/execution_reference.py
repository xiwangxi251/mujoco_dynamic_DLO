"""Continuous 500 Hz reference with coordinated command-space safety constraints.

Only position targets are changed. Servo equilibrium is a kinematic prediction,
not a bound on physical velocity/acceleration or a certified contact barrier.
"""
import numpy as np
from scipy.optimize import minimize

from .table_execution_guard import TableExecutionGuard


class AffineSpeedBall:
    """Euclidean projection onto ||matrix @ velocity + offset|| <= limit."""
    def __init__(self, matrix, offset, limit):
        self.matrix, self.offset, self.limit = matrix, offset, float(limit)
        self.left, self.singular, self.right = np.linalg.svd(matrix, full_matrices=False)

    def residual(self, value):
        return max(0., float(np.linalg.norm(self.matrix @ value + self.offset))-self.limit)

    def project(self, value):
        y = self.left.T @ (self.matrix @ value + self.offset)
        if np.linalg.norm(y) <= self.limit:
            return value.copy()
        squared = self.singular**2
        def excess(multiplier):
            return np.linalg.norm(y/(1.+multiplier*squared))-self.limit
        lo, hi = 0., 1.
        for _ in range(60):
            if excess(hi) <= 0.:
                break
            hi *= 2.
        else:
            return value.copy()  # Infeasibility is checked by the caller.
        for _ in range(35):
            mid = .5*(lo+hi)
            if excess(mid) > 0.:lo = mid
            else:hi = mid
        return value-self.right.T @ (hi*self.singular*y/(1.+hi*squared))


def project_constraints(preferred, lower, upper, normals, bounds, balls, sweeps=48):
    """Dykstra projection; return feasibility, never silently accept a residual."""
    tolerance = 1e-6
    if np.any(lower > upper):
        return preferred.copy(), False
    norms = np.linalg.norm(normals, axis=1)
    if np.any((norms < 1e-12) & (bounds > tolerance)):
        return preferred.copy(), False
    active = norms >= 1e-12
    A, b = normals[active]/norms[active, None], bounds[active]/norms[active]
    def feasible(value):
        return (np.all(value >= lower-tolerance) and np.all(value <= upper+tolerance)
                and np.all(A @ value >= b-tolerance)
                and all(ball.residual(value) <= tolerance for ball in balls))
    if feasible(preferred):return preferred.copy(), True
    value = preferred.copy()
    corrections = np.zeros((len(A)+len(balls)+1, 7))
    for _ in range(sweeps):
        for i, (normal, bound) in enumerate(zip(A, b)):
            candidate = value+corrections[i]
            projected = candidate+max(0., bound-normal@candidate)*normal
            corrections[i] = candidate-projected;value = projected
        for i, ball in enumerate(balls, start=len(A)):
            candidate = value+corrections[i];projected = ball.project(candidate)
            corrections[i] = candidate-projected;value = projected
        candidate = value+corrections[-1]
        value = np.clip(candidate, lower, upper);corrections[-1] = candidate-value
        if feasible(value):return value, True
    # Tangent halfspace/ball intersections can converge slowly under alternating
    # projection. Confirm feasibility before dropping a constraint priority.
    constraints = [] if not len(A) else [dict(type='ineq',fun=lambda v:A@v-b,jac=lambda v:A)]
    for ball in balls:
        scale = max(ball.limit**2, 1e-6)
        constraints.append(dict(type='ineq',
            fun=lambda v, ball=ball, scale=scale:(ball.limit**2-np.sum((ball.matrix@v+ball.offset)**2))/scale,
            jac=lambda v, ball=ball, scale=scale:-2.*ball.matrix.T@(ball.matrix@v+ball.offset)/scale))
    solution = minimize(lambda v:.5*np.sum((v-preferred)**2),np.clip(value, lower, upper),
        jac=lambda v:v-preferred,bounds=list(zip(lower, upper)),constraints=constraints,
        method='SLSQP',options=dict(ftol=1e-11,maxiter=80))
    return solution.x, bool(np.all(np.isfinite(solution.x)) and feasible(solution.x))


class ContinuousExecutionGuard(TableExecutionGuard):
    """One final projection for reference motion, servo speed, and table limits.

    Priority: joint position/table -> servo speed -> reference speed -> reference
    acceleration. A safety override is explicit and counted, not hidden behind
    an apparent acceleration guarantee. No smoothing follows the projection.
    """
    def __init__(self, base, geometry=None, config=None):
        kwargs = {} if config is None else dict(config=config)
        super().__init__(base, geometry=geometry, **kwargs)
        self.reset()

    def reset(self):
        super().reset()
        self.position = self.base.data.ctrl[:7].copy()
        self.velocity = np.zeros(7)
        self.acceleration_relaxations = self.reference_speed_overrides = 0
        self.servo_speed_overrides = self.infeasible_steps = 0
        self.last_stage = 0
        self.last_velocity_active = self.last_reference_active = False
        self.last_acceleration_ratio = self.max_acceleration_ratio = 0.
        self.last_table_residual = 0.

    def project(self, requested, points=None):
        b = self.base;dt = float(b.model.opt.timestep)
        q = b.data.qpos[b.arm_qpos_adr]
        qdot = b.data.qvel[b.arm_dof_adr]
        gain = self.kp/self.kv;inverse = 1./gain
        vmax = np.asarray(b._arm_velocity_limits)*b.config.low_level_velocity_guard_fraction
        amax = np.asarray(b._arm_acceleration_limits)
        if b.config.table_execution_guard_enabled:
            A, table_lower, feedback = self.constraints(points)
        else:
            A, table_lower, feedback = np.empty((0, 7)), np.empty(0), False
            self.last_min_clearance = np.inf
        self.steps += 1

        error = requested[:7]-self.position
        desired_velocity = np.sign(error)*np.minimum(vmax, np.sqrt(2.*amax*np.abs(error)))
        acceleration_enabled = b.config.arm_acceleration_limit_enabled
        if acceleration_enabled:
            nominal_velocity = np.clip(desired_velocity, self.velocity-amax*dt, self.velocity+amax*dt)
        else:
            nominal_velocity = np.clip(error/dt, -vmax, vmax)
        preferred_position = self.position+dt*nominal_velocity
        preferred = gain*(preferred_position-q)
        ranges = b.model.jnt_range[b.arm_joint_ids]
        ctrl_ranges = b.model.actuator_ctrlrange[b.arm_actuator_ids]
        position_lower = np.maximum(ranges[:, 0], ctrl_ranges[:, 0])
        position_upper = np.minimum(ranges[:, 1], ctrl_ranges[:, 1])
        hard_lower, hard_upper = gain*(position_lower-q), gain*(position_upper-q)

        # Continuous measured-speed feedback starts one nominal substep before
        # the limit. Unlike the old guard, it never resets targets to q_actual.
        onset = np.maximum(0., vmax-amax*dt)
        feedback_gain = self.config.velocity_feedback_gain
        servo_lower = np.minimum(vmax, -vmax+feedback_gain*np.maximum(0., -qdot-onset))
        servo_upper = np.maximum(-vmax, vmax-feedback_gain*np.maximum(0., qdot-onset))
        motion_lower = gain*(self.position-dt*vmax-q)
        motion_upper = gain*(self.position+dt*vmax-q)
        acceleration_lower = gain*(self.position+dt*(self.velocity-dt*amax)-q)
        acceleration_upper = gain*(self.position+dt*(self.velocity+dt*amax)-q)

        servo_balls, reference_balls, servo_normals, servo_bounds = [], [], [], []
        cartesian_feedback_active = False
        if b.config.hand_cartesian_velocity_limit_enabled:
            jp, jr = b._hand_jacobian()
            for jacobian, limit in ((jp, b.config.hand_linear_velocity_limit),
                                    (jr, b.config.hand_angular_velocity_limit)):
                J = jacobian[:, b.arm_dof_adr]
                limit *= b.config.low_level_velocity_guard_fraction
                servo_balls.append(AffineSpeedBall(J, np.zeros(3), limit))
                reference_balls.append(AffineSpeedBall(J*inverse[None, :]/dt,
                    J@(q-self.position)/dt, limit))
                actual = J@qdot;speed = float(np.linalg.norm(actual))
                onset_cartesian = max(0., limit-dt*np.linalg.norm(np.abs(J)@amax))
                if speed > onset_cartesian and speed > 1e-12:
                    cap = max(-limit, limit-feedback_gain*(speed-onset_cartesian))
                    servo_normals.append(-(actual/speed)@J);servo_bounds.append(-cap)
                    cartesian_feedback_active = True
        servo_A = np.asarray(servo_normals).reshape(-1, 7)
        servo_b = np.asarray(servo_bounds)

        accepted = False
        for stage in range(4):
            lower, upper = hard_lower.copy(), hard_upper.copy()
            balls = []
            if stage < 3:
                lower = np.maximum(lower, servo_lower);upper = np.minimum(upper, servo_upper)
                balls += servo_balls
                normals = np.vstack((A, servo_A));bounds = np.r_[table_lower, servo_b]
            else:
                normals, bounds = A, table_lower
            if stage < 2:
                lower = np.maximum(lower, motion_lower);upper = np.minimum(upper, motion_upper)
                balls += reference_balls
            if stage == 0 and acceleration_enabled:
                lower = np.maximum(lower, acceleration_lower);upper = np.minimum(upper, acceleration_upper)
            velocity, accepted = project_constraints(preferred, lower, upper, normals, bounds, balls)
            if accepted:break
        if not accepted:
            # A rare last attempt distinguishes slow alternating convergence
            # from an infeasible joint-position/table intersection.
            constraints = [] if not len(A) else [dict(type='ineq', fun=lambda v:A@v-table_lower, jac=lambda v:A)]
            solution = minimize(lambda v:.5*np.sum((v-preferred)**2),
                np.clip(velocity, hard_lower, hard_upper),jac=lambda v:v-preferred,
                bounds=list(zip(hard_lower, hard_upper)),constraints=constraints,
                method='SLSQP',options=dict(ftol=1e-12,maxiter=100))
            velocity = solution.x
            accepted = bool(np.all(np.isfinite(velocity)) and np.all(A@velocity >= table_lower-1e-6)
                and np.all(velocity >= hard_lower-1e-6) and np.all(velocity <= hard_upper+1e-6))
        if not accepted:
            self.infeasible_steps += 1
            raise RuntimeError('Continuous execution reference: joint-position/table constraints infeasible; physics step rejected')

        target = requested.copy();target[:7] = q+inverse*velocity
        # Remove numerical boundary noise before actuator clipping; no filter or
        # sequential safety projection is allowed after this final target.
        target[:7] = np.clip(target[:7], position_lower, position_upper)
        actual_servo = gain*(target[:7]-q)
        self.last_table_residual = max(0., float(np.max(table_lower-A@actual_servo, initial=0.)))
        if self.last_table_residual > 2e-6:
            self.infeasible_steps += 1
            raise RuntimeError('Continuous execution table residual after target conversion; physics step rejected')
        new_velocity = (target[:7]-self.position)/dt
        self.last_acceleration_ratio = float(np.max(np.abs((new_velocity-self.velocity)/dt)/amax))
        self.max_acceleration_ratio = max(self.max_acceleration_ratio, self.last_acceleration_ratio)
        self.acceleration_relaxations += int(stage > 0 and acceleration_enabled)
        self.reference_speed_overrides += int(stage > 1)
        self.servo_speed_overrides += int(stage > 2)
        self.last_stage = stage
        self.last_reference_active = bool(np.max(np.abs(target[:7]-requested[:7])) > 1e-9)
        self.last_active = bool(len(A) and (np.any(A@preferred < table_lower-1e-6)
            or (self.last_reference_active and np.any(np.abs(A@actual_servo-table_lower)<2e-6))))
        self.last_velocity_active = bool(cartesian_feedback_active or np.any(servo_lower > -vmax+1e-9)
            or np.any(servo_upper < vmax-1e-9)
            or np.any(preferred < servo_lower-1e-6) or np.any(preferred > servo_upper+1e-6)
            or any(ball.residual(preferred)>1e-6 for ball in servo_balls))
        self.interventions += int(self.last_active)
        self.feedback_steps += int(feedback and self.last_active)
        self.residual_steps += int(self.last_table_residual > 1e-5)
        self.position = target[:7].copy();self.velocity = new_velocity
        return target

    def summary(self):
        return dict(super().summary(), execution_reference_version='continuous_coordinated_v1',
            reference_position=self.position.tolist(),reference_velocity=self.velocity.tolist(),
            acceleration_relaxation_steps=self.acceleration_relaxations,
            reference_speed_override_steps=self.reference_speed_overrides,
            servo_speed_override_steps=self.servo_speed_overrides,infeasible_steps=self.infeasible_steps,
            last_priority_stage=self.last_stage,last_reference_acceleration_ratio=self.last_acceleration_ratio,
            max_reference_acceleration_ratio=self.max_acceleration_ratio,
            last_reference_active=self.last_reference_active,last_velocity_active=self.last_velocity_active,
            last_table_residual=self.last_table_residual)
