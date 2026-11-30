"""Bounded full-six-dimensional damped least squares."""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import lsq_linear, minimize


@dataclass(frozen=True)
class Full6ControlProfile:
    name: str = "enhanced7_continuous_v1"
    linear_gain: float = 6.0
    angular_gain: float = 10.0
    linear_velocity_limit: float = 0.90
    angular_velocity_limit: float = 4.0
    damping: float = 0.04
    ready_posture_gain: float = 0.8
    target_horizon: float = 0.11


ENHANCED7_CONTINUOUS_V1 = Full6ControlProfile()
DEFAULT_CONTROLLER_PROFILE = ENHANCED7_CONTINUOUS_V1.name
FULL6_CONTROLLER_PROFILES = (DEFAULT_CONTROLLER_PROFILE,)
CONTROLLER_PROFILES = FULL6_CONTROLLER_PROFILES
CONTROL_FRAME_SKIP = 20
CONTROL_DT = 0.04


@dataclass(frozen=True)
class IKExecutionCommand:
    """Command-space result carried from coordinated IK to the execution entry."""

    target: np.ndarray
    previous_target: np.ndarray
    previous_velocity: np.ndarray
    velocity: np.ndarray
    hand_velocity: np.ndarray
    control_dt: float


class IKSolveError(RuntimeError):
    """A known IK numerical/feasibility failure, with replayable inputs."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def scaled_full6_profile(scale=1.0):
    """Scale speed bounds while preserving gains, damping and target horizon."""
    if isinstance(scale, bool) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('arm_velocity_limit_scale must be finite and positive')
    return replace(ENHANCED7_CONTINUOUS_V1,
                   linear_velocity_limit=.90*scale,
                   angular_velocity_limit=4.0*scale)


def configure_profile(config, profile):
    if profile not in CONTROLLER_PROFILES:
        raise ValueError(f"unknown controller profile: {profile}")
    if config.robot not in {"nero", "panda"}:
        raise ValueError("Full6 controllers require a supported seven-joint robot")
    config.frame_skip = CONTROL_FRAME_SKIP
    # The serialized arm switch also governs profile reconfiguration.
    config.arm_acceleration_limit_enabled = (
        config.arm_velocity_limits_enabled and config.arm_acceleration_limit_enabled)
    config.hand_cartesian_velocity_limit_enabled = config.arm_velocity_limits_enabled
    config.hand_linear_velocity_limit = 0.90*config.arm_velocity_limit_scale
    config.hand_angular_velocity_limit = 4.0*config.arm_velocity_limit_scale
    config.controller_profile = profile
    return config


def limit_norm(value, maximum):
    value = np.asarray(value, dtype=float)
    return value * min(1.0, maximum / max(float(np.linalg.norm(value)), 1e-12))


def absolute_pose_twist(position_error, orientation_error, profile=ENHANCED7_CONTINUOUS_V1):
    return (limit_norm(profile.linear_gain * np.asarray(position_error), profile.linear_velocity_limit),
            limit_norm(profile.angular_gain * np.asarray(orientation_error), profile.angular_velocity_limit))


def delta_pose_twist(translation_delta, policy_dt, orientation_error, profile=ENHANCED7_CONTINUOUS_V1,
                     *, velocity_limits_enabled=True):
    if policy_dt <= 0:
        raise ValueError("policy_dt must be positive")
    linear = np.asarray(translation_delta, dtype=float) / policy_dt
    angular = profile.angular_gain * np.asarray(orientation_error, dtype=float)
    if velocity_limits_enabled:
        linear = limit_norm(linear, profile.linear_velocity_limit)
        angular = limit_norm(angular, profile.angular_velocity_limit)
    return linear, angular


def solve_bounded_full6(jacobian, linear_velocity, angular_velocity, q_current,
                       ready_q, joint_velocity_limits, joint_lower, joint_upper,
                       profile=ENHANCED7_CONTINUOUS_V1, *, velocity_limits_enabled=True,
                       previous_target=None, previous_velocity=None,
                       acceleration_limits=None, control_dt=None,
                       acceleration_constraint_mode="hard", acceleration_soft_weight=1.0,
                       diagnostics=None):
    """Minimize ||Jv-twist||² + damping²||v-ready_bias||² under joint bounds.

    Both translation and rotation participate in the same six-dimensional task.
    Position bounds constrain q_actual + 0.11*v inside the solve, rather than
    dropping components after an unconstrained solution hits a joint limit.
    """
    j = np.asarray(jacobian, dtype=float)
    q = np.asarray(q_current, dtype=float)
    limits = np.asarray(joint_velocity_limits, dtype=float)
    lo, hi = np.asarray(joint_lower, dtype=float), np.asarray(joint_upper, dtype=float)
    twist = np.r_[linear_velocity, angular_velocity].astype(float)
    if velocity_limits_enabled:
        twist = np.r_[limit_norm(linear_velocity, profile.linear_velocity_limit),
                      limit_norm(angular_velocity, profile.angular_velocity_limit)]
    if j.shape != (6, 7) or any(a.shape != (7,) for a in (q, limits, lo, hi, np.asarray(ready_q))):
        raise ValueError("Expected a 6x7 Jacobian and seven joint values")
    if not all(np.all(np.isfinite(a)) for a in (j, q, limits, lo, hi, twist, ready_q)):
        raise ValueError("Full6 inputs must be finite")
    if np.any(limits <= 0) or np.any(lo >= hi):
        raise ValueError("Invalid joint bounds")
    command_inputs = (previous_target, previous_velocity, control_dt)
    if acceleration_limits is not None or any(value is not None for value in command_inputs):
        if not all(value is not None for value in command_inputs) or not velocity_limits_enabled:
            raise ValueError("Coordinated Full6 requires command history, control period and velocity limits")
        return _solve_acceleration_bounded_full6(
            j, twist, q, ready_q, limits, lo, hi, profile,
            previous_target, previous_velocity, acceleration_limits, control_dt,
            acceleration_constraint_mode, acceleration_soft_weight, diagnostics)
    lower, upper = (lo-q) / profile.target_horizon, (hi-q) / profile.target_horizon
    if velocity_limits_enabled:
        lower, upper = np.maximum(-limits, lower), np.minimum(limits, upper)
    if np.any(lower > upper):
        raise RuntimeError("Joint position/velocity bounds infeasible at actual state")
    bias = (np.eye(7)-np.linalg.pinv(j, rcond=1e-5) @ j) @ (
        profile.ready_posture_gain * (np.asarray(ready_q)-q))
    a = np.vstack((j, profile.damping*np.eye(7)))
    b = np.r_[twist, profile.damping*bias]
    # Eliminate equality bounds so the least-squares API also handles a joint
    # exactly one horizon of travel outside a soft MuJoCo joint range.
    fixed = lower == upper
    velocity = lower.copy()
    free = ~fixed
    if np.any(free):
        solution = lsq_linear(a[:, free], b-a[:, fixed] @ velocity[fixed],
                              bounds=(lower[free], upper[free]),
                              method="bvls", tol=1e-10, max_iter=100)
        if not solution.success or not np.all(np.isfinite(solution.x)):
            raise RuntimeError(f"Bounded Full6 DLS failed: {solution.message}")
        velocity[free] = solution.x
    target = np.clip(q + profile.target_horizon*velocity, lo, hi)
    return velocity, target, 1.0


def _solve_acceleration_bounded_full6(j, twist, q, ready_q, limits, lo, hi, profile,
                                     previous_target, previous_velocity,
                                     acceleration_limits, control_dt,
                                     constraint_mode="hard", soft_weight=1.0, diagnostics=None):
    """Optimize the target velocity that the common execution limiter uses.

    The servo target horizon and the policy period are different quantities.
    v_cmd = (q_target - previous_target)/dt is acceleration constrained, whereas
    J @ (q_target - q_actual)/horizon predicts the task-space servo response.
    Solving for the former while evaluating the latter avoids distorting an
    already solved pose by interpolating joint commands afterwards.
    """
    previous = np.asarray(previous_target, dtype=float)
    old_velocity = np.asarray(previous_velocity, dtype=float)
    acceleration = None if acceleration_limits is None else np.asarray(acceleration_limits, dtype=float)
    dt = float(control_dt)
    history = (previous, old_velocity) if acceleration is None else (previous, old_velocity, acceleration)
    if (any(value.shape != (7,) or not np.isfinite(value).all() for value in history)
            or not np.isfinite(dt) or dt <= 0
            or acceleration is not None and np.any(acceleration <= 0)):
        raise ValueError("Invalid Full6 command history, acceleration limits or period")
    if constraint_mode not in {"hard", "soft"}:
        raise ValueError("Unknown IK acceleration constraint mode")
    if constraint_mode == "soft":
        if acceleration is None:
            raise ValueError("Soft acceleration mode requires acceleration limits")
        return _solve_soft_acceleration_full6(
            j, twist, q, ready_q, limits, lo, hi, profile,
            previous, old_velocity, acceleration, dt, soft_weight, diagnostics)
    horizon = profile.target_horizon
    offset = previous-q
    lower = np.maximum(-limits, (lo-previous)/dt)
    upper = np.minimum(limits, (hi-previous)/dt)
    # Reserve stopping distance before a hard position bound. A target exactly
    # on the bound with outward velocity would make the next acceleration box
    # infeasible even if this step's target was inside the range.
    def stopping_speed(distance):
        # Exact discrete stopping distance dt*sum(max(v-k*a*dt, 0)).
        # A continuous v^2/(2*a) approximation underestimates the last step.
        distance = np.maximum(distance, 0.)
        steps = np.maximum(1., np.ceil((np.sqrt(
            1+8*distance/(acceleration*dt*dt))-1)/2))
        return (distance/dt+acceleration*dt*steps*(steps-1)/2)/steps
    if acceleration is not None:
        lower = np.maximum.reduce((lower, old_velocity - acceleration*dt, -stopping_speed(previous-lo)))
        upper = np.minimum.reduce((upper, old_velocity + acceleration*dt, stopping_speed(hi-previous)))
    if np.any(lower > upper+1e-9):
        raise RuntimeError("Acceleration-aware Full6 command/position bounds infeasible")
    lower = np.minimum(lower, upper)
    bias = (np.eye(7)-np.linalg.pinv(j, rcond=1e-5) @ j) @ (
        profile.ready_posture_gain*(np.asarray(ready_q)-q))
    # Divide the physical objective by (dt/horizon)^2 for numerical conditioning.
    a = np.vstack((j, profile.damping*np.eye(7)))
    b = np.r_[(horizon*twist-j@offset)/dt,
              profile.damping*(horizon*bias-offset)/dt]
    fixed = upper-lower <= 1e-12
    free = ~fixed
    command = lower.copy()
    if np.any(free):
        af = a[:, free]
        bf = b-a[:, fixed]@command[fixed]
        solution = lsq_linear(af, bf, bounds=(lower[free], upper[free]),
                              method="bvls", tol=1e-10, max_iter=100)
        if not solution.success or not np.all(np.isfinite(solution.x)):
            raise RuntimeError(f"Acceleration-aware Full6 DLS failed: {solution.message}")
        command[free] = solution.x
        # These are the same norm bounds used downstream, applied to command
        # velocity, not to the task-space velocity evaluated over the horizon.
        cartesian = ((j[:3], profile.linear_velocity_limit),
                     (j[3:], profile.angular_velocity_limit))
        if any(np.linalg.norm(matrix@command) > bound+1e-10 for matrix, bound in cartesian):
            constraints = []
            for matrix, bound in cartesian:
                mf, shift = matrix[:, free], matrix[:, fixed]@command[fixed]
                constraints.append(dict(type="ineq",
                    fun=lambda v, m=mf, s=shift, c=bound: c*c-np.sum((m@v+s)**2),
                    jac=lambda v, m=mf, s=shift: -2*(m@v+s)@m))
            result = minimize(lambda v: .5*np.sum((af@v-bf)**2), solution.x,
                              jac=lambda v: af.T@(af@v-bf),
                              bounds=list(zip(lower[free], upper[free])),
                              constraints=constraints, method="SLSQP",
                              options=dict(ftol=1e-10, maxiter=100))
            command[free] = result.x
            if (not np.all(np.isfinite(command)) or any(
                    np.linalg.norm(matrix@command) > bound+1e-8
                    for matrix, bound in cartesian)):
                raise RuntimeError(f"Full6 Cartesian/acceleration bounds infeasible: {result.message}")
    target = previous+dt*command
    velocity = (target-q)/horizon
    return velocity, target, 1.0


def _solve_soft_acceleration_full6(j, twist, q, ready_q, limits, lo, hi, profile,
                                  previous, old_velocity, acceleration, dt, weight,
                                  diagnostics=None):
    """Penalize normalized command-acceleration excess inside the IK solve.

    Position, joint speed and Cartesian speed remain hard. Acceleration-derived
    stopping-speed bounds belong only to hard mode: keeping them here would
    silently retain a hard acceleration assumption near joint limits.
    """
    if isinstance(weight, bool) or not np.isfinite(weight) or weight <= 0:
        raise ValueError("IK acceleration soft weight must be finite and positive")
    lower = np.maximum(-limits, (lo-previous)/dt)
    upper = np.minimum(limits, (hi-previous)/dt)

    audit = diagnostics if diagnostics is not None else {}
    audit.clear()
    audit.update(status="solving", attempts=[])

    def failure(message):
        # Only populate the large replay payload on an unrecoverable failure.
        audit.update(status="failed", inputs=dict(
            jacobian=j.tolist(), twist=twist.tolist(), q_current=q.tolist(),
            ready_q=np.asarray(ready_q).tolist(), joint_velocity_limits=limits.tolist(),
            joint_lower=lo.tolist(), joint_upper=hi.tolist(),
            previous_target=previous.tolist(), previous_velocity=old_velocity.tolist(),
            acceleration_limits=acceleration.tolist(), control_dt=dt,
            soft_weight=weight, profile=vars(profile).copy()))
        raise IKSolveError(message, audit)

    if np.any(lower > upper):
        failure("Soft acceleration Full6 joint position/velocity bounds infeasible")
    horizon = profile.target_horizon
    offset = previous-q
    bias = (np.eye(7)-np.linalg.pinv(j, rcond=1e-5) @ j) @ (
        profile.ready_posture_gain*(np.asarray(ready_q)-q))
    allowed_change = acceleration*dt
    matrices = (j[:3]/profile.linear_velocity_limit,
                j[3:]/profile.angular_velocity_limit)

    def objective(command):
        servo_velocity = (offset+dt*command)/horizon
        residual = j@servo_velocity-twist
        posture = servo_velocity-bias
        normalized_change = (command-old_velocity)/allowed_change
        excess = np.maximum(np.abs(normalized_change)-1., 0.)
        cost = .5*(residual@residual + profile.damping**2*(posture@posture)
                   + weight*(excess@excess))
        gradient = (dt/horizon)*(j.T@residual + profile.damping**2*posture)
        gradient += weight*excess*np.sign(normalized_change)/allowed_change
        return cost, gradient

    command = np.clip(old_velocity, lower, upper)
    if np.all(lower <= 0.) and np.all(upper >= 0.):
        # Scaling toward zero preserves this box and gives a speed-feasible start.
        scale = min(1., *(1./max(float(np.linalg.norm(m@command)), 1e-12)
                          for m in matrices))
        command *= scale
    fixed = upper-lower <= 1e-12
    command[fixed] = lower[fixed]
    free = ~fixed

    def checked(value):
        if (value.shape != (7,) or not np.all(np.isfinite(value))
                or np.any(value < lower-1e-8) or np.any(value > upper+1e-8)):
            return None
        value = np.clip(value, lower, upper)
        if any(np.linalg.norm(m@value) > 1.+1e-8 for m in matrices):
            return None
        return value

    initial = checked(command)
    initial_cost = objective(initial)[0] if initial is not None else np.inf
    if np.any(free):
        def unpack(value):
            full = command.copy()
            full[free] = value
            return full

        def free_objective(value):
            cost, gradient = objective(unpack(value))
            return cost, gradient[free]

        constraints = []
        for matrix in matrices:
            mf, shift = matrix[:, free], matrix[:, fixed]@command[fixed]
            constraints.append(dict(type="ineq",
                fun=lambda v, m=mf, s=shift: 1.-np.sum((m@v+s)**2),
                jac=lambda v, m=mf, s=shift: -2*(m@v+s)@m))
        selected = None
        # Retry the SAME constrained objective from a different deterministic
        # start. No bounds are removed or relaxed on the recovery path.
        starts = (command.copy(), np.clip(np.zeros(7), lower, upper))
        for index, start in enumerate(starts):
            try:
                result = minimize(free_objective, start[free], jac=True,
                    bounds=list(zip(lower[free], upper[free])), constraints=constraints,
                    method="SLSQP", options=dict(ftol=1e-10, maxiter=100 if index == 0 else 200))
                value = np.asarray(result.x, dtype=float)
                candidate = checked(unpack(value)) if value.shape == (int(free.sum()),) else None
                cost = objective(candidate)[0] if candidate is not None else np.inf
                # A non-success status may still contain a usable iterate.
                # Reject an unfinished iterate worse than the verified start.
                accepted = candidate is not None and np.isfinite(cost) and (
                    result.success or initial is None
                    or cost <= initial_cost+1e-10*max(1., abs(initial_cost)))
                audit['attempts'].append(dict(success=bool(result.success),
                    message=str(result.message), hard_feasible=candidate is not None,
                    accepted=bool(accepted), candidate=[float(v) if np.isfinite(v) else None
                        for v in value.ravel()]))
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                accepted = False
                audit['attempts'].append(dict(success=False, message=str(error),
                    hard_feasible=False, accepted=False))
            if accepted:
                selected = candidate
                audit['status'] = ('converged' if index == 0 and result.success else
                                   'accepted_feasible_iterate' if index == 0 else 'retry_recovered')
                break
        if selected is None:
            # The checked initial point is itself a constrained feasible backup
            # command, not an unchecked reuse of the previous joint target.
            if initial is None or not np.isfinite(initial_cost):
                failure("Soft acceleration Full6 has no verified feasible command")
            selected = initial
            audit['status'] = 'verified_start_fallback'
        command = selected
    else:
        command = checked(command)
        if command is None:
            failure("Soft acceleration Full6 fixed solution violates hard bounds")
        audit['status'] = 'converged'
    target = previous+dt*command
    return (target-q)/horizon, target, 1.0


def compose_bounded_pd_gravity(requested_pd, gravity_feedforward, preexisting_applied, force_range):
    low, high = np.asarray(force_range).T
    pd = np.clip(requested_pd, low, high)
    external = np.asarray(preexisting_applied)
    total = np.clip(pd + external + gravity_feedforward, low, high)
    return pd, total, total-pd-external


def add_controller_arguments(parser):
    import argparse
    from .control_pipeline import CONTROL_PIPELINES
    parser.add_argument('--control-pipeline', choices=CONTROL_PIPELINES, default=None,
                        help='complete strategy-to-actuator pipeline (new default: enhanced7_continuous_v1)')
    from pathlib import Path
    parser.add_argument('--control-pipeline-config', type=Path, default=None,
                        help='restore a saved complete pipeline JSON or training manifest')
    parser.add_argument("--controller-profile", choices=CONTROLLER_PROFILES,
                        default=DEFAULT_CONTROLLER_PROFILE)
    parser.add_argument("--table-execution-guard", action=argparse.BooleanOptionalAction, default=None,
                        help="enable 500 Hz near-table command projection (enhanced7)")
