"""Actual-state 5D pose control with either weighted or lower-priority yaw."""
import numpy as np
from scipy.optimize import lsq_linear, minimize
from .control import ENHANCED6_BOUNDED_DLS_V1, limit_norm


def pose_tasks(jacobian, position_error, actual_rotation, desired_rotation,
               approach_local, closing_local, profile=ENHANCED6_BOUNDED_DLS_V1):
    """XYZ + two tilt components are independent of the desired tangent yaw.

    The remaining component is rotation about the desired approach axis. For
    the calibrated downward grasp this is the world vertical, not a joint axis.
    """
    actual = np.asarray(actual_rotation, float)
    desired = np.asarray(desired_rotation, float)
    axis = desired @ approach_local
    axis = axis / np.linalg.norm(axis)
    seed = np.eye(3)[np.argmin(np.abs(axis))]
    first = np.cross(axis, seed); first /= np.linalg.norm(first)
    basis = np.column_stack((first, np.cross(axis, first)))
    current_axis = actual @ approach_local
    current_axis = current_axis / np.linalg.norm(current_axis)
    cross = np.cross(current_axis, axis); length = np.linalg.norm(cross)
    tilt_angle = float(np.arctan2(length, np.clip(current_axis @ axis, -1., 1.)))
    tilt_direction = cross / length if length > 1e-10 else first
    tilt = limit_norm(profile.angular_gain * tilt_angle * tilt_direction,
                      profile.angular_velocity_limit)
    current_closing = basis.T @ (actual @ closing_local)
    desired_closing = basis.T @ (desired @ closing_local)
    if min(np.linalg.norm(current_closing), np.linalg.norm(desired_closing)) < 1e-8:
        yaw_error = 0.
    else:
        delta = np.arctan2(desired_closing[1], desired_closing[0]) - np.arctan2(current_closing[1], current_closing[0])
        yaw_error = float((delta + np.pi / 2.) % np.pi - np.pi / 2.)
    # Reserve the original angular request budget for tilt first. Yaw cannot
    # reduce the primary tilt request merely through a shared norm clip.
    yaw_budget = np.sqrt(max(0., profile.angular_velocity_limit**2 - float(tilt @ tilt)))
    yaw_request = float(np.clip(profile.angular_gain * yaw_error, -yaw_budget, yaw_budget))
    jacobian = np.asarray(jacobian, float)
    primary = np.vstack((jacobian[:3], basis.T @ jacobian[3:]))
    primary_request = np.r_[limit_norm(profile.linear_gain * np.asarray(position_error),
                                       profile.linear_velocity_limit), basis.T @ tilt]
    return primary, primary_request, axis @ jacobian[3:], yaw_request, dict(
        tilt_error_deg=float(np.degrees(tilt_angle)), yaw_error_deg=float(np.degrees(yaw_error)))


def bounded_ls(a, b, lower, upper):
    fixed = lower == upper; free = ~fixed; velocity = lower.copy()
    if np.any(free):
        result = lsq_linear(a[:, free], b - a[:, fixed] @ velocity[fixed],
                            bounds=(lower[free], upper[free]), method='bvls', tol=1e-10, max_iter=100)
        if not result.success or not np.all(np.isfinite(result.x)):
            raise RuntimeError('Bounded pose/yaw least squares failed: ' + result.message)
        velocity[free] = result.x
    return velocity


def solve_pose_yaw(primary, primary_request, yaw_row, yaw_request, q, ready,
                  joint_limits, lower, upper, mode, yaw_weight=.1,
                  profile=ENHANCED6_BOUNDED_DLS_V1):
    """Same actual-state tasks/bounds; change only the yaw optimization rule.

    weighted: residual scale .1 means squared yaw cost .01.
    pose5_priority: secondary changes lie in null(primary), and satisfy the
    original joint bounds. This preserves the achieved first-stage 5D twist,
    not an assertion of zero physical tracking error after downstream guards.
    """
    if mode not in ('weighted', 'pose5_priority'):
        raise ValueError('Unknown yaw control mode')
    if isinstance(yaw_weight, bool) or not np.isfinite(yaw_weight) or not 0 < yaw_weight <= 1:
        raise ValueError('yaw_weight must be finite in (0,1]')
    primary = np.asarray(primary, float); primary_request = np.asarray(primary_request, float)
    yaw_row = np.asarray(yaw_row, float); q = np.asarray(q, float)
    ready = np.asarray(ready, float); joint_limits = np.asarray(joint_limits, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if primary.shape != (5, 7) or primary_request.shape != (5,) or yaw_row.shape != (7,):
        raise ValueError('Expected 5x7 primary task and one 7D yaw row')
    if not all(np.all(np.isfinite(v)) for v in (primary, primary_request, yaw_row, yaw_request, q, ready, joint_limits, lower, upper)):
        raise ValueError('Pose/yaw inputs must be finite')
    lo = np.maximum(-joint_limits, (lower - q) / profile.target_horizon)
    hi = np.minimum(joint_limits, (upper - q) / profile.target_horizon)
    if np.any(lo > hi):
        raise RuntimeError('Pose/yaw joint bounds infeasible at actual state')
    projector = np.eye(7) - np.linalg.pinv(primary, rcond=1e-5) @ primary
    bias = projector @ (profile.ready_posture_gain * (ready - q))
    regularizer = profile.damping * np.eye(7)
    baseline = bounded_ls(np.vstack((primary, regularizer)),
                          np.r_[primary_request, profile.damping * bias], lo, hi)
    secondary_status = 'weighted'
    if mode == 'weighted':
        velocity = bounded_ls(np.vstack((primary, yaw_weight * yaw_row, regularizer)),
                              np.r_[primary_request, yaw_weight * yaw_request, profile.damping * bias], lo, hi)
    else:
        # SVD only constructs the allowed motion subspace; no virtual robot or
        # frozen joint state is used. The feasible secondary starting point is 0.
        _, singular, vh = np.linalg.svd(primary, full_matrices=True)
        rank = int(np.count_nonzero(singular > max(primary.shape) * np.finfo(float).eps * singular.max(initial=0.)))
        null = vh[rank:].T
        a = np.vstack((yaw_row @ null, profile.damping * null))
        b = np.r_[yaw_request - yaw_row @ baseline, profile.damping * (bias - baseline)]
        z = np.linalg.lstsq(a, b, rcond=None)[0]
        candidate = baseline + null @ z
        secondary_status = 'unconstrained_feasible'
        if np.any(candidate < lo - 1e-10) or np.any(candidate > hi + 1e-10):
            def objective(z):
                residual = a @ z - b
                return .5 * float(residual @ residual)
            def gradient(z): return a.T @ (a @ z - b)
            constraints = dict(type='ineq', fun=lambda z: np.r_[baseline + null @ z - lo, hi - baseline - null @ z],
                               jac=lambda z: np.vstack((null, -null)))
            result = minimize(objective, np.zeros(null.shape[1]), jac=gradient, constraints=constraints,
                              method='SLSQP', options=dict(ftol=1e-11, maxiter=100))
            candidate = baseline + null @ result.x
            if result.success and np.all(np.isfinite(candidate)) and np.all(candidate >= lo - 1e-9) and np.all(candidate <= hi + 1e-9):
                secondary_status = 'bounded_feasible'
            else:
                # Preserve primary control on a diagnosed secondary numerical
                # failure; never relax the priority or joint limits to continue.
                candidate = baseline.copy(); secondary_status = 'primary_only_secondary_solver_failure'
        velocity = np.clip(candidate, lo, hi)
    difference = primary @ (velocity - baseline)
    if mode == 'pose5_priority' and np.max(np.abs(difference), initial=0.) > 1e-8:
        raise RuntimeError('Secondary yaw changed the achieved primary 5D task')
    target = np.clip(q + profile.target_horizon * velocity, lower, upper)
    diagnostics = dict(mode=mode, yaw_weight=yaw_weight, secondary_status=secondary_status,
                       primary_only_velocity=baseline.tolist(), final_velocity=velocity.tolist(),
                       primary_achieved=(primary @ velocity).tolist(), primary_reference=(primary @ baseline).tolist(),
                       primary_delta_max=float(np.max(np.abs(difference), initial=0.)),
                       yaw_requested=float(yaw_request), yaw_achieved=float(yaw_row @ velocity))
    return velocity, target, diagnostics
