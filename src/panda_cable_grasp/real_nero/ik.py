"""Offline NERO kinematics. This module never opens a robot connection."""
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .config import load_config

_SDK_IN_LINK7 = np.diag([-1., -1., 1.])


class KinematicsError(ValueError):
    pass


class NeroKinematics:
    def __init__(self, cfg=None, tcp_offset=None):
        self.cfg = cfg or load_config()
        self.offset = np.asarray(tcp_offset if tcp_offset is not None else self.cfg.tcp_offset_m_rad, dtype=float)
        if self.offset.shape != (6,) or not np.isfinite(self.offset).all():
            raise KinematicsError('invalid TCP offset')
        path = Path(__file__).resolve().parents[3] / 'assets/mujoco/nero/nero.xml'
        self.model = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(self.model)
        self.joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f'joint{i}') for i in range(1, 8)]
        self.qpos = self.model.jnt_qposadr[self.joints]
        self.dofs = self.model.jnt_dofadr[self.joints]
        self.body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'link7')
        if min(self.joints) < 0 or self.body < 0:
            raise KinematicsError('NERO model joint or link missing')
        self.lower = np.maximum(np.asarray(self.cfg.joint_min_rad), self.model.jnt_range[self.joints, 0]) + self.cfg.joint_margin_rad
        self.upper = np.minimum(np.asarray(self.cfg.joint_max_rad), self.model.jnt_range[self.joints, 1]) - self.cfg.joint_margin_rad

    def fk(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise KinematicsError('invalid joint vector')
        self.data.qpos[self.qpos] = q
        mujoco.mj_forward(self.model, self.data)
        link_rotation = self.data.xmat[self.body].reshape(3, 3).copy()
        sdk_rotation = link_rotation @ _SDK_IN_LINK7
        point = self.data.xpos[self.body].copy() + sdk_rotation @ self.offset[:3]
        rotation = sdk_rotation @ Rotation.from_euler('xyz', self.offset[3:]).as_matrix()
        return point, rotation

    def solve(self, q_init, target_tcp_xyz, yaw_rad, *, trace_fn=None, max_seeds=None, max_iterations=500):
        q_init = np.asarray(q_init, dtype=float)
        target = np.asarray(target_tcp_xyz, dtype=float)
        if q_init.shape != (7,) or target.shape != (3,) or not np.isfinite(q_init).all() or not np.isfinite(target).all() or not np.isfinite(yaw_rad):
            raise KinematicsError('invalid IK input')
        if np.any(q_init < self.lower) or np.any(q_init > self.upper):
            raise KinematicsError('initial joint vector outside safe limits')
        if np.any(target < self.cfg.workspace_min_m) or np.any(target > self.cfg.workspace_max_m) or target[2] < self.cfg.table_min_z_m:
            raise KinematicsError('target outside workspace or below table clearance')
        # In SDK frame, -X points down to fingertips and local Z is the finger-opening axis.
        x = np.array([0., 0., 1.])
        z = np.array([np.cos(yaw_rad), np.sin(yaw_rad), 0.])
        y = np.cross(z, x)
        desired = np.column_stack((x, y, z))
        ang = float(np.arctan2(target[1], target[0]))
        j1a = float(np.clip(ang, self.lower[0] + .05, self.upper[0] - .05))
        j1b = float(np.clip(ang - np.pi, self.lower[0] + .05, self.upper[0] - .05))
        seeds = [
            q_init.copy(),
            np.clip(np.array([-1.23, 0.95, 0.78, 1.50, -0.65, 0.08, 1.03]), self.lower + .02, self.upper - .02),
            np.clip(np.array([-1.23, 0.95, 0.78, 1.50, -0.65, 0.08, -1.00]), self.lower + .02, self.upper - .02),
            np.clip(np.array([-0.17, 0.74, 0.73, 1.91, -0.15, 0.47, 0.70]), self.lower + .02, self.upper - .02),
            np.clip(np.array([-0.17, 0.74, 0.73, 1.91, -0.15, 0.47, -0.70]), self.lower + .02, self.upper - .02),
            np.clip(np.array([0.40, 0.75, -1.00, 1.85, 0.40, -0.15, 0.0]), self.lower + .02, self.upper - .02),
            np.clip(np.array([-0.75, 0.85, 0.0, 1.45, 0.0, 0.15, 0.0]), self.lower + .02, self.upper - .02),
            np.clip(np.array([-0.75, 0.85, 0.0, 1.45, 1.57, 0.15, 0.0]), self.lower + .02, self.upper - .02),
            np.clip(np.array([-0.75, 0.85, 0.0, 1.45, -1.57, 0.15, 0.0]), self.lower + .02, self.upper - .02),
            # Extended-elbow seeds for outer vertical-down reach (r = 0.43..0.52 m)
            np.clip(np.array([j1a, 1.20, 0.80, 0.70, 2.00, 0.50, 0.0]), self.lower + .02, self.upper - .02),
            np.clip(np.array([j1a, 1.38, 1.00, 0.25, 2.00, 0.40, 0.0]), self.lower + .02, self.upper - .02),
            np.clip(np.array([j1b, -1.20, -0.80, 0.70, 2.00, 0.50, 0.0]), self.lower + .02, self.upper - .02),
            np.clip(np.array([j1b, -1.38, -1.00, 0.25, -2.00, 0.50, 0.0]), self.lower + .02, self.upper - .02),
        ]
        best = None
        fallback = None
        fallback_score = float('inf')
        if max_seeds is not None:
            if type(max_seeds) is not int or max_seeds < 1: raise KinematicsError('invalid seed budget')
            seeds=seeds[:max_seeds]
        if type(max_iterations) is not int or not 1<=max_iterations<=500: raise KinematicsError('invalid iteration budget')
        for seed_index, seed in enumerate(seeds):
            q = seed.copy()
            for iteration in range(max_iterations):
                p, r = self.fk(q)
                poserr = target - p
                roterr = Rotation.from_matrix(desired @ r.T).as_rotvec()
                pos_norm = float(np.linalg.norm(poserr))
                rot_norm = float(np.linalg.norm(roterr))
                if trace_fn is not None:
                    trace_fn({'seed_index': seed_index, 'iteration': iteration, 'q_rad': q.tolist(),
                              'tcp_xyz_m': p.tolist(), 'position_error_m': pos_norm,
                              'orientation_error_deg': float(np.rad2deg(rot_norm))})
                safe = (np.isfinite(p).all() and np.all(q >= self.lower) and np.all(q <= self.upper) and
                        np.all(p >= self.cfg.workspace_min_m) and np.all(p <= self.cfg.workspace_max_m) and
                        p[2] >= self.cfg.table_min_z_m)
                if safe and pos_norm <= .005 and rot_norm <= np.deg2rad(5.):
                    if seed_index == 0:
                        return {'q_rad': q.tolist(), 'position_error_m': pos_norm,
                                'orientation_error_deg': float(np.rad2deg(rot_norm)),
                                'tcp_xyz_m': p.tolist()}
                    score = pos_norm + .3 * rot_norm
                    if score < fallback_score:
                        fallback_score = score
                        fallback = {'q_rad': q.tolist(), 'position_error_m': pos_norm,
                                    'orientation_error_deg': float(np.rad2deg(rot_norm)),
                                    'tcp_xyz_m': p.tolist()}
                if safe and pos_norm < .0015 and rot_norm < np.deg2rad(1.5):
                    cand = {'q_rad': q.tolist(), 'position_error_m': pos_norm,
                            'orientation_error_deg': float(np.rad2deg(rot_norm)),
                            'tcp_xyz_m': p.tolist()}
                    if best is None or np.linalg.norm(q - q_init) < np.linalg.norm(np.asarray(best['q_rad']) - q_init):
                        best = cand
                    break
                jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
                mujoco.mj_jac(self.model, self.data, jp, jr, p, self.body)
                jac = np.vstack((jp[:, self.dofs], .3 * jr[:, self.dofs]))
                err = np.r_[poserr, .3 * roterr]
                inverse = jac.T @ np.linalg.solve(jac @ jac.T + .003**2 * np.eye(6), np.eye(6))
                preferred = np.clip(seed, self.lower + .03, self.upper - .03)
                step = inverse @ err + (np.eye(7) - inverse @ jac) @ (.02 * (preferred - q))
                n = np.linalg.norm(step)
                if n > .12: step *= .12 / n
                q = np.clip(q + step, self.lower, self.upper)
        if best is not None:
            return best
        if fallback is not None:
            return fallback
        raise KinematicsError('IK did not converge within 5 mm and 5 degrees')


def solve_topdown_ik(q_init, target_tcp_xyz, yaw_rad, tcp_offset=None):
    return NeroKinematics(tcp_offset=tcp_offset).solve(q_init, target_tcp_xyz, yaw_rad)


def plan_joint_trajectory(q_start, q_goal, dt=.02, max_vel=.15, max_accel=.20):
    start = np.asarray(q_start, dtype=float); goal = np.asarray(q_goal, dtype=float)
    if start.shape != (7,) or goal.shape != (7,) or not np.isfinite(start).all() or not np.isfinite(goal).all():
        raise KinematicsError('invalid trajectory endpoints')
    if not all(np.isfinite(x) and x > 0 for x in (dt, max_vel, max_accel)) or max_vel > 2.5 or max_accel > 6.0:
        raise KinematicsError('invalid trajectory limits')
    distance = np.max(np.abs(goal - start))
    # Cubic smoothstep: max |s'| = 1.5 and max |s''| = 6.
    duration = max(dt, 1.5 * distance / max_vel, np.sqrt(6.0 * distance / max_accel))
    steps = int(np.ceil(duration / dt)); duration = steps * dt
    u = np.arange(steps + 1, dtype=float) / steps
    blend = 3*u**2 - 2*u**3
    samples = start + blend[:, None] * (goal - start)
    # Floating-point cancellation can put an endpoint one ULP past a joint
    # bound even though both requested endpoints are inside it. Interpolation
    # must remain within the two exact endpoint values on every joint.
    samples = np.clip(samples, np.minimum(start, goal), np.maximum(start, goal))
    samples[0] = start
    samples[-1] = goal
    return samples
