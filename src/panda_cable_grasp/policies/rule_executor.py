"""Five-phase executor adapted from the z175_gentle timing experiment."""
import math

import numpy as np


class GraspExecutor:
    """The phase law from the existing z175_gentle rule evaluation."""

    def __init__(self, env):
        self.env = env
        self.phase = "TRACK"
        self.phase_elapsed = 0.0
        self.empty_shut_seconds = 0.0
        self.hold_confirm_seconds = 0.0
        self.slips = 0
        self.close_reason = None
        base = env.base_env
        self.dt = base.config.frame_skip * env.model.opt.timestep
        self.table = env.data.geom_xpos[base.table_geom_id, 2] + env.model.geom_size[base.table_geom_id, 2]
        self.open_aperture = 0.85 * base.finger_aperture

    def set_phase(self, phase):
        self.phase = phase
        self.phase_elapsed = 0.0

    def action(self, target, start_descent=False):
        env, base = self.env, self.env.base_env
        positions = env.data.xpos[base.cable_ids]
        tcp = env._grasp_center_position()
        rotation = env.data.xmat[base.hand_id].reshape(3, 3)
        offset = positions[target, :2] - tcp[:2]
        velocity = base.body_linear_velocity(base.cable_ids[target])[:2]
        scale = env.rl_config.translation_delta_scale
        yaw_scale = env.rl_config.yaw_delta_scale
        z = tcp[2] - self.table
        aperture = base.finger_aperture
        holding = bool(base.confirmed_grasp_body_ids())
        xy_error = np.linalg.norm(offset)
        closing = (rotation @ base.gripper_closing_axis_local)[:2]
        closing /= max(np.linalg.norm(closing), 1e-9)
        tangent = positions[min(target + 1, len(positions) - 1), :2] - positions[max(target - 1, 0), :2]
        tangent_norm = np.linalg.norm(tangent)
        tangent = tangent / tangent_norm if tangent_norm > 1e-9 else np.array([1.0, 0.0])
        angle_error = np.degrees(np.arccos(min(1.0, abs(closing[0] * tangent[1] - closing[1] * tangent[0]))))
        yaw_error = (math.atan2(tangent[1], tangent[0]) + math.pi - math.atan2(closing[1], closing[0])) % math.pi - math.pi / 2
        ik_ok = float(getattr(env, "_last_ik_linear_residual", 0.0)) < 0.15
        u_yaw, grip = 0.0, 1.0

        if self.phase == "TRACK":
            u_xy = (0.8 * offset + velocity * self.dt) / scale
            u_z = float(np.clip(0.8 * (0.11 - z) / scale, -0.7, 0.7))
            xy_limit = math.sqrt(max(0.0, 1.0 - u_z * u_z))
            command_norm = np.linalg.norm(u_xy)
            if command_norm > xy_limit:
                u_xy *= xy_limit / command_norm
            yaw_limit = 0.35 if xy_error < 0.05 and ik_ok else 0.0
            u_yaw = np.clip(0.55 * yaw_error / yaw_scale, -yaw_limit, yaw_limit)
            if start_descent:
                self.set_phase("DESCEND")
                self.close_reason = None

        elif self.phase == "DESCEND":
            u_xy = np.clip((0.90 * offset + velocity * self.dt) / scale, -1.0, 1.0)
            u_z = np.clip(0.95 * (0.008 - z) / scale, -1.0, 0.5)
            yaw_limit = 0.30 if ik_ok else 0.0
            u_yaw = np.clip(0.55 * yaw_error / yaw_scale, -yaw_limit, yaw_limit)
            if z <= 0.030 and xy_error <= 0.020 and angle_error <= 22.0:
                grip = -1.0
            self.phase_elapsed += self.dt
            if z <= 0.016 or self.phase_elapsed > 1.10 + 1e-9:
                self.close_reason = "reached_grasp_height" if z <= 0.016 else "descent_time_limit_forced_close"
                self.set_phase("CLOSE")
                self.empty_shut_seconds = self.hold_confirm_seconds = 0.0

        elif self.phase == "CLOSE":
            u_xy = np.clip((0.60 * offset + 0.9 * velocity * self.dt) / scale, -0.7, 0.7)
            u_z = np.clip(0.75 * (0.008 - z) / scale, -0.6, 0.3)
            grip = -1.0
            self.phase_elapsed += self.dt
            self.empty_shut_seconds = self.empty_shut_seconds + self.dt if aperture < 0.010 and not holding else 0.0
            if holding:
                self.hold_confirm_seconds += self.dt
                if self.hold_confirm_seconds > .10 + 1e-9:
                    self.set_phase("LIFT")
            else:
                self.hold_confirm_seconds = 0.0
                if self.empty_shut_seconds >= .08 - 1e-9 or self.phase_elapsed >= .90 - 1e-9:
                    self.set_phase("RECOVER")

        elif self.phase == "LIFT":
            u_xy = np.zeros(2)
            u_z = np.clip(0.85 * (0.175 - z) / scale, -0.4, 0.45)
            grip = -1.0
            self.phase_elapsed += self.dt
            if not holding and self.phase_elapsed >= .16 - 1e-9:
                self.slips += 1
                self.set_phase("RECOVER")

        elif self.phase == "RECOVER":
            u_xy = np.clip((0.60 * offset + 0.8 * velocity * self.dt) / scale, -0.6, 0.6) if z > 0.055 else np.zeros(2)
            u_z = np.clip(0.70 * (0.11 - z) / scale, -0.4, 1.0)
            if z >= 0.090 and aperture >= self.open_aperture:
                self.set_phase("TRACK")

        else:
            raise RuntimeError(f"Unexpected gripper phase {self.phase}")

        action = np.array([u_xy[0], u_xy[1], u_z, u_yaw, grip], dtype=np.float32)
        return np.clip(action, -1.0, 1.0)

