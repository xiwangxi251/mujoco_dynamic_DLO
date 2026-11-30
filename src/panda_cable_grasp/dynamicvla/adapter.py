"""DynamicVLA task-space action adapter for the cable-grasp environment.

DynamicVLA's DOM checkpoint consumes two RGB streams plus a 6-D absolute
end-effector state and emits ``xyz + quaternion(wxyz) + gripper``.  The local
environment intentionally keeps its native actuator interface (seven joint
position targets plus one gripper command), so this module is the only place
where the model's task-space command is converted to robot controls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..env.environment import CableGraspEnv
from ..env.control import IKExecutionCommand, absolute_pose_twist, scaled_full6_profile, solve_bounded_full6
from ..env.kinematics import quat_error, rotation_to_quat


@dataclass(frozen=True)
class DynamicVLAAdapterConfig:
    """Safety and IK parameters independent of DynamicVLA's learned policy."""

    workspace_x: tuple[float, float] = (0.20, 0.91)
    workspace_y: tuple[float, float] = (-0.55, 0.55)
    workspace_z: tuple[float, float] = (0.005, 0.70)
    gripper_threshold: float = 0.0
    # ``None`` means use the selected robot's native actuator range.  Explicit
    # values remain available for reproducing older Panda experiments.
    gripper_open_ctrl: float | None = None
    gripper_close_ctrl: float | None = None


class DynamicVLATaskSpaceAdapter:
    """Convert absolute DynamicVLA pose commands into native environment actions.

    The adapter does not modify physics or bypass the environment's unified
    joint, Cartesian, acceleration, or gripper speed limits.  Workspace
    clipping is explicit and logged so out-of-distribution model outputs do not
    command unreachable poses or drive the arm below the table.
    """

    def __init__(
        self,
        env: CableGraspEnv,
        config: DynamicVLAAdapterConfig | None = None,
    ) -> None:
        self.env = env
        saved = getattr(getattr(env, 'config', None), 'control_pipeline_config', None)
        if (config is None and saved is not None
                and saved['layers']['strategy_input'] == 'dynamicvla_pose'):
            from ..env.control_pipeline import restore_adapter_config
            config = restore_adapter_config(DynamicVLAAdapterConfig, saved['layers']['adapter'])
        self.config = config or DynamicVLAAdapterConfig()
        env._control_input_adapter = "dynamicvla_pose"
        env._control_adapter_config = self.config
        self._gripper_open_ctrl = (
            env.gripper_open_ctrl
            if self.config.gripper_open_ctrl is None
            else float(self.config.gripper_open_ctrl)
        )
        self._gripper_close_ctrl = (
            env.gripper_closed_ctrl
            if self.config.gripper_close_ctrl is None
            else float(self.config.gripper_close_ctrl)
        )
        self.has_model_action = False
        self.last_raw_action = np.full(8, np.nan, dtype=float)
        self.last_pose_command = np.zeros(7, dtype=float)
        self.last_joint_action = env.ready_ctrl.copy()
        self.last_position_clipped = False
        self.last_quaternion_repaired = False
        self.reset()

    def reset(self) -> None:
        rotation = self.env.data.xmat[self.env.hand_id].reshape(3, 3)
        self.has_model_action = False
        self.ik_command: IKExecutionCommand | None = None
        self.last_raw_action[:] = np.nan
        self.last_pose_command[:3] = self.env.hand_position
        self.last_pose_command[3:] = rotation_to_quat(rotation)
        self.last_joint_action[:] = self.env.ready_ctrl
        self.last_position_clipped = False
        self.last_quaternion_repaired = False

    def set_model_action(self, action: np.ndarray) -> None:
        """Accept one official server-format action ``[xyz, quat_wxyz, grip]``."""

        value = np.asarray(action, dtype=float)
        if value.shape == (1, 8):
            value = value[0]
        if value.shape != (8,):
            raise ValueError(f"Expected DynamicVLA action shape (8,), got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError("DynamicVLA action contains non-finite values")

        self.last_raw_action[:] = value
        lower = np.array([
            self.config.workspace_x[0],
            self.config.workspace_y[0],
            self.config.workspace_z[0],
        ])
        upper = np.array([
            self.config.workspace_x[1],
            self.config.workspace_y[1],
            self.config.workspace_z[1],
        ])
        position = np.clip(value[:3], lower, upper)
        self.last_position_clipped = not np.allclose(
            position, value[:3], rtol=0.0, atol=1e-12
        )

        quaternion = value[3:7].copy()
        quaternion_norm = float(np.linalg.norm(quaternion))
        self.last_quaternion_repaired = quaternion_norm < 1e-8
        if self.last_quaternion_repaired:
            quaternion = self.last_pose_command[3:].copy()
        else:
            quaternion /= quaternion_norm
        # q and -q represent the same orientation.  Keeping the nearest sign
        # makes command logs continuous without changing the desired pose.
        if float(np.dot(quaternion, self.last_pose_command[3:])) < 0.0:
            quaternion *= -1.0

        self.last_pose_command[:3] = position
        self.last_pose_command[3:] = quaternion
        self._gripper_ctrl = (
            self._gripper_open_ctrl
            if value[-1] > self.config.gripper_threshold
            else self._gripper_close_ctrl
        )
        self.has_model_action = True

    def action(self) -> np.ndarray:
        """Return one 8-D actuator target; hold ready pose before first output."""

        self.ik_command = None
        env = self.env
        if not self.has_model_action or not env.policy_ready:
            self.last_joint_action[:] = env.ready_ctrl
            return self.last_joint_action.copy()

        rotation = env.data.xmat[env.hand_id].reshape(3, 3)
        profile = scaled_full6_profile(env.config.arm_velocity_limit_scale)
        linear_velocity, angular_velocity = absolute_pose_twist(
            self.last_pose_command[:3] - env.hand_position,
            quat_error(rotation_to_quat(rotation), self.last_pose_command[3:]),
            profile,
        )
        jac_pos, jac_rot = env._hand_jacobian()
        jacobian = np.vstack((jac_pos, jac_rot))[:, env.arm_dof_adr]
        limits = env.model.jnt_range[env.arm_joint_ids]
        actuator_limits = env.model.actuator_ctrlrange[env.arm_actuator_ids]
        lower = np.maximum(limits[:, 0], actuator_limits[:, 0])
        upper = np.minimum(limits[:, 1], actuator_limits[:, 1])
        dt = env.control_dt
        previous = env._last_applied_action[:7].copy()
        old_velocity = env._previous_arm_command_velocity.copy()
        speed = env._arm_velocity_limits
        enabled = env.config.arm_velocity_limits_enabled
        inputs = {}
        if enabled:
            acceleration = (env._arm_acceleration_limits
                            if env.config.arm_acceleration_limit_enabled else None)
            inputs = dict(previous_target=previous, previous_velocity=old_velocity,
                          acceleration_limits=acceleration, control_dt=dt)
        _, target, _ = solve_bounded_full6(
            jacobian, linear_velocity, angular_velocity, env.data.qpos[env.arm_qpos_adr],
            env.ready_qpos[:7], speed, lower, upper, profile,
            velocity_limits_enabled=enabled, **inputs,
        )
        if enabled:
            velocity = (target - previous) / dt
            self.ik_command = IKExecutionCommand(
                target.copy(), previous, old_velocity, velocity,
                jacobian @ velocity, dt,
            )
        self.last_joint_action[:7] = target
        self.last_joint_action[env.gripper_actuator_id] = self._gripper_ctrl
        return self.last_joint_action.copy()

    def diagnostics(self) -> dict:
        return {
            "has_model_action": self.has_model_action,
            "raw_action": self.last_raw_action.copy(),
            "pose_command": self.last_pose_command.copy(),
            "joint_action": self.last_joint_action.copy(),
            "position_clipped": self.last_position_clipped,
            "quaternion_repaired": self.last_quaternion_repaired,
        }


def make_dynamicvla_observation(
    env: CableGraspEnv,
    instruction: str | None,
    index: int,
    dt_scale: float = 1.0,
) -> dict:
    """Build one observation using the unmodified official client schema."""

    images = env.dynamicvla_camera_rgb()
    rotation = env.data.xmat[env.hand_id].reshape(3, 3)
    observation = {
        "dt_scale": float(max(1.0, dt_scale)),
        "index": int(index),
        "observation.state": {
            "end_effector": {
                "pos": env.hand_position[None, :].astype(np.float32),
                "quat": rotation_to_quat(rotation)[None, :].astype(np.float32),
            },
        },
        "observation.images.opst_cam": images["opst_cam"][None, ...],
        "observation.images.wrist_cam": images["wrist_cam"][None, ...],
    }
    if instruction is not None:
        observation["task"] = instruction
    return observation
