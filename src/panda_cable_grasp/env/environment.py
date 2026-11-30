"""环境端
"""

from __future__ import annotations
from .control import FULL6_CONTROLLER_PROFILES, DEFAULT_CONTROLLER_PROFILE

from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

from ..paths import PROJECT_ROOT, output_path
from ..runtime import configure_mujoco_runtime
from ..scenarios.registry import (
    BOUNDED_OU_PROFILE, CABLE_MOTION_VERSION, INTERNAL_BEND_REGULARITIES,
    DIRECTED_PROFILE, MotionRegularity, RIGID_MOTION_START_TIME,
)
from .control import (
    CONTROL_FRAME_SKIP,
    CONTROLLER_PROFILES, IKExecutionCommand, configure_profile, compose_bounded_pd_gravity,
)
from .contact_cache import cached_contact_reads
from .initial_shape_bank import InitialShapeBank, settled_shape, shape_physics_key
from .recovery import RecoveryLog, recovery_log
from . import bounded_random_walk, two_wave_drive

configure_mujoco_runtime()

import mujoco
import numpy as np


ROOT = PROJECT_ROOT
XML_PATH = ROOT / "assets" / "mujoco" / "panda_cable_grasp.xml"
PANDA_XML_PATH = ROOT / "assets" / "mujoco" / "panda.xml"
NERO_XML_PATH = ROOT / "assets" / "mujoco" / "nero" / "nero.xml"
MENAGERIE_ENV_VAR = "MUJOCO_MENAGERIE_PATH"
PUBLIC_SUCCESS_CONFIRMED_GRASP_VERSION = "confirmed_distance_grace_v4_no_aperture"
PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION = "cable_lift_height_fraction_v1"

DEFAULT_ARM_JOINT_VELOCITY_LIMITS = (
    2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61,
)
NERO_ARM_JOINT_VELOCITY_LIMITS = (
    math.pi, math.pi, math.pi,
    1.25 * math.pi, 1.25 * math.pi, 1.25 * math.pi, 1.25 * math.pi,
)
NERO_REFERENCE_KP = (211.98, 165.64, 69.44, 53.98, 54.95, 79.70, 58.74)
NERO_REFERENCE_KD = (15.15, 13.67, 5.07, 6.19, 3.77, 5.89, 4.25)

DEFAULT_DYNAMICVLA_WRIST_CAMERA_POS = (0.065, 0.0, 0.0)
DEFAULT_DYNAMICVLA_WRIST_CAMERA_QUAT = (
    0.0, 0.7071067812, 0.7071067812, 0.0,
)
NERO_DYNAMICVLA_WRIST_CAMERA_POS = (0.020, -0.100, 0.0)
NERO_DYNAMICVLA_WRIST_CAMERA_QUAT = (
    0.0, -0.7071067812, 0.0, 0.7071067812,
)


@dataclass(frozen=True)
class RobotSpec:
    """Names and geometric conventions shared by the control stack."""

    name: str
    xml_path: Path
    asset_dir: Path | None
    base_body_name: str
    base_offset: tuple[float, float, float]
    arm_joint_names: tuple[str, ...]
    hand_body_name: str
    left_finger_body_name: str
    right_finger_body_name: str
    finger_joint_names: tuple[str, str]
    gripper_actuator_name: str
    grasp_center_local: tuple[float, float, float]
    ready_arm_qpos: tuple[float, ...]
    ready_finger_qpos: tuple[float, float] | None
    gripper_open_ctrl: float
    gripper_closed_ctrl_threshold: float
    gripper_ctrl_to_aperture: float | None
    closing_axis_local: tuple[float, float, float]
    approach_axis_local: tuple[float, float, float]
    longitudinal_axis_local: tuple[float, float, float]
    lateral_axis_local: tuple[float, float, float]
    pad_geom_kind: str


ROBOT_SPECS = {
    "panda": RobotSpec(
        name="panda",
        xml_path=PANDA_XML_PATH,
        asset_dir=None,
        base_body_name="link0",
        base_offset=(0.0, 0.0, 0.0),
        arm_joint_names=tuple(f"joint{i}" for i in range(1, 8)),
        hand_body_name="hand",
        left_finger_body_name="left_finger",
        right_finger_body_name="right_finger",
        finger_joint_names=("finger_joint1", "finger_joint2"),
        gripper_actuator_name="actuator8",
        grasp_center_local=(0.0, 0.0, 0.1029),
        ready_arm_qpos=(0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853),
        ready_finger_qpos=None,
        gripper_open_ctrl=255.0,
        gripper_closed_ctrl_threshold=100.0,
        gripper_ctrl_to_aperture=None,
        closing_axis_local=(0.0, 1.0, 0.0),
        approach_axis_local=(0.0, 0.0, 1.0),
        longitudinal_axis_local=(0.0, 0.0, 1.0),
        lateral_axis_local=(1.0, 0.0, 0.0),
        pad_geom_kind="box",
    ),
    "nero": RobotSpec(
        name="nero",
        xml_path=NERO_XML_PATH,
        asset_dir=NERO_XML_PATH.parent / "assets",
        base_body_name="base_link",
        # The expert trajectories were collected with base_x=0.35. The NERO
        # XML has base_link at the world origin, so the default evaluation
        # environment must apply the same single 0.35 m task-frame offset.
        base_offset=(0.35, 0.0, 0.0),
        arm_joint_names=tuple(f"joint{i}" for i in range(1, 8)),
        hand_body_name="link7",
        left_finger_body_name="gripper_link1",
        right_finger_body_name="gripper_link2",
        finger_joint_names=("gripper_joint1", "gripper_joint2"),
        gripper_actuator_name="gripper",
        # Midpoint of the two NERO finger roots, expressed in link7.  The
        # official mesh extends symmetrically from this point in the two jaw
        # directions, so it is the correct point for TCP IK and contact tests.
        grasp_center_local=(0.1733, 0.0, -0.0235),
        # Calibrated to a reachable, non-singular pose: TCP at approximately
        # (0.55, 0, 0.25) in the task frame with the approach axis downward.
        ready_arm_qpos=(
            0.546612, -0.327276, 2.381604, 1.360838,
            0.217447, -0.193041, 1.539675,
        ),
        ready_finger_qpos=(0.05, -0.05),
        gripper_open_ctrl=0.05,
        gripper_closed_ctrl_threshold=0.005,
        # NERO's actuator command is the positive slide distance of one jaw;
        # the equality constraint moves the other jaw by the same amount.
        gripper_ctrl_to_aperture=2.0,
        closing_axis_local=(0.0, 0.0, 1.0),
        approach_axis_local=(1.0, 0.0, 0.0),
        longitudinal_axis_local=(1.0, 0.0, 0.0),
        lateral_axis_local=(0.0, 1.0, 0.0),
        pad_geom_kind="collision",
    ),
}


def robot_spec(name: str) -> RobotSpec:
    try:
        return ROBOT_SPECS[str(name).lower()]
    except KeyError as error:
        supported = ", ".join(sorted(ROBOT_SPECS))
        raise ValueError(f"unsupported robot {name!r}; choose one of {supported}") from error


def execution_robot_spec(config) -> RobotSpec:
    """Use the calibrated common task frame."""
    spec = robot_spec(config.robot)
    if spec.name == "panda":
        return replace(spec, base_offset=ROBOT_SPECS["nero"].base_offset,
                       # Offline FK calibration to NERO's ready TCP (0.70, 0, 0.25),
                       # approach down, closing axis +Y. No reset-time IK or teleport.
                       ready_arm_qpos=(0.2054665043, -0.5203041084, -0.2175731198,
                                       -2.7928415042, -0.1416166055, 2.2777934374,
                                       -2.2478998178))
    return spec



@lru_cache(maxsize=4)
def _cached_gravity_robot_model(xml_path: str) -> mujoco.MjModel:
    """Compile one robot-only model for gravity terms, without scene bodies.

    Gravity bias depends on robot kinematics and inertias, not on cable/table
    collision bodies.  Reusing this immutable model lets each environment keep
    its own MjData while avoiding a full deformable-scene ``mj_forward`` at every
    500 Hz physics substep.
    """

    if Path(xml_path).resolve() == PANDA_XML_PATH.resolve():
        return mujoco.MjModel.from_xml_string(
            Path(xml_path).read_text(encoding="utf-8"),
            assets=_panda_assets(str(resolve_menagerie_panda_dir())))
    return mujoco.MjModel.from_xml_path(xml_path)


# -------------------------------------------------------------------------
# 找 MuJoCo Menagerie 里的 Franka Panda 官方资源目录
# -------------------------------------------------------------------------

def resolve_menagerie_panda_dir() -> Path:
    configured = os.environ.get(MENAGERIE_ENV_VAR)
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend((
        ROOT / "mujoco_menagerie",
        ROOT / "third_party" / "mujoco_menagerie",
        ROOT.parent / "mujoco_menagerie",
    ))

    checked: list[Path] = []
    for candidate in candidates:
        candidate = candidate.resolve()
        panda_dir = (
            candidate
            if candidate.name == "franka_emika_panda"
            else candidate / "franka_emika_panda"
        )
        checked.append(panda_dir)
        if (panda_dir / "assets").is_dir():
            return panda_dir

    locations = "\n  - ".join(str(path) for path in checked)
    raise FileNotFoundError(
        "MuJoCo Menagerie Panda assets were not found. Clone "
        "https://github.com/google-deepmind/mujoco_menagerie.git and set "
        f"{MENAGERIE_ENV_VAR} to its root directory. Checked:\n  - {locations}"
    )


@lru_cache(maxsize=4)
def _panda_assets(panda_dir_text: str) -> dict[str, bytes]:
    assets_dir = Path(panda_dir_text) / "assets"
    return {
        path.relative_to(assets_dir).as_posix(): path.read_bytes()
        for path in assets_dir.rglob("*")
        if path.is_file()
    }


@lru_cache(maxsize=4)
def _robot_assets(asset_dir_text: str) -> dict[str, bytes]:
    assets_dir = Path(asset_dir_text)
    return {
        path.relative_to(assets_dir).as_posix(): path.read_bytes()
        for path in assets_dir.rglob("*")
        if path.is_file()
    }

# -------------------------------------------------------------------------
# rigid 场景的公共参数
# -------------------------------------------------------------------------

RIGID_MOTION_START_Y = -0.70
RIGID_MOTION_TRAVEL = 1.40

# -------------------------------------------------------------------------
# 环境参数
# -------------------------------------------------------------------------
@dataclass
class EnvConfig:
    contact_read_cache_enabled: bool = True
    # 基础参数
    robot: str = "panda"
    seed: int = 20260804
    episode_seconds: float = 6.3

    # 场景标记
    scenario_name: str = "cable_two_wave_deformation_v1"
    scenario_id: str | None = None
    scenario_split: str = "id"
    # 目标节点选择：环境默认保持随机；规则 scripted 评测在入口处覆盖为 middle。
    target_selection: str = "random"  # random / middle

    # 线缆运动参数
    motion_mode: str = "shape"          # static / rigid / shape / combined
    motion_profile_version: str = CABLE_MOTION_VERSION
    motion_regularity: MotionRegularity | str | None = None
    rigid_motion_nominal_speed: float = 0.25 # L1/L2标称平均速度，单位m/s
    rigid_motion_speed_range: tuple[float, float] | None = None
    rigid_motion_start_time: float = RIGID_MOTION_START_TIME
    rigid_motion_exit_y: float = 0.70
    rigid_drive_version: str = "surface_velocity_v1"
    initial_shape_bank: str | None = None
    initial_shape_bank_dir: str | None = None
    initial_shape_seed_fallback: str = "resample"
    initial_shape_time_range: tuple[float, float] = (.30, .70)

    # 显式机械臂启动等待（秒）；>0 时优先于运动模式及立即启动选项。
    # 等待期间只保持机械臂目标，线缆按场景规则继续运动。
    arm_motion_start_delay: float = 0.0
    # Opt-in immediate execution only when no explicit scene wait is configured.
    arm_motion_start_immediate: bool = False

    # rigid 轨迹控制参数
    rigid_velocity_gain: float = 32.0
    rigid_translation_max_acceleration: float = 8.0

    # rigid 模式保持线缆形状的参数
    rigid_shape_stiffness: float = 1000.0    # rigid中保持初始平面构型，单位1/s²
    rigid_shape_damping: float = 68.0        # rigid相对运动阻尼，单位1/s
    rigid_shape_max_acceleration: float = 45.0

    # 线缆 OOD 参数相对 XML 标称值缩放（改变长度、质量、弹性、阻尼和摩擦）
    cable_length_scale: float = 1.0
    cable_discretization: str = "spacing_020_v1"
    two_wave_torque_nm: float = .0187
    two_wave_frequencies_hz: tuple[float, float] = (.25, .375)
    cable_density_scale: float = 1.0
    cable_stiffness_scale: float = 1.0
    cable_damping_scale: float = 1.0
    cable_friction_scale: float = 1.0
    table_half_size: tuple[float, float] = (1.20, 1.20)


    # 抓取判断参数
    success_hold_seconds: float = 0.80
    public_success_version: str = PUBLIC_SUCCESS_CONFIRMED_GRASP_VERSION
    grasp_confirm_seconds: float = 0.06
    grasp_candidate_gap_seconds: float = 0.02
    grasp_contact_index_radius: int = 5
    confirmed_grasp_contact_index_radius: int = 5
    grasp_loss_seconds: float = 0.35
    # Legacy configuration metadata retained for old callers/snapshots.
    # Physical grasp qualification no longer uses an aperture cutoff.
    max_grasp_aperture: float = 0.050
    max_pad_distance: float = 0.055
    min_pad_normal_force: float = 0.20

    # 仿真和夹爪参数
    frame_skip: int = CONTROL_FRAME_SKIP
    gripper_force_scale: float = 5.0
    pad_friction: tuple[float, float, float] = (4.0, 0.10, 0.05)

    # 相机配置
    dynamicvla_cameras_enabled: bool = False
    dynamicvla_opst_camera_name: str = "dynamicvla_opst_camera"
    dynamicvla_wrist_camera_name: str = "dynamicvla_wrist_camera"
    dynamicvla_camera_width: int = 480
    dynamicvla_camera_height: int = 360
    dynamicvla_camera_fovy: float = 73.7397952917
    dynamicvla_opst_camera_pos: tuple[float, float, float] = (1.3, 0.0, 0.6)
    dynamicvla_opst_camera_quat: tuple[float, float, float, float] = (
        0.6123724357, 0.3535533906, 0.3535533906, 0.6123724357,
    )
    dynamicvla_wrist_camera_pos: tuple[float, float, float] = (
        DEFAULT_DYNAMICVLA_WRIST_CAMERA_POS
    )
    dynamicvla_wrist_camera_quat: tuple[float, float, float, float] = (
        DEFAULT_DYNAMICVLA_WRIST_CAMERA_QUAT
    )

    # 机器人运动能力限制
    arm_joint_velocity_limits: tuple[float, ...] = DEFAULT_ARM_JOINT_VELOCITY_LIMITS
    arm_velocity_limits_enabled: bool = True
    arm_velocity_limit_scale: float = 1.0
    arm_acceleration_limit_enabled: bool | None = None
    arm_joint_acceleration_limits: tuple[float, ...] = (
        15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0,
    )
    controller_profile: str = DEFAULT_CONTROLLER_PROFILE
    control_pipeline: str | None = None
    control_pipeline_overrides: dict = field(default_factory=dict)
    control_pipeline_config: dict | None = None
    nero_pd_gain_profile: str = "reference_v1"
    table_execution_guard_enabled: bool | None = None
    table_execution_guard_parameters: dict = field(default_factory=dict)
    continuous_execution_reference_enabled: bool | None = None
    hand_cartesian_velocity_limit_enabled: bool = True
    hand_linear_velocity_limit: float = .90
    hand_angular_velocity_limit: float = 4.0
    gripper_finger_velocity_limit: float = 0.20
    low_level_velocity_guard_fraction: float = 1.0

    # 合法性检查
    def __post_init__(self) -> None:
        if self.control_pipeline is not None or self.control_pipeline_config is not None:
            from .control_pipeline import apply_env_pipeline
            overrides = dict(self.control_pipeline_overrides)
            for key in ('arm_acceleration_limit_enabled', 'table_execution_guard_enabled',
                        'continuous_execution_reference_enabled', 'nero_pd_gain_profile'):
                value = getattr(self, key)
                if value is not None:
                    overrides[key] = value
            apply_env_pipeline(self, self.control_pipeline, overrides,
                               saved=self.control_pipeline_config)
        else:
            if self.arm_acceleration_limit_enabled is None:
                self.arm_acceleration_limit_enabled = False
            if self.table_execution_guard_enabled is None:
                self.table_execution_guard_enabled = True
            if self.continuous_execution_reference_enabled is None:
                self.continuous_execution_reference_enabled = True
        from .table_execution_guard import GuardConfig
        from dataclasses import asdict
        try:
            guard_parameters = asdict(GuardConfig(**self.table_execution_guard_parameters))
        except TypeError as error:
            raise ValueError('Invalid table execution guard parameters') from error
        for key, value in guard_parameters.items():
            if isinstance(value, bool) or not np.isfinite(value) or value < 0:
                raise ValueError(f'Invalid table execution guard parameter: {key}')
        if (not isinstance(guard_parameters['projection_sweeps'], int)
                or guard_parameters['projection_sweeps'] < 1):
            raise ValueError('projection_sweeps must be a positive integer')
        self.table_execution_guard_parameters = guard_parameters
        self.robot = str(self.robot).lower()
        robot_spec(self.robot)
        if self.public_success_version not in {
            PUBLIC_SUCCESS_CONFIRMED_GRASP_VERSION,
            PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION,
        }:
            raise ValueError("Unsupported public success version")
        if self.robot == "nero":
            if self.arm_joint_velocity_limits == DEFAULT_ARM_JOINT_VELOCITY_LIMITS:
                self.arm_joint_velocity_limits = NERO_ARM_JOINT_VELOCITY_LIMITS
            # Match the Panda camera-rig convention: offset the camera along
            # the gripper's lateral axis and look down its approach axis.
            # NERO's housing occupies the +Y side, so use the clear -Y side;
            # place the camera just 2 cm along the approach direction so only
            # the finger tips enter the lower corners of the view. Keep an
            # explicit user override.
            if self.dynamicvla_wrist_camera_pos == DEFAULT_DYNAMICVLA_WRIST_CAMERA_POS:
                self.dynamicvla_wrist_camera_pos = NERO_DYNAMICVLA_WRIST_CAMERA_POS
            if self.dynamicvla_wrist_camera_quat == DEFAULT_DYNAMICVLA_WRIST_CAMERA_QUAT:
                self.dynamicvla_wrist_camera_quat = NERO_DYNAMICVLA_WRIST_CAMERA_QUAT
        if self.target_selection not in {"random", "middle"}:
            raise ValueError(
                "target_selection must be either 'random' or 'middle'"
            )
        if self.cable_discretization != "spacing_020_v1":
            raise ValueError("Unsupported cable discretization")
        if not math.isfinite(self.rigid_motion_start_time) or self.rigid_motion_start_time < 0:
            raise ValueError("Invalid rigid motion start time")
        if not 0. <= self.initial_shape_time_range[0] <= self.initial_shape_time_range[1] <= 1.:
            raise ValueError("Initial shape time range must lie within [0, 1]")
        if self.initial_shape_seed_fallback not in {"resample", "error"}:
            raise ValueError("Unknown shape-bank seed fallback")
        if self.rigid_motion_speed_range is not None:
            low, high = self.rigid_motion_speed_range
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
                raise ValueError('Invalid rigid speed range')
        if self.motion_mode not in {"static", "rigid", "shape", "combined"}:
            raise ValueError(f"unsupported motion_mode: {self.motion_mode!r}")
        if self.motion_regularity is None:
            self.motion_regularity = (
                MotionRegularity.TWO_WAVE_LOCAL_Z if self.motion_mode in {"shape", "combined"}
                else MotionRegularity.NONE
            )
        self.motion_regularity = MotionRegularity(self.motion_regularity)
        if (self.motion_mode in {"shape", "combined"}) != self.motion_regularity.uses_internal_bend_torque:
            raise ValueError("Shape motion requires an internal bend drive")
        if self.motion_profile_version not in {CABLE_MOTION_VERSION, DIRECTED_PROFILE, BOUNDED_OU_PROFILE}:
            raise ValueError("Unknown motion profile")
        if self.rigid_drive_version != "surface_velocity_v1":
            raise ValueError("Unknown rigid drive")
        if self.motion_mode in {"rigid", "combined"} and self.motion_profile_version == CABLE_MOTION_VERSION:
            self.motion_profile_version = DIRECTED_PROFILE
        if self.motion_profile_version == BOUNDED_OU_PROFILE and self.motion_mode != "rigid":
            raise ValueError("Bounded random walk requires rigid motion")
        nonnegative = (
            "arm_motion_start_delay", "rigid_velocity_gain", "rigid_shape_stiffness",
            "rigid_shape_damping", "rigid_shape_max_acceleration",
        )
        positive = (
            "rigid_motion_nominal_speed", "episode_seconds", "cable_length_scale",
            "cable_density_scale", "cable_stiffness_scale", "cable_damping_scale",
            "cable_friction_scale", "rigid_translation_max_acceleration",
        )
        for name in (*nonnegative, *positive):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0. or (name in positive and value == 0.):
                raise ValueError(f"Invalid {name}")
        if not math.isfinite(self.rigid_motion_exit_y):
            raise ValueError("rigid_motion_exit_y must be finite")
        if (
            self.motion_profile_version == DIRECTED_PROFILE
            and not (
                RIGID_MOTION_START_Y
                < self.rigid_motion_exit_y
                <= RIGID_MOTION_START_Y + RIGID_MOTION_TRAVEL
            )
        ):
            raise ValueError(
                "rigid_motion_exit_y must be greater than the L1/L2 start "
                "and no greater than the nominal endpoint"
            )
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be positive")
        if not isinstance(self.dynamicvla_cameras_enabled, bool):
            raise ValueError("dynamicvla_cameras_enabled must be boolean")
        if self.dynamicvla_cameras_enabled:
            for name in (
                "dynamicvla_opst_camera_name", "dynamicvla_wrist_camera_name",
            ):
                if not getattr(self, name).strip():
                    raise ValueError(f"{name} must be non-empty")
            for name in (
                "dynamicvla_camera_width", "dynamicvla_camera_height",
            ):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            if not 0.0 < self.dynamicvla_camera_fovy < 180.0:
                raise ValueError("dynamicvla_camera_fovy must be in (0, 180) degrees")
            for name in (
                "dynamicvla_opst_camera_pos", "dynamicvla_wrist_camera_pos",
            ):
                value = np.asarray(getattr(self, name), dtype=float)
                if value.shape != (3,) or not np.all(np.isfinite(value)):
                    raise ValueError(f"{name} must contain 3 finite values")
            for name in (
                "dynamicvla_opst_camera_quat", "dynamicvla_wrist_camera_quat",
            ):
                value = np.asarray(getattr(self, name), dtype=float)
                if (
                    value.shape != (4,)
                    or not np.all(np.isfinite(value))
                    or not math.isclose(float(np.linalg.norm(value)), 1.0, abs_tol=1e-6)
                ):
                    raise ValueError(f"{name} must be a normalized quaternion")
        if self.grasp_candidate_gap_seconds < 0.0:
            raise ValueError("grasp_candidate_gap_seconds must be non-negative")
        for name in (
            "grasp_contact_index_radius",
            "confirmed_grasp_contact_index_radius",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "arm_joint_velocity_limits", "arm_joint_acceleration_limits",
        ):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (7,):
                raise ValueError(f"{name} must contain exactly 7 values")
            if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
                raise ValueError(f"{name} values must be finite and positive")
        if self.controller_profile not in CONTROLLER_PROFILES:
            raise ValueError("Unknown controller_profile")
        if not isinstance(self.table_execution_guard_enabled, bool):
            raise ValueError("table_execution_guard_enabled must be boolean")
        if self.nero_pd_gain_profile != "reference_v1":
            raise ValueError("Unknown nero_pd_gain_profile")
        if not isinstance(self.continuous_execution_reference_enabled, bool):
            raise ValueError("continuous_execution_reference_enabled must be boolean")
        if not isinstance(self.arm_acceleration_limit_enabled, bool):
            raise ValueError("arm_acceleration_limit_enabled must be boolean")
        if not isinstance(self.arm_velocity_limits_enabled, bool):
            raise ValueError("arm_velocity_limits_enabled must be boolean")
        if (isinstance(self.arm_velocity_limit_scale, bool)
                or not math.isfinite(self.arm_velocity_limit_scale)
                or self.arm_velocity_limit_scale <= 0):
            raise ValueError('arm_velocity_limit_scale must be finite and positive')
        if not isinstance(self.hand_cartesian_velocity_limit_enabled, bool):
            raise ValueError(
                "hand_cartesian_velocity_limit_enabled must be boolean"
            )
        table_half_size = np.asarray(self.table_half_size, dtype=float)
        if (
            table_half_size.shape != (2,)
            or not np.all(np.isfinite(table_half_size))
            or np.any(table_half_size <= 0.0)
        ):
            raise ValueError(
                "table_half_size must contain exactly 2 finite positive values"
            )
        for name in (
            "hand_linear_velocity_limit", "hand_angular_velocity_limit",
            "gripper_finger_velocity_limit",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 < self.low_level_velocity_guard_fraction <= 1.0:
            raise ValueError(
                "low_level_velocity_guard_fraction must be in (0, 1]"
            )


@dataclass
class GraspState:
    """抓取状态"""

    body_id: int
    candidate_time: float
    bilateral_confirmed: bool
    last_bilateral_time: float
    lost_contact_time: float
    open_intent_time: float | None = None
    open_intent_aperture: float | None = None
    open_intent_during_contact_loss: bool = False


def id_of(model: mujoco.MjModel, obj: int, name: str) -> int:
    result = mujoco.mj_name2id(model, obj, name)
    if result < 0:
        raise RuntimeError(f"Missing {name!r} in model")
    return result


class CableGraspEnv:

    GRASP_CENTER_LOCAL = np.array([0.0, 0.0, 0.1029])
    READY_ARM_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

    def __init__(self, config: EnvConfig | None = None):
        if config is None:
            config = EnvConfig(control_pipeline=DEFAULT_CONTROLLER_PROFILE)
        self.config = config
        self.robot_spec = execution_robot_spec(self.config)
        self.robot = self.robot_spec.name
        self.GRASP_CENTER_LOCAL = np.asarray(
            self.robot_spec.grasp_center_local, dtype=float
        )
        self.READY_ARM_QPOS = np.asarray(
            self.robot_spec.ready_arm_qpos, dtype=float
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.model = self._load_model(self.config)
        if self.config.dynamicvla_cameras_enabled:
            self.model.vis.global_.offwidth = max(
                int(self.model.vis.global_.offwidth),
                self.config.dynamicvla_camera_width,
            )
            self.model.vis.global_.offheight = max(
                int(self.model.vis.global_.offheight),
                self.config.dynamicvla_camera_height,
            )

        # 控制夹爪力度
        self.gripper_actuator_id = id_of(
            self.model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            self.robot_spec.gripper_actuator_name,
        )
        if self.model.nu != 8:
            raise RuntimeError(
                f"{self.robot} model must expose 8 actuators (7 arm + gripper), "
                f"found {self.model.nu}"
            )
        grip_scale = self.config.gripper_force_scale
        self.model.actuator_gainprm[self.gripper_actuator_id, 0] *= grip_scale
        self.model.actuator_biasprm[self.gripper_actuator_id, 1] *= grip_scale
        self.model.actuator_biasprm[self.gripper_actuator_id, 2] *= math.sqrt(grip_scale)
        self.data = mujoco.MjData(self.model)
        self._pad_contact_cache_active = False
        self._pad_contact_cache = None

        # 批量查找各类对象 ID、地址
        self.home_id = id_of(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.arm_joint_ids = np.array([
            id_of(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.robot_spec.arm_joint_names
        ], dtype=int)
        self.arm_qpos_adr = self.model.jnt_qposadr[self.arm_joint_ids].copy()
        self.arm_dof_adr = self.model.jnt_dofadr[self.arm_joint_ids].copy()
        # Resolve joint transmissions rather than assuming actuator == joint name.
        arm_actuators = []
        for joint in self.arm_joint_ids:
            matches = np.flatnonzero(
                (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                & (self.model.actuator_trnid[:, 0] == joint))
            if len(matches) != 1:
                raise ValueError("Each arm joint must have one position actuator")
            arm_actuators.append(int(matches[0]))
        self._arm_actuator_ids = np.asarray(arm_actuators, dtype=int)
        self._gravity_ff_enabled = False
        self._gravity_model: mujoco.MjModel | None = None
        self._gravity_data: mujoco.MjData | None = None
        self._gravity_qpos_sync: tuple[tuple[int, int], ...] = ()
        self._gravity_arm_dof_adr = np.empty(0, dtype=int)
        self.last_gravity_compensation = np.zeros(7, dtype=float)
        self.last_gravity_compensation_applied = np.zeros(7, dtype=float)
        self.last_pd_torque_requested = np.zeros(7, dtype=float)
        self.last_pd_torque_actuator_limited = np.zeros(7, dtype=float)
        self.last_preexisting_applied_torque = np.zeros(7, dtype=float)
        self.last_bounded_arm_drive_torque = np.zeros(7, dtype=float)
        self.last_physical_arm_drive_torque = np.zeros(7, dtype=float)
        self.last_ctrl_clip_count = 0
        self._gravity_torque_saturation_steps = 0
        self._profile_actuation_initialized = False
        self.arm_actuator_ids = self._arm_actuator_ids
        self._table_execution_guard = None
        self.configure_controller_profile(self.config.controller_profile)
        self._pipeline_native_actuation = dict(
            kp=self.model.actuator_gainprm[self.arm_actuator_ids, 0].tolist(),
            kd=(-self.model.actuator_biasprm[self.arm_actuator_ids, 2]).tolist(),
            actuator_force_limits=self.model.actuator_forcerange[self.arm_actuator_ids].tolist())
        if self.config.control_pipeline_config is not None:
            from .control_pipeline import restore_saved_actuation, verify_restored_pipeline
            restore_saved_actuation(self, self.config.control_pipeline_config)
            verify_restored_pipeline(self, self.config.control_pipeline_config)
            self._control_input_adapter = self.config.control_pipeline_config['layers']['strategy_input']
            self._control_adapter_config = self.config.control_pipeline_config['layers']['adapter']
        self.hand_id = id_of(
            self.model, mujoco.mjtObj.mjOBJ_BODY,
            self.robot_spec.hand_body_name,
        )
        self.gripper_closing_axis_local = np.asarray(
            self.robot_spec.closing_axis_local, dtype=float
        )
        self.gripper_approach_axis_local = np.asarray(
            self.robot_spec.approach_axis_local, dtype=float
        )
        self.gripper_longitudinal_axis_local = np.asarray(
            self.robot_spec.longitudinal_axis_local, dtype=float
        )
        self.gripper_lateral_axis_local = np.asarray(
            self.robot_spec.lateral_axis_local, dtype=float
        )
        self.dynamicvla_opst_camera_id: int | None = None
        self.dynamicvla_wrist_camera_id: int | None = None
        if self.config.dynamicvla_cameras_enabled:
            self.dynamicvla_opst_camera_id = id_of(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA,
                self.config.dynamicvla_opst_camera_name,
            )
            self.dynamicvla_wrist_camera_id = id_of(
                self.model, mujoco.mjtObj.mjOBJ_CAMERA,
                self.config.dynamicvla_wrist_camera_name,
            )
        self.table_geom_id = id_of(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        table_center = self.model.geom_pos[self.table_geom_id, :2]
        table_half_size = self.model.geom_size[self.table_geom_id, :2]
        self.table_xy_min = table_center - table_half_size
        self.table_xy_max = table_center + table_half_size
        self.left_finger_id = id_of(
            self.model, mujoco.mjtObj.mjOBJ_BODY,
            self.robot_spec.left_finger_body_name,
        )
        self.right_finger_id = id_of(
            self.model, mujoco.mjtObj.mjOBJ_BODY,
            self.robot_spec.right_finger_body_name,
        )
        self.finger_ids = {self.left_finger_id, self.right_finger_id}
        self.finger_collision_geom_ids = {
            geom_id
            for geom_id in range(self.model.ngeom)
            if (
                int(self.model.geom_bodyid[geom_id]) in self.finger_ids
                and self.model.geom_contype[geom_id] != 0
            )
        }

        self.gripper_contact_geom_ids = {
            geom for geom in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom]) in self.finger_ids | {self.hand_id}
            and (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom])
        }

        # 提升指垫的摩擦
        if self.robot_spec.pad_geom_kind == "box":
            self.pad_geom_ids = {
                geom_id
                for geom_id in range(self.model.ngeom)
                if (
                    int(self.model.geom_bodyid[geom_id]) in self.finger_ids
                    and self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX
                    and self.model.geom_contype[geom_id] != 0
                )
            }
            if len(self.pad_geom_ids) != 10:
                raise RuntimeError(
                    f"Expected 10 Panda pad collision boxes, found {len(self.pad_geom_ids)}"
                )
        else:
            # NERO's official model exposes the finger mesh collision surfaces
            # rather than Panda-style fingertip boxes.  Those meshes are the
            # only collidable geoms below the two gripper bodies.
            self.pad_geom_ids = set(self.finger_collision_geom_ids)
            if not self.pad_geom_ids:
                raise RuntimeError("NERO gripper has no collidable finger geoms")
        for geom_id in self.pad_geom_ids:
            self.model.geom_priority[geom_id] = 1
            self.model.geom_condim[geom_id] = 6
            self.model.geom_friction[geom_id] = self.config.pad_friction
            self.model.geom_solref[geom_id] = [0.004, 1.0]
            self.model.geom_solimp[geom_id] = [0.98, 0.995, 0.0005, 0.5, 2.0]

        # 获取指关节，线缆 ID、地址
        self.finger_joint_ids = np.array([
            id_of(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.robot_spec.finger_joint_names
        ], dtype=int)
        self.finger_qpos_adr = self.model.jnt_qposadr[self.finger_joint_ids].copy()
        self.finger_dof_adr = self.model.jnt_dofadr[self.finger_joint_ids].copy()
        self.cable_ids = self._cable_bodies()
        self.cable_set = set(self.cable_ids)
        self.cable_index = {body_id: index for index, body_id in enumerate(self.cable_ids)}
        self.cable_geom_ids = np.array([
            geom_id
            for geom_id in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom_id]) in self.cable_set
        ], dtype=int)
        self.cable_radius = float(self.model.geom_size[self.cable_geom_ids, 0].max())
        self._surface_geom_nodes = np.array([
            self.cable_index[int(self.model.geom_bodyid[geom_id])]
            for geom_id in self.cable_geom_ids
        ], dtype=int)
        # Cable collision bodies are capsules (or spherical end pieces).
        self._surface_geom_half_lengths = np.where(
            self.model.geom_type[self.cable_geom_ids] == mujoco.mjtGeom.mjGEOM_CAPSULE,
            self.model.geom_size[self.cable_geom_ids, 1], 0.,
        )
        self.cable_free_qadr = self._find_cable_free_qpos_address()
        self.cable_free_joint_id = int(np.flatnonzero(
            self.model.jnt_qposadr == self.cable_free_qadr
        )[0])
        self.cable_free_dadr = int(
            self.model.jnt_dofadr[self.cable_free_joint_id]
        )
        self.cable_ball_joint_ids = np.array([
            joint_id
            for joint_id in range(self.model.njnt)
            if (
                int(self.model.jnt_bodyid[joint_id]) in self.cable_set
                and self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_BALL
            )
        ], dtype=int)
        self.cable_ball_qadr = self.model.jnt_qposadr[
            self.cable_ball_joint_ids
        ].copy()
        self.cable_mass = self.model.body_mass[self.cable_ids].copy()
        self.cable_s = np.linspace(0.0, 1.0, len(self.cable_ids))
        self._joint_material_s = (self.cable_s[:-1] + self.cable_s[1:]) * .5

        # 设置机器臂状态
        self.ready_qpos = self.model.key_qpos[self.home_id, :9].copy()
        self.ready_qpos[self.arm_qpos_adr] = self.READY_ARM_QPOS
        if self.robot_spec.ready_finger_qpos is not None:
            self.ready_qpos[self.finger_qpos_adr] = self.robot_spec.ready_finger_qpos
        self.ready_ctrl = self.model.key_ctrl[self.home_id, :8].copy()
        self.ready_ctrl[:7] = self.READY_ARM_QPOS
        self.ready_ctrl[self.gripper_actuator_id] = self.gripper_open_ctrl

        self._arm_velocity_limits = np.asarray(
            self.config.arm_joint_velocity_limits, dtype=float
        ) * self.config.arm_velocity_limit_scale
        self._arm_acceleration_limits = np.asarray(
            self.config.arm_joint_acceleration_limits, dtype=float
        )
        self._hand_jacp = np.zeros((3, self.model.nv))
        self._hand_jacr = np.zeros((3, self.model.nv))
        if self.robot_spec.gripper_ctrl_to_aperture is not None:
            self._gripper_ctrl_to_finger_position = (
                self.robot_spec.gripper_ctrl_to_aperture
            )
        else:
            gripper_bias = -float(
                self.model.actuator_biasprm[self.gripper_actuator_id, 1]
            )
            self._gripper_ctrl_to_finger_position = (
                float(self.model.actuator_gainprm[self.gripper_actuator_id, 0])
                / gripper_bias
                if gripper_bias > 0.0 else 0.0
            )
        if self._gripper_ctrl_to_finger_position <= 0.0:
            raise RuntimeError("Unable to derive gripper control-to-position scale")

        # 任务状态参数全部初始化
        self.trial_index = 0

        self.phase_offset = 0.0
        self.spatial_phase = 0.0
        node_count = len(self.cable_ids)
        self._last_shape_acceleration = np.zeros((node_count, 3))
        self._internal_bend_torque_rms = 0.
        self._ou_episode_rng = np.random.default_rng([int(self.config.seed or 0), bounded_random_walk.STREAM_ID])
        self._last_rigid_translation_acceleration = np.zeros((node_count, 3))
        self._last_rigid_rotation_acceleration = np.zeros((node_count, 3))
        self._last_rigid_shape_hold_acceleration = np.zeros((node_count, 3))
        self.motion_profile_hash = ""
        self._rigid_reference_xy = np.zeros((node_count, 2))
        self._rigid_reference_com_xy = np.zeros(2)
        self._rigid_initial_shape_family = "none"
        self._rigid_initial_tangent_angles = np.zeros(node_count - 1)
        self._rigid_motion_rotation_sign = 1.0
        self._initial_rigid_yaw_deg: float | None = None
        self._last_ungated_scene_force = np.zeros((node_count, 3))
        self._last_ungated_rigid_force = np.zeros((node_count, 3))
        self._surface_grounded = np.zeros(node_count, dtype=bool)
        self._surface_supported = np.zeros(node_count, dtype=bool)
        self._surface_table_gaps = np.full(node_count, np.inf)
        self._shape_banks: dict[Path, InitialShapeBank] = {}
        self._shape_rng = np.random.default_rng(
            (0 if self.config.seed is None else int(self.config.seed))
            ^ 0x51A9E5
        )
        self._initial_shape_entry: int | None = None
        self._initial_shape_step = 0
        self._initial_shape_tangents: np.ndarray | None = None
        self._initial_shape_com = np.zeros(2)
        self._initial_shape_source_seed: int | None = None

        self.target_body_id = self.cable_ids[len(self.cable_ids) // 2]

        self.grasp_state: GraspState | None = None
        self._material_grasp_states: list[GraspState] | None = None
        self.physics_step_observer = None
        self.video_step_observer = None
        self.success_hold = 0.0
        self.success_now = False
        self.ever_success = False
        self.success_snapshot: dict | None = None

        self.last_grasped_body_id: int | None = None
        self.last_grasp_break: dict | None = None
        self.grasp_break_history: list[dict] = []
        self.ever_bilateral_candidate = False
        self.ever_confirmed_grasp = False
        # ``released`` is retained as an episode-history flag for log
        # compatibility.  ``suspended`` is the live, reversible drive state.
        self.rigid_motion_released = False
        self.rigid_motion_suspended = False
        self.last_termination_reason: str | None = None
        self.episode_seed: int | None = None
        self.initial_cable_translation = np.zeros(2)
        self._last_contact_count = 0
        self._previous_arm_command_velocity = np.zeros(7)
        self._last_requested_action = self.ready_ctrl.copy()
        self._last_applied_action = self.ready_ctrl.copy()
        self._last_requested_arm_velocity = np.zeros(7)
        self._last_applied_arm_velocity = np.zeros(7)
        self._last_commanded_hand_velocity = np.zeros(6)
        self._last_arm_command_execution_mode = "common_limiter"
        self._last_motion_limit_flags = {
            "acceleration": False,
            "joint_velocity": False,
            "cartesian_velocity": False,
            "gripper_velocity": False,
        }
        self._motion_limit_steps = 0
        self._motion_limit_active_steps = 0
        self._acceleration_limit_steps = 0
        self._joint_velocity_limit_steps = 0
        self._cartesian_velocity_limit_steps = 0
        self._gripper_velocity_limit_steps = 0
        self._physics_steps = 0
        self._gravity_torque_saturation_steps = 0
        self._control_recovery_log = RecoveryLog()
        self._execution_recovery_request = None
        if self._table_execution_guard is not None:
            self._table_execution_guard.reset()
        self._velocity_guard_steps = 0
        self._actual_velocity_exceedance_steps = 0
        self._physics_velocity_limit_steps = 0
        self._physics_velocity_fence_steps = 0
        self._physics_velocity_fence_dof_steps = 0
        self._max_abs_actual_arm_velocity = np.zeros(7)
        self._max_abs_pre_limit_arm_velocity = np.zeros(7)
        self._max_actual_hand_linear_speed = 0.0
        self._max_actual_hand_angular_speed = 0.0
        self._max_pre_limit_hand_linear_speed = 0.0
        self._max_pre_limit_hand_angular_speed = 0.0
        self._dynamicvla_camera_renderer: mujoco.Renderer | None = None
        self._dynamicvla_camera_frame_time: float | None = None
        self._dynamicvla_camera_frames: dict[str, np.ndarray] = {}
        self.reset(seed=self.config.seed)
        self.trial_index = 0

    # -------------------------------------------------------------------------
    # 1. 生命周期主接口：重置环境、执行动作
    # -------------------------------------------------------------------------

    @property
    def _uses_directed_motion(self) -> bool:
        return self.config.motion_profile_version == DIRECTED_PROFILE

    def _l1_spawn_y(self) -> float:
        lead_time = max(0., RIGID_MOTION_START_TIME - self.config.rigid_motion_start_time)
        return RIGID_MOTION_START_Y - self._rigid_motion_speed() * lead_time

    def _l1_travel(self) -> float:
        return RIGID_MOTION_START_Y + RIGID_MOTION_TRAVEL - self._l1_spawn_y()

    @property
    def _uses_initial_shape_bank(self) -> bool:
        return self.config.initial_shape_bank is not None

    def _load_initial_shape_bank(self) -> InitialShapeBank:
        folder = Path(self.config.initial_shape_bank_dir) if self.config.initial_shape_bank_dir else output_path("motion_banks")
        path = folder / f"{self.config.initial_shape_bank}.npz"
        bank = self._shape_banks.get(path)
        if bank is None:
            bank = InitialShapeBank.load(path, node_count=len(self.cable_ids),
                                         length_scale=self.config.cable_length_scale)
            self._shape_banks[path] = bank
        return bank

    def _prepare_initial_shape(self) -> None:
        bank = self._load_initial_shape_bank()
        entry = bank.index_for_seed(self.episode_seed)
        if entry is None:
            if (
                self.episode_seed is not None
                and self.config.initial_shape_seed_fallback == "error"
            ):
                raise KeyError(
                    f"episode seed {self.episode_seed} is not present in "
                    f"initial shape bank {self.config.initial_shape_bank!r}"
                )
            entry = int(self._shape_rng.integers(bank.entry_count))
        step = bank.snapshot_step(entry, self.config.initial_shape_time_range)
        positions = np.asarray(bank.positions_xy[entry, step], dtype=np.float64)
        diffs = np.diff(positions, axis=0)
        self._initial_shape_entry = int(entry)
        self._initial_shape_step = int(step)
        self._initial_shape_tangents = np.arctan2(diffs[:, 1], diffs[:, 0])
        self._initial_shape_com = positions.mean(axis=0)
        self._initial_shape_source_seed = int(bank.seeds[entry])


    def reset(
        self,
        *,
        randomize: bool = True,
        seed: int | None = None,
    ) -> tuple[dict, dict]:
        """重置机器人、线缆、随机相位、目标线段和所有成功判定状态。"""

        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.episode_seed = int(seed)
        else:
            self.episode_seed = None

        self._initial_rigid_yaw_deg = None
        if self._uses_directed_motion and self.config.motion_mode == "combined":
            # random phases and motion's rotation direction for paired seeds.
            yaw_rng = self.rng if seed is None else np.random.default_rng(int(seed) ^ 0xA61E)
            self._initial_rigid_yaw_deg = float(yaw_rng.uniform(-180., 180.)) if randomize else 0.
        mujoco.mj_resetData(self.model, self.data)
        if self.config.rigid_motion_speed_range is not None:
            speed_rng = self.rng if seed is None else np.random.default_rng(int(seed) ^ 0x510ED)
            self.config.rigid_motion_nominal_speed = float(
                speed_rng.uniform(*self.config.rigid_motion_speed_range) if randomize
                else np.mean(self.config.rigid_motion_speed_range))
        self.data.qpos[:9] = self.ready_qpos
        self.data.ctrl[:8] = self.ready_ctrl
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)
        base_cable_xy = self.data.xpos[self.cable_ids, :2].copy()
        base_com_xy = np.average(base_cable_xy, axis=0, weights=self.cable_mass)
        if randomize:
            # 保留随机抽样的消耗，使 random/middle 两种目标策略仍共享同一
            # seed 下的初始线缆形状和运动相位，便于逐回合配对比较。
            dx = float(self.rng.uniform(-0.10, 0.10))
            dy = float(self.rng.uniform(-0.13, 0.13))
            self.phase_offset = self.rng.uniform(0.0, 2.0 * math.pi)
            self.spatial_phase = self.rng.uniform(0.0, 2.0 * math.pi)
            lo = len(self.cable_ids) // 4
            hi = len(self.cable_ids) - lo
            target_index = int(self.rng.integers(lo, hi))
            if self.config.target_selection == "middle":
                target_index = len(self.cable_ids) // 2
            self.target_body_id = self.cable_ids[target_index]
        else:
            dx = 0.0
            dy = 0.0
            self.phase_offset = 0.0
            self.spatial_phase = 0.0
            self.target_body_id = self.cable_ids[len(self.cable_ids) // 2]

        if self._uses_directed_motion or self._uses_initial_shape_bank:
            dx += .75 - float(base_com_xy[0])

        if self._uses_initial_shape_bank:
            self._prepare_initial_shape()
        else:
            self._initial_shape_entry = None
            self._initial_shape_source_seed = None
            self._initial_shape_tangents = None

        self._single_bend_wave = None
        self._bounded_walk = None
        if self.config.motion_profile_version == BOUNDED_OU_PROFILE:
            walk_seed = int(seed) if seed is not None else int(self._ou_episode_rng.integers(2**32))
            self._bounded_walk = bounded_random_walk.BoundedRandomWalkDrive(walk_seed)
        if self.config.motion_regularity == MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z:
            phase_rng = self.rng if seed is None else np.random.default_rng([int(seed), 0xB3A])
            phase = float(phase_rng.uniform(0., 2 * np.pi)) if randomize else 0.
            self._single_bend_wave = two_wave_drive.SingleBendWave(
                len(self.cable_ball_qadr), phase,
            )
            self._single_bend_angle_dofs = self.model.jnt_dofadr[self.cable_ball_joint_ids] + 2
            self._single_bend_angles = np.empty(len(self.cable_ball_qadr))
            self._single_bend_rotvec = np.empty(3)

        if self.config.motion_regularity in INTERNAL_BEND_REGULARITIES:
            heading = math.atan2(*(base_cable_xy[-1] - base_cable_xy[0])[::-1])
            desired_com = base_cable_xy.mean(axis=0)
            if self._uses_directed_motion:
                heading += math.radians(self._initial_rigid_yaw_deg)
                desired_com = np.array([base_com_xy[0] + dx, self._l1_spawn_y()])
            self.initial_cable_translation[:] = desired_com - base_com_xy
            tangents = np.full(len(self.cable_ids) - 1, heading)
            if self._single_bend_wave is not None:
                bends = self._single_bend_wave.initial_bends()
                tangents[1:] += np.cumsum(bends[:-1])
            self._set_curved_initial_shape(
                desired_com_xy=desired_com, randomize=False,
                check_rigid_motion_sweep=False, tangents_override=tangents,
            )
            self._rigid_initial_shape_family = "straight"
            settle_seconds = 1.
            if self._single_bend_wave is not None:
                half = bends[-1] / 2.
                last = self.cable_ball_qadr[-1]
                self.data.qpos[last:last + 4] = [math.cos(half), 0., 0., math.sin(half)]
                settle_seconds = self._single_bend_wave.settle_seconds
                self._rigid_initial_shape_family = "single_bend_wave"
            self._rigid_motion_rotation_sign = float(self.rng.choice((-1., 1.))) if randomize else 1.
            self._settle_internal_bend_shape(settle_seconds)
            if self._uses_directed_motion:
                mujoco.mj_forward(self.model, self.data)
                settled_com = np.average(
                    self.data.xpos[self.cable_ids, :2], axis=0, weights=self.cable_mass,
                )
                shift = desired_com - settled_com
                self.data.qpos[self.cable_free_qadr:self.cable_free_qadr + 2] += shift
                self.initial_cable_translation[:] += shift
                mujoco.mj_forward(self.model, self.data)
                self._check_directed_spawn()
        else:
            if self._uses_directed_motion:
                desired_com_xy = np.array([base_com_xy[0] + dx, self._l1_spawn_y()])
            elif self._uses_initial_shape_bank:
                desired_com_xy = self._initial_shape_com.copy()
                desired_com_xy[0] += .75 - self._load_initial_shape_bank().source_center_x
            else:
                desired_com_xy = base_com_xy + np.array([dx, dy])
            self.initial_cable_translation[:] = desired_com_xy - base_com_xy
            self._set_curved_initial_shape(
                desired_com_xy=desired_com_xy, randomize=randomize,
                check_rigid_motion_sweep=self._uses_directed_motion,
                tangents_override=self._initial_shape_tangents,
            )

        profile_header = (
            f"{CABLE_MOTION_VERSION}|{self.config.motion_profile_version}|"
            f"{self.config.motion_mode}|{MotionRegularity(self.config.motion_regularity).value}|"
            f"{self.config.rigid_motion_start_time}|{self.phase_offset:.17g}|{self.spatial_phase:.17g}"
        ).encode("ascii")
        if self._bounded_walk is not None:
            profile_header += json.dumps(self._bounded_walk.metadata(), sort_keys=True).encode("ascii")
        if self._initial_rigid_yaw_deg is not None:
            profile_header += f'|directed_yaw|{self._initial_rigid_yaw_deg:.17g}'.encode('ascii')
        self._two_wave_phases = None
        if self._single_bend_wave is not None:
            profile_header += np.float64(self._single_bend_wave.phase_rad).tobytes()
            profile_header += np.asarray([
                self._single_bend_wave.frequency_hz, self._single_bend_wave.target_amplitude_rad,
            ]).tobytes()
        if self.config.motion_regularity == MotionRegularity.TWO_WAVE_LOCAL_Z:
            phase_rng = self.rng if seed is None else np.random.default_rng([int(seed), 0xB3D])
            self._two_wave_phases = phase_rng.uniform(0, 2 * np.pi, 2) if randomize else np.zeros(2)
            profile_header += self._two_wave_phases.tobytes()
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)
        if self._uses_initial_shape_bank:
            bank = self._load_initial_shape_bank()
            center = np.average(self.data.xpos[self.cable_ids, :2], axis=0,
                                weights=self.cable_mass)
            # The separate cable-only model owns any cold-cache settling.
            qpos = settled_shape(
                bank, self._initial_shape_entry, self.config.initial_shape_time_range,
                shape_physics_key(self.config), self.config.motion_mode == "static",
                self._shape_settling_model,
            )
            self.data.qpos[self.cable_free_qadr:] = qpos
            mujoco.mj_forward(self.model, self.data)
            relocated_com = np.average(self.data.xpos[self.cable_ids, :2], axis=0,
                                       weights=self.cable_mass)
            self.data.qpos[self.cable_free_qadr:self.cable_free_qadr + 2] += center - relocated_com
            self._invalidate_contact_cache()
            mujoco.mj_forward(self.model, self.data)
        self._rigid_reference_xy[:] = self.data.xpos[self.cable_ids, :2]
        self._initial_sector_coverage = None
        self._initial_sector_fraction_used = None
        self._initial_sector_yaw_deg = None
        if not self._uses_directed_motion:
            from .sector_placement import centerline_centroid, sample_rotated_translation
            placement_rng = self.rng if seed is None else np.random.default_rng(int(seed) ^ 0x5EC70)
            reference = self._rigid_reference_xy.copy()
            centerline_xy = None
            if self.config.motion_mode == "shape":
                centerline_xy = centerline_centroid(self.data.xpos[self.cable_ids])[:2]
            yaw, shift, coverage, fraction = sample_rotated_translation(
                reference, placement_rng, self.table_xy_min + self.cable_radius,
                self.table_xy_max - self.cable_radius, .3, centerline_xy=centerline_xy,
            )
            rotation = self._planar_rotation(yaw).T
            center = reference.mean(axis=0)
            root = self.data.qpos[self.cable_free_qadr:self.cable_free_qadr + 2].copy()
            self.data.qpos[self.cable_free_qadr:self.cable_free_qadr+2] = center + rotation @ (root-center) + shift
            quaternion = self.data.qpos[self.cable_free_qadr+3:self.cable_free_qadr+7].copy()
            yaw_quaternion = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
            mujoco.mju_mulQuat(self.data.qpos[self.cable_free_qadr+3:self.cable_free_qadr+7], yaw_quaternion, quaternion)
            # Static reset velocities are zero; rotate the free root's world
            # linear velocity as well to preserve rigid-transform semantics.
            linear_velocity = self.data.qvel[self.cable_free_dadr:self.cable_free_dadr+2].copy()
            self.data.qvel[self.cable_free_dadr:self.cable_free_dadr+2] = rotation @ linear_velocity
            self.initial_cable_translation[:] += shift
            self._invalidate_contact_cache()
            mujoco.mj_forward(self.model, self.data)
            self._rigid_reference_xy[:] = self.data.xpos[self.cable_ids, :2]
            expected = (reference-center) @ rotation.T + center + shift
            if np.max(np.abs(self._rigid_reference_xy-expected)) > 1e-9:
                raise RuntimeError('Static yaw placement did not preserve the planned rigid transform')
            self._initial_sector_coverage = coverage
            self._initial_sector_fraction_used = fraction
            self._initial_sector_yaw_deg = math.degrees(yaw)
            profile_header += f'|sector|{yaw:.17g}|{coverage:.17g}|{fraction:.17g}'.encode('ascii')
        if self.config.rigid_motion_speed_range is not None:
            profile_header += f'|rigid_speed_range|{self.config.rigid_motion_nominal_speed:.17g}'.encode('ascii')
        if self._uses_directed_motion:
            self._check_directed_spawn()
            self.data.qvel[self.cable_free_dadr + 1] = self._rigid_motion_speed()
            mujoco.mj_forward(self.model, self.data)
        self._rigid_reference_com_xy[:] = np.average(
            self._rigid_reference_xy, axis=0, weights=self.cable_mass
        )
        if self.config.motion_mode == "shape":
            self._single_bend_weights = self.cable_mass / self.cable_mass.sum()
            self._single_bend_anchor_xy = self._single_bend_weights @ self.data.xipos[self.cable_ids, :2]
            self._single_bend_release_reason = None
        profile_bytes = b"".join((
            profile_header,
            self._rigid_reference_xy.tobytes(),
            self._rigid_initial_shape_family.encode("ascii"),
            np.asarray([self._rigid_motion_rotation_sign]).tobytes(),
        ))
        self.motion_profile_hash = hashlib.sha256(profile_bytes).hexdigest()

        self.grasp_state = None
        self._material_grasp_states = None
        self.success_hold = 0.0
        self.success_now = False
        self.ever_success = False
        self.success_snapshot = None
        self.last_grasped_body_id = None
        self.last_grasp_break = None
        self.grasp_break_history = []
        self.ever_bilateral_candidate = False
        self.ever_confirmed_grasp = False
        self.rigid_motion_released = False
        self.rigid_motion_suspended = False
        self.last_termination_reason = None
        self._last_contact_count = 0
        self._last_shape_acceleration[:] = 0.0
        self._internal_bend_torque_rms = 0.
        self._last_rigid_translation_acceleration[:] = 0.0
        self._last_rigid_rotation_acceleration[:] = 0.0
        self._last_rigid_shape_hold_acceleration[:] = 0.0
        self._previous_arm_command_velocity[:] = 0.0
        self._last_arm_command_execution_mode = "common_limiter"
        self._last_requested_action[:] = self.ready_ctrl
        self._last_applied_action[:] = self.ready_ctrl
        self._last_requested_arm_velocity[:] = 0.0
        self._last_applied_arm_velocity[:] = 0.0
        self._last_commanded_hand_velocity[:] = 0.0
        for name in self._last_motion_limit_flags:
            self._last_motion_limit_flags[name] = False
        self._motion_limit_steps = 0
        self._motion_limit_active_steps = 0
        self._acceleration_limit_steps = 0
        self._joint_velocity_limit_steps = 0
        self._cartesian_velocity_limit_steps = 0
        self._gripper_velocity_limit_steps = 0
        self._physics_steps = 0
        self._gravity_torque_saturation_steps = 0
        self._control_recovery_log = RecoveryLog()
        self._execution_recovery_request = None
        if self._table_execution_guard is not None:
            self._table_execution_guard.reset()
        self._velocity_guard_steps = 0
        self._actual_velocity_exceedance_steps = 0
        self._physics_velocity_limit_steps = 0
        self._physics_velocity_fence_steps = 0
        self._physics_velocity_fence_dof_steps = 0
        self._max_abs_actual_arm_velocity[:] = 0.0
        self._max_abs_pre_limit_arm_velocity[:] = 0.0
        self._max_actual_hand_linear_speed = 0.0
        self._max_actual_hand_angular_speed = 0.0
        self._max_pre_limit_hand_linear_speed = 0.0
        self._max_pre_limit_hand_angular_speed = 0.0
        self._dynamicvla_camera_frame_time = None
        self._dynamicvla_camera_frames.clear()
        self.trial_index += 1
        self._last_ungated_scene_force[:] = 0.
        self._last_ungated_rigid_force[:] = 0.
        self._surface_grounded[:] = False
        self._surface_supported[:] = False
        self._surface_table_gaps[:] = np.inf
        return self.observation(), self.info()

    @cached_contact_reads
    def step(
        self, action: np.ndarray, *, ik_command: IKExecutionCommand | None = None,
    ) -> tuple[dict, float, bool, bool, dict]:
        """Apply one 25 Hz control command, using 500 Hz physics substeps."""
        # action裁剪。
        action = np.asarray(action, dtype=float)
        if action.shape != (8,):
            raise ValueError(f"Expected action shape (8,), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("Action values must be finite")
        warmup = not self.policy_ready
        if warmup:
            action = self.ready_ctrl.copy()
            ik_command = None
        if ik_command is not None:
            # A coordinated IK target must be checked before any arm clipping.
            arm_ranges = self.model.actuator_ctrlrange[:7]
            if (np.any(action[:7] < arm_ranges[:, 0]-1e-8)
                    or np.any(action[:7] > arm_ranges[:, 1]+1e-8)):
                raise ValueError("IK execution command exceeds actuator target range")
        clipped_action = np.clip(
            action,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        if ik_command is not None:
            clipped_action[:7] = action[:7]
        applied_action = self._limit_robot_action(clipped_action, ik_command=ik_command)

        last_qualification = False
        truncated = False
        self.last_termination_reason = None
        gripper_closed = bool(
            applied_action[self.gripper_actuator_id]
            < self.robot_spec.gripper_closed_ctrl_threshold
        )

        for _ in range(max(1, self.config.frame_skip)):
            # 扰动线缆
            self.data.xfrc_applied[:] = 0.0
            # The arm gravity feedforward owns its separate applied-force slice.
            self.data.qfrc_applied[self.cable_free_dadr:] = 0.
            self._apply_cable_disturbance()
            # 执行动作
            continuous_execution = self._uses_continuous_execution_reference()
            if warmup:
                guarded_action, velocity_guard_active = self.ready_ctrl.copy(), False
            elif continuous_execution:
                # The final coordinated projection below owns both speed and
                # table protection; do not first reset targets to current q.
                guarded_action, velocity_guard_active = applied_action.copy(), False
            else:
                guarded_action, velocity_guard_active = (
                    self._velocity_guarded_action(applied_action)
                )
            if not warmup and (self.config.table_execution_guard_enabled or continuous_execution):
                from .table_execution_guard import TableExecutionGuard
                from .execution_reference import ContinuousExecutionGuard
                guard_type = ContinuousExecutionGuard if continuous_execution else TableExecutionGuard
                if type(self._table_execution_guard) is not guard_type:
                    from .table_execution_guard import GuardConfig
                    self._table_execution_guard = guard_type(self,
                        config=GuardConfig(**self.config.table_execution_guard_parameters))
                guarded_action = self._table_execution_guard.project(guarded_action)
                velocity_guard_active = velocity_guard_active or self._table_execution_guard.last_active
                if continuous_execution:
                    velocity_guard_active |= self._table_execution_guard.last_velocity_active
            self.data.ctrl[:] = guarded_action
            self._invalidate_contact_cache()
            pre_limit_qvel = self._physics_step()
            if warmup:
                # Pin the physical robot at every substep, including the fingers.
                self.data.qpos[:self.cable_free_qadr] = self.ready_qpos
                self.data.qvel[:self.cable_free_dadr] = 0.
                self.data.qacc_warmstart[:self.cable_free_dadr] = 0.
                mujoco.mj_forward(self.model, self.data)
                pre_limit_qvel[:self.cable_free_dadr] = 0.
            self._record_actual_robot_velocity(
                velocity_guard_active, pre_limit_qvel
            )
            if self.physics_step_observer is not None:
                self.physics_step_observer()
            if self.video_step_observer is not None:
                self.video_step_observer()

            # 更新抓取候选
            self._last_contact_count = len(self._finger_contact_pairs())
            self._update_physical_grasp_state(gripper_closed)
            self._update_rigid_motion_suspension_state()

            # 任务成功所要求的几何条件检查
            last_qualification = self._success_qualification(gripper_closed)
            # Optional task predicate changes scoring only, never contact or motion.
            task_filter = getattr(self, "task_success_filter", None)
            if task_filter is not None:
                self._update_material_grasp_states()
                last_qualification = bool(task_filter(last_qualification))
            if last_qualification:
                self.success_hold += self.model.opt.timestep
            else:
                self.success_hold = 0.0
            self.success_now = bool(
                self.success_hold >= self.config.success_hold_seconds
            )
            if self.success_now and not self.ever_success:
                self.ever_success = True
                current_info = self.info()
                self.success_snapshot = {
                    "time": float(self.data.time),
                    "grasped_body_id": (
                        current_info["grasped_body_id"]
                        if current_info["grasped_body_id"] is not None
                        else self.target_body_id
                    ),
                    "finger_contact_count": len(self.finger_contacts()),
                    "finger_aperture": current_info["finger_aperture"],
                    "bilateral_grasp": current_info["bilateral_grasp"],
                    "grasp_error": current_info["grasp_error"],
                    "lifted_fraction": current_info["lifted_fraction"],
                    "max_z": current_info["max_z"],
                    "success_highest_node_z": current_info["success_highest_node_z"],
                    "success_lifted_fraction": current_info["success_lifted_fraction"],
                    "success_hold": self.success_hold,
                }
            rigid_motion_boundary_crossed = (
                self.rigid_motion_finished
                and not self.rigid_motion_suspended
            )
            if self.ever_success:
                self.last_termination_reason = "success"
                break
            if rigid_motion_boundary_crossed:
                self.last_termination_reason = "rigid_motion_boundary_crossed"
            elif self.data.time + 1e-12 >= self.config.episode_seconds:
                self.last_termination_reason = "episode_time_limit"
            truncated = self.last_termination_reason is not None
            if truncated:
                break

        success = self.ever_success
        info = self.info()
        reward = float(last_qualification) + 5.0 * float(success)
        return self.observation(), reward, success, truncated, info

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep * self.config.frame_skip)

    @property
    def arm_motion_start_time(self) -> float:
        return self._arm_motion_start_time()

    @property
    def policy_ready(self) -> bool:
        # MuJoCo accumulates its timestep in floating point.
        return bool(self.data.time + 1e-12 >= self.arm_motion_start_time)

    def _arm_motion_start_time(self) -> float:
        """Honor an explicit scene wait before the direct-environment timing fallback."""
        if self.config.arm_motion_start_delay > 0.0:
            return float(self.config.arm_motion_start_delay)
        if self.config.arm_motion_start_immediate:
            return 0.0
        if self.config.motion_mode not in {"rigid", "combined"}:
            return float(self.config.arm_motion_start_delay)
        control_dt = float(
            self.model.opt.timestep * max(1, self.config.frame_skip)
        )
        return self.config.rigid_motion_start_time + control_dt

    def _accept_ik_command(
        self, requested_action: np.ndarray, command: IKExecutionCommand,
        control_dt: float,
    ) -> np.ndarray:
        """Check the IK result without recomputing or reshaping its velocities."""
        if (self.config.controller_profile != "enhanced7_continuous_v1"
                or not self.config.arm_velocity_limits_enabled):
            raise ValueError("IK execution command requires enhanced7 velocity bounds")
        arrays = ((command.target, (7,)), (command.previous_target, (7,)),
                  (command.previous_velocity, (7,)), (command.velocity, (7,)),
                  (command.hand_velocity, (6,)))
        if (any(np.shape(value) != shape or not np.all(np.isfinite(value))
                for value, shape in arrays)
                or not np.isfinite(command.control_dt)
                or abs(command.control_dt-control_dt) > 1e-12):
            raise ValueError("Invalid IK execution command data or control period")
        if (not np.allclose(command.previous_target, self._last_applied_action[:7],
                            rtol=0., atol=1e-12)
                or not np.allclose(command.previous_velocity,
                                   self._previous_arm_command_velocity,
                                   rtol=0., atol=1e-12)):
            raise ValueError("Stale IK execution command history")
        if (not np.allclose(command.target, requested_action[:7], rtol=0., atol=1e-12)
                or not np.allclose(command.target,
                                   command.previous_target+control_dt*command.velocity,
                                   rtol=0., atol=1e-10)):
            raise ValueError("IK execution command target/velocity mismatch")
        ranges = self.model.jnt_range[self.arm_joint_ids]
        if (np.any(command.target < ranges[:, 0]-1e-8)
                or np.any(command.target > ranges[:, 1]+1e-8)
                or np.any(np.abs(command.velocity) > self._arm_velocity_limits+1e-8)):
            raise ValueError("IK execution command violates joint position/velocity bounds")
        if (self.config.hand_cartesian_velocity_limit_enabled
                and (np.linalg.norm(command.hand_velocity[:3])
                     > self.config.hand_linear_velocity_limit*(1.+1e-8)+1e-8
                     or np.linalg.norm(command.hand_velocity[3:])
                     > self.config.hand_angular_velocity_limit*(1.+1e-8)+1e-8)):
            raise ValueError("IK execution command violates Cartesian velocity bounds")
        return self._finish_robot_action(
            requested_action, command.target, command.velocity, command.velocity,
            command.hand_velocity, dict(acceleration=False, joint_velocity=False,
                                        cartesian_velocity=False),
            execution_mode="ik_checked",
        )

    def _limit_robot_action(
        self, requested_action: np.ndarray, *,
        ik_command: IKExecutionCommand | None = None,
    ) -> np.ndarray:
        """Accept coordinated IK, or limit targets from other control paths."""

        control_dt = float(
            self.model.opt.timestep * max(1, self.config.frame_skip)
        )
        arm_motion_delayed = not self.policy_ready
        if ik_command is not None and not arm_motion_delayed:
            return self._accept_ik_command(requested_action, ik_command, control_dt)
        arm_command = (
            self.ready_ctrl[:7]
            if arm_motion_delayed
            else requested_action[:7]
        )
        previous_position_target = self._last_applied_action[:7]
        requested_velocity = (
            arm_command - previous_position_target
        ) / control_dt

        if self.config.arm_velocity_limits_enabled and self.config.arm_acceleration_limit_enabled:
            velocity_delta = (
                requested_velocity - self._previous_arm_command_velocity
            )
            allowed_delta = self._arm_acceleration_limits * control_dt
            acceleration_scale = min(
                1.0,
                float(np.min(
                    allowed_delta / np.maximum(np.abs(velocity_delta), 1e-12)
                )),
            )
            acceleration_limited_velocity = (
                self._previous_arm_command_velocity
                + acceleration_scale * velocity_delta
            )
            acceleration_limited = not np.allclose(
                acceleration_limited_velocity, requested_velocity,
                rtol=0.0, atol=1e-12,
            )
        else:
            acceleration_limited_velocity = requested_velocity
            acceleration_limited = False

        joint_velocity_scale = min(
            1.0,
            float(np.min(
                self._arm_velocity_limits
                / np.maximum(np.abs(acceleration_limited_velocity), 1e-12)
            )),
        )
        if not self.config.arm_velocity_limits_enabled:
            joint_velocity_scale = 1.0
        joint_limited_velocity = (
            acceleration_limited_velocity * joint_velocity_scale
        )
        joint_velocity_limited = joint_velocity_scale < 1.0 - 1e-12

        joint_range = self.model.jnt_range[self.arm_joint_ids]
        position_target = np.clip(
            previous_position_target + joint_limited_velocity * control_dt,
            joint_range[:, 0], joint_range[:, 1],
        )
        bounded_velocity = (
            position_target - previous_position_target
        ) / control_dt

        jacp, jacr = self._hand_jacobian()
        if self.config.arm_velocity_limits_enabled and self.config.hand_cartesian_velocity_limit_enabled:
            linear_velocity = jacp[:, self.arm_dof_adr] @ bounded_velocity
            angular_velocity = jacr[:, self.arm_dof_adr] @ bounded_velocity
            linear_speed = float(np.linalg.norm(linear_velocity))
            angular_speed = float(np.linalg.norm(angular_velocity))
            cartesian_scale = min(
                1.0,
                self.config.hand_linear_velocity_limit
                / max(linear_speed, 1e-12),
                self.config.hand_angular_velocity_limit
                / max(angular_speed, 1e-12),
            )
            cartesian_velocity_limited = cartesian_scale < 1.0 - 1e-12
        else:
            cartesian_scale = 1.0
            cartesian_velocity_limited = False
        applied_velocity = bounded_velocity * cartesian_scale
        position_target = (
            previous_position_target + applied_velocity * control_dt
        )

        hand_velocity = np.r_[jacp[:, self.arm_dof_adr] @ applied_velocity,
                              jacr[:, self.arm_dof_adr] @ applied_velocity]
        return self._finish_robot_action(
            requested_action, position_target, requested_velocity, applied_velocity,
            hand_velocity, dict(acceleration=acceleration_limited,
                                joint_velocity=joint_velocity_limited,
                                cartesian_velocity=cartesian_velocity_limited),
            execution_mode="common_limiter",
        )

    def _finish_robot_action(
        self, requested_action, position_target, requested_velocity, applied_velocity,
        hand_velocity, flags, *, execution_mode,
    ) -> np.ndarray:
        """Keep gripper slew, optional geometry filtering and command history."""
        control_dt = float(self.model.opt.timestep * max(1, self.config.frame_skip))
        max_gripper_delta = (
            self.config.gripper_finger_velocity_limit
            * control_dt
            / self._gripper_ctrl_to_finger_position
        )
        previous_gripper_command = float(
            self._last_applied_action[self.gripper_actuator_id]
        )
        gripper_command = float(np.clip(
            requested_action[self.gripper_actuator_id],
            previous_gripper_command - max_gripper_delta,
            previous_gripper_command + max_gripper_delta,
        ))
        gripper_velocity_limited = not math.isclose(
            gripper_command,
            float(requested_action[self.gripper_actuator_id]),
            rel_tol=0.0, abs_tol=1e-12,
        )

        applied_action = requested_action.copy()
        applied_action[:7] = position_target
        applied_action[self.gripper_actuator_id] = gripper_command

        flags = dict(flags, gripper_velocity=gripper_velocity_limited)
        self._previous_arm_command_velocity[:] = applied_velocity
        self._last_requested_action[:] = requested_action
        self._last_applied_action[:] = applied_action
        self._last_requested_arm_velocity[:] = requested_velocity
        self._last_applied_arm_velocity[:] = applied_velocity
        self._last_commanded_hand_velocity[:] = hand_velocity
        self._last_arm_command_execution_mode = execution_mode
        self._last_motion_limit_flags = flags
        self._motion_limit_steps += 1
        self._motion_limit_active_steps += int(any(flags.values()))
        self._acceleration_limit_steps += int(flags["acceleration"])
        self._joint_velocity_limit_steps += int(flags["joint_velocity"])
        self._cartesian_velocity_limit_steps += int(flags["cartesian_velocity"])
        self._gripper_velocity_limit_steps += int(gripper_velocity_limited)
        return applied_action

    def _hand_jacobian(self) -> tuple[np.ndarray, np.ndarray]:
        from .kinematics import current_kinematics
        data = current_kinematics(self)
        position = (data.xpos[self.hand_id]
                    + data.xmat[self.hand_id].reshape(3, 3) @ self.GRASP_CENTER_LOCAL)
        mujoco.mj_jac(
            self.model, data,
            self._hand_jacp, self._hand_jacr,
            position, self.hand_id,
        )
        return self._hand_jacp, self._hand_jacr

    def _uses_continuous_execution_reference(self) -> bool:
        return bool(self.config.continuous_execution_reference_enabled
                    and self.config.controller_profile == "enhanced7_continuous_v1"
                    and self.config.arm_velocity_limits_enabled)

    def _velocity_guarded_action(
        self, applied_action: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """达到逐关节速度上限后停止同向驱动。"""

        guarded_action = applied_action.copy()
        if not self.config.arm_velocity_limits_enabled:
            return guarded_action, False
        current_qpos = self.data.qpos[self.arm_qpos_adr]
        current_qvel = self.data.qvel[self.arm_dof_adr]
        guard_limits = (
            self.config.low_level_velocity_guard_fraction
            * self._arm_velocity_limits
        )
        positive = (
            current_qvel >= guard_limits
        ) & (guarded_action[:7] > current_qpos)
        negative = (
            current_qvel <= -guard_limits
        ) & (guarded_action[:7] < current_qpos)
        active = positive | negative
        guarded_action[:7][active] = current_qpos[active]

        # This optional Cartesian guard remains disabled in the requested
        # configuration, but is retained for explicit opt-in callers.
        jacp, jacr = self._hand_jacobian()
        hand_linear_speed = float(np.linalg.norm(jacp @ self.data.qvel))
        hand_angular_speed = float(np.linalg.norm(jacr @ self.data.qvel))
        cartesian_guard_active = bool(
            self.config.hand_cartesian_velocity_limit_enabled
            and (
                hand_linear_speed
                >= self.config.low_level_velocity_guard_fraction
                * self.config.hand_linear_velocity_limit
                or hand_angular_speed
                >= self.config.low_level_velocity_guard_fraction
                * self.config.hand_angular_velocity_limit
            )
        )
        if cartesian_guard_active:
            guarded_action[:7] = current_qpos
        return guarded_action, bool(np.any(active) or cartesian_guard_active)

    def _physics_step(self) -> np.ndarray:
        """执行普通 MuJoCo 物理步，不在物理层追加速度限制。"""
        self._invalidate_contact_cache()
        if self._gravity_ff_enabled:
            gravity = self._gravity_bias_for_qpos(self.data.qpos)
            actuator_ids = self._arm_actuator_ids
            q = self.data.qpos[self.arm_qpos_adr]
            qvel = self.data.qvel[self.arm_dof_adr]
            ctrl_range = self.model.actuator_ctrlrange[actuator_ids]
            requested_ctrl = self.data.ctrl[actuator_ids].copy()
            limited_ctrl = np.clip(requested_ctrl, ctrl_range[:, 0], ctrl_range[:, 1])
            self.last_ctrl_clip_count = int(np.count_nonzero(
                np.abs(limited_ctrl - requested_ctrl) > 1e-12
            ))
            self.data.ctrl[actuator_ids] = limited_ctrl
            pd_requested = (
                self.model.actuator_gainprm[actuator_ids, 0] * limited_ctrl
                + self.model.actuator_biasprm[actuator_ids, 0]
                + self.model.actuator_biasprm[actuator_ids, 1] * q
                + self.model.actuator_biasprm[actuator_ids, 2] * qvel
            )
            force_range = self.model.actuator_forcerange[actuator_ids]
            old_applied = self.data.qfrc_applied[self.arm_dof_adr].copy()
            pd_limited, total_limited, added_compensation = compose_bounded_pd_gravity(
                pd_requested, gravity, old_applied, force_range
            )
            self._gravity_torque_saturation_steps += int(
                np.any(np.abs(total_limited - (pd_limited + old_applied + gravity)) > 1e-10)
            )
            self.data.qfrc_applied[self.arm_dof_adr] = old_applied + added_compensation
            self.last_pd_torque_requested[:] = pd_requested
            self.last_pd_torque_actuator_limited[:] = pd_limited
            self.last_preexisting_applied_torque[:] = old_applied
            self.last_bounded_arm_drive_torque[:] = total_limited
            self.last_gravity_compensation[:] = gravity
            self.last_gravity_compensation_applied[:] = added_compensation
            try:
                mujoco.mj_step(self.model, self.data)
                self.last_physical_arm_drive_torque[:] = (
                    self.data.qfrc_actuator[self.arm_dof_adr]
                    + self.data.qfrc_applied[self.arm_dof_adr]
                )
            finally:
                self.data.qfrc_applied[self.arm_dof_adr] = old_applied
        else:
            mujoco.mj_step(self.model, self.data)
        return self.data.qvel.copy()

    def robot_execution_layout(self) -> dict:
        return dict(version=("panda_shared_base_v1" if self.robot == "panda"
                             else "original_v1"),
                    base_offset_m=list(self.robot_spec.base_offset),
                    ready_arm_qpos_rad=self.READY_ARM_QPOS.tolist(),
                    approach_axis_local=list(self.robot_spec.approach_axis_local),
                    closing_axis_local=list(self.robot_spec.closing_axis_local))

    def _gravity_bias_for_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Evaluate robot gravity on the cached robot-only model.

        The environment and standalone robot XML share the same named arm and
        finger joints, inertias, gravity and base orientation.  The task-frame
        base offset is translational and therefore does not change gravity.
        Finger positions are mirrored because their link masses contribute to
        arm gravity; unrelated cable and table coordinates do not.
        """

        assert self._gravity_model is not None and self._gravity_data is not None
        q = np.asarray(qpos, dtype=float)
        for gravity_adr, scene_adr in self._gravity_qpos_sync:
            self._gravity_data.qpos[gravity_adr] = q[scene_adr]
        self._gravity_data.qvel[:] = 0.0
        self._gravity_data.qacc[:] = 0.0
        mujoco.mj_forward(self._gravity_model, self._gravity_data)
        return self._gravity_data.qfrc_bias[self._gravity_arm_dof_adr].copy()

    def configure_controller_profile(self, profile: str) -> None:
        """Apply one named controller envelope and its actuator calibration."""
        if profile not in set(CONTROLLER_PROFILES):
            raise ValueError(f"unknown controller profile: {profile}")
        if self._profile_actuation_initialized and profile != self.config.controller_profile:
            raise ValueError("Reconstruct the environment to switch controller versions")
        if (profile in FULL6_CONTROLLER_PROFILES and self.robot == "panda"
                and self.robot_spec.base_offset != ROBOT_SPECS["nero"].base_offset):
            raise ValueError("Construct Panda with enhanced7 before compiling its task-frame layout")
        configure_profile(self.config, profile)
        if profile in FULL6_CONTROLLER_PROFILES:
            if not self._profile_actuation_initialized:
                # Absolute NERO gains, not another multiplier on native XML.
                # Panda keeps its native actuation and force limits.
                if self.robot == "nero":
                    self.configure_nero_pd_gains("reference_v1")
                self._profile_actuation_initialized = True
            self._gravity_ff_enabled = True
            if self._gravity_model is None:
                self._gravity_model = _cached_gravity_robot_model(
                    str(self.robot_spec.xml_path.resolve())
                )
                self._gravity_data = mujoco.MjData(self._gravity_model)
                sync_names = (
                    *self.robot_spec.arm_joint_names,
                    *self.robot_spec.finger_joint_names,
                )
                sync: list[tuple[int, int]] = []
                for joint_name in sync_names:
                    gravity_joint_id = id_of(
                        self._gravity_model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        joint_name,
                    )
                    scene_joint_id = id_of(
                        self.model,
                        mujoco.mjtObj.mjOBJ_JOINT,
                        joint_name,
                    )
                    gravity_type = int(self._gravity_model.jnt_type[gravity_joint_id])
                    scene_type = int(self.model.jnt_type[scene_joint_id])
                    if gravity_type != scene_type:
                        raise RuntimeError(
                            f"Gravity model joint type mismatch for {joint_name!r}"
                        )
                    gravity_adr = int(
                        self._gravity_model.jnt_qposadr[gravity_joint_id]
                    )
                    scene_adr = int(self.model.jnt_qposadr[scene_joint_id])
                    sync.append((gravity_adr, scene_adr))
                self._gravity_qpos_sync = tuple(sync)
                self._gravity_arm_dof_adr = np.asarray([
                    self._gravity_model.jnt_dofadr[
                        id_of(
                            self._gravity_model,
                            mujoco.mjtObj.mjOBJ_JOINT,
                            name,
                        )
                    ]
                    for name in self.robot_spec.arm_joint_names
                ], dtype=int)
        else:
            self.config.controller_profile = profile
            self._gravity_ff_enabled = False
            self.last_gravity_compensation[:] = 0.0
            self.last_gravity_compensation_applied[:] = 0.0
            self.last_pd_torque_requested[:] = 0.0
            self.last_pd_torque_actuator_limited[:] = 0.0
            self.last_preexisting_applied_torque[:] = 0.0
            self.last_bounded_arm_drive_torque[:] = 0.0
            self.last_physical_arm_drive_torque[:] = 0.0
            self.last_ctrl_clip_count = 0

    def configure_nero_pd_gains(self, profile: str) -> None:
        """Set final gains and refresh the executor's cached servo model.

        Explicit profile selection supports paired diagnostics. Reference
        position/velocity history, gravity FF and force limits are preserved.
        """
        if self.robot != "nero":
            raise ValueError("NERO PD gain profiles only apply to NERO")
        if profile != "reference_v1":
            raise ValueError("Unknown NERO PD gain profile")
        kp, kd = NERO_REFERENCE_KP, NERO_REFERENCE_KD
        ids = self._arm_actuator_ids
        self.model.actuator_gainprm[ids, 0] = kp
        self.model.actuator_biasprm[ids, 1] = -np.asarray(kp)
        self.model.actuator_biasprm[ids, 2] = -np.asarray(kd)
        self.config.nero_pd_gain_profile = profile
        if self._table_execution_guard is not None:
            self._table_execution_guard.kp = np.asarray(kp).copy()
            self._table_execution_guard.kv = np.asarray(kd).copy()

    def control_pipeline_configuration(self):
        from .control_pipeline import pipeline_snapshot
        return pipeline_snapshot(self)

    def _record_actual_robot_velocity(
        self,
        velocity_guard_active: bool,
        pre_limit_qvel: np.ndarray | None = None,
    ) -> None:
        pre_limit_qvel = (
            self.data.qvel.copy() if pre_limit_qvel is None else pre_limit_qvel
        )
        pre_limit_arm_velocity = pre_limit_qvel[self.arm_dof_adr]
        actual_arm_velocity = self.data.qvel[self.arm_dof_adr]
        jacp, jacr = self._hand_jacobian()
        pre_limit_linear_speed = float(np.linalg.norm(jacp @ pre_limit_qvel))
        pre_limit_angular_speed = float(np.linalg.norm(jacr @ pre_limit_qvel))
        actual_linear_speed = float(np.linalg.norm(jacp @ self.data.qvel))
        actual_angular_speed = float(np.linalg.norm(jacr @ self.data.qvel))
        self._physics_steps += 1
        self._velocity_guard_steps += int(velocity_guard_active)
        self._actual_velocity_exceedance_steps += int(np.any(
            np.abs(pre_limit_arm_velocity) > self._arm_velocity_limits + 1e-12
        ))
        self._max_abs_actual_arm_velocity[:] = np.maximum(
            self._max_abs_actual_arm_velocity,
            np.abs(actual_arm_velocity),
        )
        self._max_abs_pre_limit_arm_velocity[:] = np.maximum(
            self._max_abs_pre_limit_arm_velocity,
            np.abs(pre_limit_arm_velocity),
        )
        self._max_actual_hand_linear_speed = max(
            self._max_actual_hand_linear_speed, actual_linear_speed
        )
        self._max_actual_hand_angular_speed = max(
            self._max_actual_hand_angular_speed, actual_angular_speed
        )
        self._max_pre_limit_hand_linear_speed = max(
            self._max_pre_limit_hand_linear_speed, pre_limit_linear_speed
        )
        self._max_pre_limit_hand_angular_speed = max(
            self._max_pre_limit_hand_angular_speed, pre_limit_angular_speed
        )

    # -------------------------------------------------------------------------
    # 2. 对外观测与诊断接口
    # -------------------------------------------------------------------------

    def dynamicvla_camera_rgb(self) -> dict[str, np.ndarray]:
        """Return the environment's standard opposite/wrist RGB pair.

        The rig matches DynamicVLA and is shared by scripted, RL, expert and
        DynamicVLA recordings. Both arrays are uint8 ``(360, 480, 3)`` by
        default. The cameras only exist when ``dynamicvla_cameras_enabled`` was
        selected before model compilation and cannot be enabled mid-run.
        """

        if not self.config.dynamicvla_cameras_enabled:
            raise RuntimeError("DynamicVLA cameras are disabled for this environment")
        current_time = float(self.data.time)
        if (
            not self._dynamicvla_camera_frames
            or self._dynamicvla_camera_frame_time != current_time
        ):
            if self._dynamicvla_camera_renderer is None:
                self._dynamicvla_camera_renderer = mujoco.Renderer(
                    self.model,
                    height=self.config.dynamicvla_camera_height,
                    width=self.config.dynamicvla_camera_width,
                )
            frames: dict[str, np.ndarray] = {}
            for key, camera_name in (
                ("opst_cam", self.config.dynamicvla_opst_camera_name),
                ("wrist_cam", self.config.dynamicvla_wrist_camera_name),
            ):
                self._dynamicvla_camera_renderer.update_scene(
                    self.data, camera=camera_name
                )
                frames[key] = self._dynamicvla_camera_renderer.render().copy()
            self._dynamicvla_camera_frames = frames
            self._dynamicvla_camera_frame_time = current_time
        return {
            name: frame.copy()
            for name, frame in self._dynamicvla_camera_frames.items()
        }

    def observation(self) -> dict:
        return {
            "time": float(self.data.time),
            "arm_qpos": self.data.qpos[self.arm_qpos_adr].copy(),
            "hand_position": self.hand_position.copy(),
            "target_body_id": self.target_body_id,
            "target_position": self.target_position(),
            "target_velocity": self.target_velocity(),
            "cable_positions": self.data.xpos[self.cable_ids].copy(),
            "grasped_body_id": None if self.grasp_state is None else self.grasp_state.body_id,
        }

    def close(self) -> None:
        """释放惰性创建的离屏相机渲染器。"""
        dynamicvla_renderer = getattr(self, "_dynamicvla_camera_renderer", None)
        if dynamicvla_renderer is not None:
            dynamicvla_renderer.close()
            self._dynamicvla_camera_renderer = None
        self._dynamicvla_camera_frames = {}
        self._dynamicvla_camera_frame_time = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            # 构造失败或解释器关闭期间不传播清理异常。
            pass

    def info(self) -> dict:
        cable_positions = self.data.xpos[self.cable_ids]
        grasp_error = math.inf
        grasped_body = self.last_grasped_body_id
        if self.grasp_state is not None:
            grasped_body = self.grasp_state.body_id
        if grasped_body is not None:
            grasp_error = self._current_grasp_error()
            if self.grasp_state is None:
                grasp_error = float(np.linalg.norm(
                    self.data.xpos[grasped_body] - self.pad_center_position
                ))
        normal_forces = self.finger_normal_forces()
        intended_acceleration = (
            self._last_shape_acceleration
            + self._last_rigid_translation_acceleration
            + self._last_rigid_rotation_acceleration
            + self._last_rigid_shape_hold_acceleration
        )
        actual_arm_velocity = self.data.qvel[self.arm_dof_adr].copy()
        jacp, jacr = self._hand_jacobian()
        actual_hand_linear_velocity = jacp @ self.data.qvel
        actual_hand_angular_velocity = jacr @ self.data.qvel
        motion_limit_denominator = max(1, self._motion_limit_steps)
        physics_step_denominator = max(1, self._physics_steps)
        rms = lambda values: float(np.sqrt(np.mean(np.square(values))))
        uses_rigid_motion = self._uses_surface_drive
        arm_motion_start_time = self._arm_motion_start_time()
        return {
            "controller_profile": self.config.controller_profile,
            **recovery_log(self).info(),
            "control_pipeline_config": self.control_pipeline_configuration(),
            "physics_substep_count": self._physics_steps,
            "controller_control_dt": float(
                self.model.opt.timestep * max(1, self.config.frame_skip)
            ),
            "gravity_compensation_enabled": self._gravity_ff_enabled,
            "gravity_compensation_torque": self.last_gravity_compensation.copy(),
            "gravity_compensation_applied_torque": (
                self.last_gravity_compensation_applied.copy()
            ),
            "pd_torque_requested": self.last_pd_torque_requested.copy(),
            "pd_torque_actuator_limited": self.last_pd_torque_actuator_limited.copy(),
            "preexisting_applied_arm_torque": self.last_preexisting_applied_torque.copy(),
            "bounded_total_arm_drive_torque": self.last_bounded_arm_drive_torque.copy(),
            "measured_pd_plus_applied_arm_torque": self.last_physical_arm_drive_torque.copy(),
            "arm_ctrl_clip_count": self.last_ctrl_clip_count,
            "gravity_torque_saturation_step_ratio": (
                self._gravity_torque_saturation_steps
                / max(self._physics_steps, 1)
            ),
            "table_execution_guard_enabled": self.config.table_execution_guard_enabled,
            "continuous_execution_reference_enabled": self._uses_continuous_execution_reference(),
            "table_execution_guard": (self._table_execution_guard.summary() if self._table_execution_guard is not None else None),
            "trial": self.trial_index,
            "episode_seed": self.episode_seed,
            "robot": self.robot,
            "scenario_name": self.config.scenario_name,
            "scenario_id": self.config.scenario_id,
            "scenario_split": self.config.scenario_split,
            "motion_mode": self.config.motion_mode,
            "motion_profile_version": self.config.motion_profile_version,
            "rigid_motion_start_time": self.config.rigid_motion_start_time,
            "internal_bend_torque_rms_nm": self._internal_bend_torque_rms,
            **({"bounded_random_walk": {**self._bounded_walk.metadata(),
                                        "use_shape_hold": self.config.motion_mode == "rigid"}}
               if self._bounded_walk is not None else {}),
            "motion_regularity": MotionRegularity(self.config.motion_regularity).value,
            **({"two_wave_drive": {
                "wavenumbers": two_wave_drive.WAVENUMBERS,
                "frequencies_hz": self.config.two_wave_frequencies_hz,
                "directions": two_wave_drive.DIRECTIONS,
                "torque_nm_per_wave": self.config.two_wave_torque_nm,
                "phases_rad": self._two_wave_phases.tolist(),
            }} if self._two_wave_phases is not None else {}),
            **({"bend_torque_axis": "child_local_z"} if self.config.motion_regularity in {
                 MotionRegularity.TWO_WAVE_LOCAL_Z, MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z,
            } else {}),
            **({"single_bend_wave": {
                "frequency_hz": self._single_bend_wave.frequency_hz,
                "phase_rad": self._single_bend_wave.phase_rad,
                "control": "angle_feedback",
                "target_amplitude_rad": self._single_bend_wave.target_amplitude_rad,
                "target_period_s": self._single_bend_wave.target_period_s,
                "position_gain_nm_per_rad": self._single_bend_wave.angle_stiffness_nm_per_rad,
                "velocity_gain_nm_s_per_rad": self._single_bend_wave.angle_damping_nm_s_per_rad,
                "torque_limit_nm": self._single_bend_wave.angle_torque_limit_nm,
                "center_anchor_xy_m": self._single_bend_anchor_xy.tolist(),
                "center_release_reason": self._single_bend_release_reason,
            }} if self._single_bend_wave is not None else {}),
            "motion_profile_hash": self.motion_profile_hash,
            "rigid_motion_duration": (
                self._rigid_motion_duration() if self._uses_directed_motion else None
            ),
            "rigid_motion_nominal_finished": self.rigid_motion_nominal_finished,
            "rigid_motion_exit_y": (
                self.config.rigid_motion_exit_y if self._uses_directed_motion else None
            ),
            "rigid_motion_control": (
                "table_supported_velocity_v1" if self._uses_surface_drive else None
            ),
            "arm_motion_start_time": arm_motion_start_time,
            "arm_motion_delayed": not self.policy_ready,
            "rigid_velocity_gain": self.config.rigid_velocity_gain,
            "rigid_translation_max_acceleration": (
                self.config.rigid_translation_max_acceleration
            ),
            "rigid_motion_com_y": (
                self.rigid_motion_com_y if uses_rigid_motion else None
            ),
            "rigid_motion_finished": self.rigid_motion_finished,
            "rigid_motion_active": bool(
                uses_rigid_motion
                and not self.rigid_motion_finished
                and not self.rigid_motion_suspended
            ),
            "rigid_motion_suspended": self.rigid_motion_suspended,
            "rigid_motion_released": self.rigid_motion_released,
            "termination_reason": self.last_termination_reason,
            "ever_success": self.ever_success,
            "initial_shape_family": self._rigid_initial_shape_family,
            "rigid_initial_shape_family": self._rigid_initial_shape_family,
            "rigid_motion_rotation_sign": self._rigid_motion_rotation_sign,
            "rigid_motion_rotation_total_rad": 0. if self._uses_directed_motion else None,
            "rigid_drive_version": self.config.rigid_drive_version,
            "surface_drive_grounded_nodes": int(self._surface_grounded.sum()) if uses_rigid_motion else None,
            "initial_shape_bank": (
                self.config.initial_shape_bank
                if self._uses_initial_shape_bank else None
            ),
            "initial_shape_entry": self._initial_shape_entry,
            "initial_sector_coverage": self._initial_sector_coverage,
            "initial_sector_fraction_used": self._initial_sector_fraction_used,
            "initial_sector_yaw_deg": self._initial_sector_yaw_deg,
            "initial_rigid_yaw_deg": self._initial_rigid_yaw_deg,
            "rigid_motion_nominal_speed": self.config.rigid_motion_nominal_speed,
            "rigid_motion_speed_range": self.config.rigid_motion_speed_range,
            "initial_shape_step": (
                self._initial_shape_step
                if self._initial_shape_entry is not None else None
            ),
            "initial_shape_source_seed": self._initial_shape_source_seed,
            "cable_length_scale": self.config.cable_length_scale,
            "cable_discretization": self.config.cable_discretization,
            "cable_node_count": len(self.cable_ids),
            "cable_density_scale": self.config.cable_density_scale,
            "cable_stiffness_scale": self.config.cable_stiffness_scale,
            "cable_damping_scale": self.config.cable_damping_scale,
            "two_wave_torque_nm": self.config.two_wave_torque_nm,
            "two_wave_frequencies_hz": self.config.two_wave_frequencies_hz,
            "cable_friction_scale": self.config.cable_friction_scale,
            "arm_joint_velocity_limits": self._arm_velocity_limits.copy(),
            "arm_velocity_limits_enabled": self.config.arm_velocity_limits_enabled,
            "arm_velocity_limit_scale": self.config.arm_velocity_limit_scale,
            "arm_acceleration_limit_enabled": (
                self.config.arm_acceleration_limit_enabled
            ),
            "arm_joint_acceleration_limits": self._arm_acceleration_limits.copy(),
            "hand_cartesian_velocity_limit_enabled": (
                self.config.hand_cartesian_velocity_limit_enabled
            ),
            "hand_linear_velocity_limit": (
                self.config.hand_linear_velocity_limit
            ),
            "hand_angular_velocity_limit": (
                self.config.hand_angular_velocity_limit
            ),
            "gripper_finger_velocity_limit": (
                self.config.gripper_finger_velocity_limit
            ),
            "low_level_velocity_guard_fraction": (
                self.config.low_level_velocity_guard_fraction
            ),
            "requested_action": self._last_requested_action.copy(),
            "applied_action": self._last_applied_action.copy(),
            "requested_arm_velocity": (
                self._last_requested_arm_velocity.copy()
            ),
            "applied_arm_velocity": self._last_applied_arm_velocity.copy(),
            "actual_arm_velocity": actual_arm_velocity,
            "commanded_hand_linear_velocity": (
                self._last_commanded_hand_velocity[:3].copy()
            ),
            "commanded_hand_angular_velocity": (
                self._last_commanded_hand_velocity[3:].copy()
            ),
            "actual_hand_linear_velocity": actual_hand_linear_velocity.copy(),
            "actual_hand_angular_velocity": actual_hand_angular_velocity.copy(),
            "max_abs_actual_arm_velocity": (
                self._max_abs_actual_arm_velocity.copy()
            ),
            "max_abs_pre_limit_arm_velocity": (
                self._max_abs_pre_limit_arm_velocity.copy()
            ),
            "max_actual_hand_linear_speed": (
                self._max_actual_hand_linear_speed
            ),
            "max_actual_hand_angular_speed": (
                self._max_actual_hand_angular_speed
            ),
            "max_pre_limit_hand_linear_speed": (
                self._max_pre_limit_hand_linear_speed
            ),
            "max_pre_limit_hand_angular_speed": (
                self._max_pre_limit_hand_angular_speed
            ),
            "motion_limit_active": any(self._last_motion_limit_flags.values()),
            "arm_command_execution_mode": getattr(
                self, "_last_arm_command_execution_mode", "common_limiter"),
            "motion_limit_flags": self._last_motion_limit_flags.copy(),
            "motion_limit_active_ratio": (
                self._motion_limit_active_steps / motion_limit_denominator
            ),
            "acceleration_limit_ratio": (
                self._acceleration_limit_steps / motion_limit_denominator
            ),
            "joint_velocity_limit_ratio": (
                self._joint_velocity_limit_steps / motion_limit_denominator
            ),
            "cartesian_velocity_limit_ratio": (
                self._cartesian_velocity_limit_steps / motion_limit_denominator
            ),
            "gripper_velocity_limit_ratio": (
                self._gripper_velocity_limit_steps / motion_limit_denominator
            ),
            "low_level_velocity_guard_ratio": (
                self._velocity_guard_steps / physics_step_denominator
            ),
            "actual_joint_velocity_exceedance_ratio": (
                self._actual_velocity_exceedance_steps
                / physics_step_denominator
            ),
            "physics_velocity_limiter_ratio": (
                self._physics_velocity_limit_steps
                / physics_step_denominator
            ),
            "physics_velocity_fence_ratio": (
                self._physics_velocity_fence_steps
                / physics_step_denominator
            ),
            "physics_velocity_fence_dof_steps": (
                self._physics_velocity_fence_dof_steps
            ),
            "shape_acceleration_rms": rms(self._last_shape_acceleration),
            "rigid_translation_acceleration_rms": rms(
                self._last_rigid_translation_acceleration
            ),
            "rigid_rotation_acceleration_rms": rms(
                self._last_rigid_rotation_acceleration
            ),
            "rigid_shape_hold_acceleration_rms": rms(
                self._last_rigid_shape_hold_acceleration
            ),
            "intended_disturbance_acceleration_rms": rms(intended_acceleration),
            "initial_cable_dx": float(self.initial_cable_translation[0]),
            "initial_cable_dy": float(self.initial_cable_translation[1]),
            "disturbance_phase": float(self.phase_offset),
            "disturbance_spatial_phase": float(self.spatial_phase),
            "target_body_id": self.target_body_id,
            "grasped_body_id": grasped_body,
            "bilateral_grasp": self.grasp_confirmed,
            "ever_bilateral_candidate": self.ever_bilateral_candidate,
            "ever_confirmed_grasp": self.ever_confirmed_grasp,
            "finger_aperture": self.finger_aperture,
            "finger_contact_count": self._last_contact_count,
            "left_finger_normal_force": normal_forces[self.left_finger_id],
            "right_finger_normal_force": normal_forces[self.right_finger_id],
            "grasp_error": grasp_error,
            "cable_com": cable_positions.mean(axis=0).copy(),
            "max_z": float(cable_positions[:, 2].max()),
            "lifted_fraction": float(np.mean(cable_positions[:, 2] > .055)),
            "success_hold": self.success_hold,
            "success_now": self.success_now,
            "success": self.ever_success,
            "grasp_break_count": len(self.grasp_break_history),
            "grasp_judgement_version": "physical_holding_v3_no_aperture",
            "public_success_version": self.config.public_success_version,
            "success_highest_node_z": self._success_lift_geometry()[0],
            "success_lifted_fraction": self._success_lift_geometry()[1],
            "success_height_qualified": self._success_height_qualified(),
            "grasp_aperture_qualification_enabled": False,
            "active_open_break_count": sum(
                event.get("causal_class") == "active_open"
                for event in self.grasp_break_history
            ),
            "physical_slip_break_count": sum(
                event.get("causal_class") == "physical_slip"
                for event in self.grasp_break_history
            ),
            "active_open_after_confirmed_count": sum(
                event.get("causal_class") == "active_open"
                and bool(event["bilateral_confirmed"])
                for event in self.grasp_break_history
            ),
            "physical_slip_after_confirmed_count": sum(
                event.get("causal_class") == "physical_slip"
                and bool(event["bilateral_confirmed"])
                for event in self.grasp_break_history
            ),
            "open_during_contact_loss_count": sum(
                event.get("causal_class") == "open_during_contact_loss"
                for event in self.grasp_break_history
            ),
            "open_during_contact_loss_after_confirmed_count": sum(
                event.get("causal_class") == "open_during_contact_loss"
                and bool(event["bilateral_confirmed"])
                for event in self.grasp_break_history
            ),
            "last_grasp_break_reason": (
                None if self.last_grasp_break is None
                else self.last_grasp_break["reason"]
            ),
            "last_grasp_break_causal_class": (
                None if self.last_grasp_break is None
                else self.last_grasp_break["causal_class"]
            ),
        }

    # -------------------------------------------------------------------------
    # 3. 抓取状态与任务成功核心逻辑
    # -------------------------------------------------------------------------

    @property
    def grasp_confirmed(self) -> bool:
        return (
            self.grasp_state is not None
            and self.grasp_state.bilateral_confirmed
            and self.data.time - self.grasp_state.last_bilateral_time
            <= self.config.grasp_loss_seconds
        )

    def _update_rigid_motion_suspension_state(self) -> None:
        # Surface drive stays active during grasp, gated per node by table support.
        self.rigid_motion_suspended = False
    def _update_physical_grasp_state(self, gripper_closed: bool) -> None:
        """Physical evidence controls state; commands only annotate release intent."""
        state = self.grasp_state
        if state is not None:
            if not gripper_closed and state.open_intent_time is None:
                state.open_intent_time = float(self.data.time)
                state.open_intent_aperture = self.finger_aperture
                state.open_intent_during_contact_loss = state.lost_contact_time > 0.0
            if not self._physical_grasp_geometry_valid():
                self._clear_grasp_with_reason("physical_grasp_geometry_lost")
                return

        candidate = self._physical_grasp_candidate()
        timestep = float(self.model.opt.timestep)
        if candidate is None:
            if self.grasp_state is None:
                return
            # 首次确认仍要求两侧法向力达到阈值；但确认后的高速动态接触中，
            # 求解器法向力可能短暂低于阈值，而真实碰撞仍同时存在于左右指垫。
            # 这种情况不是滑脱，不能把它累计成“无接触”并清除抓取状态。
            center_index = self.cable_index[self.grasp_state.body_id]
            radius = self.config.confirmed_grasp_contact_index_radius
            raw_pairs = [
                (body_id, finger_id)
                for body_id, finger_id in self._finger_body_contact_pairs()
                if (
                    abs(self.cable_index[body_id] - center_index) <= radius
                )
            ]
            raw_fingers = {finger for _, finger in raw_pairs}
            raw_bilateral = (
                self.left_finger_id in raw_fingers
                and self.right_finger_id in raw_fingers
            )
            if self.grasp_state.bilateral_confirmed and raw_bilateral:
                self.grasp_state.last_bilateral_time = float(self.data.time)
                self.grasp_state.lost_contact_time = 0.0
                if gripper_closed:
                    self.grasp_state.open_intent_time = None
                    self.grasp_state.open_intent_aperture = None
                    self.grasp_state.open_intent_during_contact_loss = False
                return
            self.grasp_state.lost_contact_time += timestep
            if (
                (
                    not self.grasp_state.bilateral_confirmed
                    and self.grasp_state.lost_contact_time
                    >= self.config.grasp_candidate_gap_seconds
                )
                or (
                    self.grasp_state.bilateral_confirmed
                    and self.grasp_state.lost_contact_time
                    >= self.config.grasp_loss_seconds
                )
            ):
                self._clear_grasp_with_reason("lost_physical_pad_contact")
            return

        body_id = candidate
        self.ever_bilateral_candidate = True
        if self.grasp_state is None:
            self.grasp_state = GraspState(
                body_id=body_id,
                candidate_time=float(self.data.time),
                bilateral_confirmed=False,
                last_bilateral_time=float(self.data.time),
                lost_contact_time=0.0,
            )
            return

        state = self.grasp_state
        # 线缆可以在高摩擦指垫间发生有限滑动；只要双侧真实接触仍在，就更新当前段。
        state.body_id = body_id
        state.last_bilateral_time = float(self.data.time)
        state.lost_contact_time = 0.0
        if gripper_closed:
            state.open_intent_time = None
            state.open_intent_aperture = None
            state.open_intent_during_contact_loss = False
        if (
            not state.bilateral_confirmed
            and self.data.time - state.candidate_time >= self.config.grasp_confirm_seconds
        ):
            state.bilateral_confirmed = True
            self.last_grasped_body_id = state.body_id
            self.ever_confirmed_grasp = True

    def _physical_grasp_candidate(
        self,
    ) -> int | None:
        candidates = self._physical_grasp_candidates()
        return candidates[0] if candidates else None

    def _physical_grasp_candidates(self) -> list[int]:
        """查找当前被两侧内指垫真实夹紧的局部线段。"""
        samples = self._pad_contact_samples()
        if not samples:
            return []

        contacted_bodies = {body_id for body_id, _, _ in samples}
        candidates: list[tuple[float, int]] = []
        radius = self.config.grasp_contact_index_radius
        for body_id in contacted_bodies:
            index = self.cable_index[body_id]
            neighborhood = set(self.cable_ids[max(0, index - radius):index + radius + 1])
            left_force = sum(
                force for cable, finger, force in samples
                if cable in neighborhood and finger == self.left_finger_id
            )
            right_force = sum(
                force for cable, finger, force in samples
                if cable in neighborhood and finger == self.right_finger_id
            )
            if (
                left_force < self.config.min_pad_normal_force
                or right_force < self.config.min_pad_normal_force
            ):
                continue
            local_bodies = [cable for cable in contacted_bodies if cable in neighborhood]
            center_body = min(
                local_bodies,
                key=lambda cable: np.linalg.norm(
                    self.data.xpos[cable] - self.pad_center_position
                ),
            )
            distance = float(np.linalg.norm(
                self.data.xpos[center_body] - self.pad_center_position
            ))
            if distance <= self.config.max_pad_distance:
                candidates.append((distance, center_body))
        return [body for _, body in sorted(set(candidates))]

    def _update_material_grasp_states(self) -> None:
        """Track each held material strand independently for target scoring."""
        now = float(self.data.time)
        timestep = float(self.model.opt.timestep)
        radius = self.config.grasp_contact_index_radius
        pending = list(self._physical_grasp_candidates())
        pairs = self._finger_body_contact_pairs()
        states = []
        for state in self._material_grasp_states or []:
            index = self.cable_index[state.body_id]
            if np.linalg.norm(self.data.xpos[state.body_id] - self.pad_center_position) > 1.5 * self.config.max_pad_distance:
                continue
            neighbors = [body for body in pending
                         if abs(self.cable_index[body] - index) <= radius]
            if neighbors:
                body = min(neighbors, key=lambda b: (abs(self.cable_index[b] - index), b))
                pending.remove(body)
                state.body_id = body
                state.last_bilateral_time = now
                state.lost_contact_time = 0.0
                if now - state.candidate_time + 1e-12 >= self.config.grasp_confirm_seconds:
                    state.bilateral_confirmed = True
            else:
                fingers = {finger for body, finger in pairs
                           if abs(self.cable_index[body] - index) <= self.config.confirmed_grasp_contact_index_radius}
                if state.bilateral_confirmed and {self.left_finger_id, self.right_finger_id} <= fingers:
                    state.last_bilateral_time = now
                    state.lost_contact_time = 0.0
                else:
                    state.lost_contact_time += timestep
                    limit = (self.config.grasp_loss_seconds if state.bilateral_confirmed
                             else self.config.grasp_candidate_gap_seconds)
                    if state.lost_contact_time + 1e-12 >= limit:
                        continue
            states.append(state)
        states.extend(GraspState(body, now, False, now, 0.0) for body in pending)
        self._material_grasp_states = states

    def confirmed_grasp_body_ids(self) -> tuple[int, ...]:
        """All confirmed strands within the task's retention distance."""
        if self._material_grasp_states is None:
            return (self.grasp_state.body_id,) if self.grasp_confirmed else ()
        now = float(self.data.time)
        return tuple(sorted({state.body_id for state in self._material_grasp_states
                             if state.bilateral_confirmed
                             and now - state.last_bilateral_time <= self.config.grasp_loss_seconds
                             and np.linalg.norm(self.data.xpos[state.body_id] - self.pad_center_position)
                             <= self.config.max_pad_distance}))

    def _physical_grasp_geometry_valid(self) -> bool:
        if self.grasp_state is None:
            return False
        return bool(
            self._current_grasp_error() <= 1.5 * self.config.max_pad_distance
        )

    def _grasp_has_bilateral_pad_contact(self) -> bool:
        """Require pad contacts near the held material segment, on one object."""
        if self.grasp_state is None:
            return False
        center = self.cable_index[self.grasp_state.body_id]
        fingers = {
            finger for body, finger in self._finger_contact_pairs()
            if abs(self.cable_index[body] - center)
            <= self.config.confirmed_grasp_contact_index_radius
        }
        return self.left_finger_id in fingers and self.right_finger_id in fingers

    def _success_qualification(self, gripper_closed: bool) -> bool:
        """Confirmed holding tolerates the existing contact-loss grace.

        Distance invalidates holding immediately. A transient
        missing solver contact does not reset task retention while the physical
        grasp remains confirmed; the raw-contact timer is an RL diagnostic.
        """

        if self.config.public_success_version == PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION:
            return self._success_height_qualified()

        if (
            self.grasp_state is None
            or not self.grasp_confirmed
            or not self._physical_grasp_geometry_valid()
        ):
            return False
        body_id = self.grasp_state.body_id
        cable_z = self.data.xpos[self.cable_ids, 2]
        lifted_fraction = float(np.mean(cable_z > 0.055))
        distance = float(np.linalg.norm(
            self.data.xpos[body_id] - self.pad_center_position
        ))
        return (
            self.data.xpos[body_id, 2] > 0.14
            and lifted_fraction >= 0.18
            and distance <= 1.5 * self.config.max_pad_distance
        )

    def _success_lift_geometry(self) -> tuple[float, float]:
        """Return the target cable's highest world z and lifted-node fraction."""
        cable_z = self.data.xpos[self.cable_ids, 2]
        return float(np.max(cable_z)), float(np.mean(cable_z > 0.055))

    def _success_height_qualified(self) -> bool:
        highest_node_z, lifted_fraction = self._success_lift_geometry()
        return highest_node_z > 0.14 and lifted_fraction >= 0.18

    def _clear_grasp_with_reason(
        self,
        reason: str,
    ) -> None:
        """清除抓取状态，同时冻结清除前的诊断数据。"""
        if self.grasp_state is None:
            return
        state = self.grasp_state
        all_pairs = self._finger_body_contact_pairs()
        grasp_error = self._current_grasp_error()
        contacting_fingers = {finger for _, finger in all_pairs}
        unique_nodes = {body for body, _ in all_pairs}
        if reason == "gripper_command_open":
            # 若张爪前接触已经连续丢失，因果无法诚实地归为“策略主动放掉”；
            # 单独保留歧义类，避免系统性低估环境外力/物理滑脱的影响。
            causal_class = (
                "open_during_contact_loss"
                if state.lost_contact_time > 0.0
                else "active_open"
            )
        elif reason in ("lost_physical_pad_contact", "physical_grasp_geometry_lost"):
            # Classification follows a real loss. OPEN alone never creates one.
            if state.open_intent_time is not None:
                physically_opened = bool(
                    state.open_intent_aperture is not None
                    and self.finger_aperture > state.open_intent_aperture + 1e-6
                )
                causal_class = (
                    "active_open"
                    if physically_opened and not state.open_intent_during_contact_loss
                    else "open_during_contact_loss"
                )
            else:
                causal_class = "physical_slip"
        else:
            causal_class = "other"
        self.last_grasp_break = {
            "reason": reason,
            "causal_class": causal_class,
            "time": float(self.data.time),
            "bilateral_confirmed": bool(state.bilateral_confirmed),
            "raw_contact_count": len(all_pairs),
            "unique_contact_nodes": len(unique_nodes),
            "contacting_finger_count": len(contacting_fingers),
            "lost_bilateral_seconds": max(
                0.0, float(self.data.time - state.last_bilateral_time)
            ),
            "no_contact_time": float(state.lost_contact_time),
            "grasp_error": float(grasp_error),
            "finger_aperture": self.finger_aperture,
            "gripper_ctrl": float(self.data.ctrl[self.gripper_actuator_id]),
            "open_intent_time": state.open_intent_time,
            "open_intent_aperture": state.open_intent_aperture,
            "open_intent_during_contact_loss": state.open_intent_during_contact_loss,
            "ever_success": bool(self.ever_success),
            "success_hold": float(self.success_hold),
        }
        self.grasp_break_history.append(self.last_grasp_break.copy())
        self.grasp_state = None

    # -------------------------------------------------------------------------
    # 4. 线缆运动与环境扰动核心逻辑
    # -------------------------------------------------------------------------

    @staticmethod
    def _planar_rotation(angle: float) -> np.ndarray:
        """返回供行向量右乘的二维旋转矩阵。"""

        cosine = math.cos(angle)
        sine = math.sin(angle)
        return np.array([[cosine, sine], [-sine, cosine]])

    def _sample_initial_tangents(self, randomize: bool) -> np.ndarray:

        segment_s = np.linspace(0., 1., len(self.cable_ids) - 1)
        if not randomize:
            family = "c"
            tangents = math.radians(55.0) * (segment_s - 0.5)
            rotation_sign = 1.0
        else:
            family = str(self.rng.choice(("c", "s", "spline")))
            curve_sign = float(self.rng.choice((-1.0, 1.0)))
            if family == "c":
                amplitude = math.radians(self.rng.uniform(42.0, 70.0))
                tangents = curve_sign * amplitude * (segment_s - 0.5)
            elif family == "s":
                amplitude = math.radians(self.rng.uniform(24.0, 40.0))
                tangents = curve_sign * amplitude * np.sin(
                    2.0 * math.pi * segment_s
                )
            else:
                first = self.rng.uniform(0.55, 1.0)
                second = self.rng.uniform(-0.45, 0.45)
                phase = self.rng.uniform(-0.6, 0.6)
                tangents = (
                    first * np.sin(math.pi * segment_s + phase)
                    + second * np.sin(2.0 * math.pi * segment_s - phase)
                )
                tangents -= tangents.mean()
                maximum = float(np.max(np.abs(tangents)))
                tangents *= math.radians(self.rng.uniform(30.0, 46.0)) / maximum
                tangents *= curve_sign
            rotation_sign = float(self.rng.choice((-1.0, 1.0)))

        if self._initial_rigid_yaw_deg is not None:
            tangents = tangents + math.radians(self._initial_rigid_yaw_deg)
        self._rigid_initial_shape_family = family
        self._rigid_motion_rotation_sign = rotation_sign
        self._rigid_initial_tangent_angles[:tangents.size] = tangents
        return tangents

    def _set_curved_initial_shape(
        self,
        *,
        desired_com_xy: np.ndarray,
        randomize: bool,
        check_rigid_motion_sweep: bool,
        tangents_override: np.ndarray | None = None,
    ) -> None:
        """Reconstruct planar bend angles and place the cable within the table."""
        ids = np.asarray(self.cable_ids, dtype=int)
        if tangents_override is None:
            tangents = self._sample_initial_tangents(randomize)
        else:
            tangents = np.asarray(tangents_override, dtype=float)
            if tangents.shape != (ids.size - 1,):
                raise ValueError(
                    "tangents_override must contain node_count-1 angles, "
                    f"got {tangents.shape}"
                )
            if check_rigid_motion_sweep:
                # Snapshot sampling uses an independent RNG. Consume the same
                # preset-shape draws as the simple-shape counterpart so paired
                # seeds retain its rotation direction and subsequent RNG state.
                self._sample_initial_tangents(randomize)
            self._rigid_initial_shape_family = "bank"
            if not check_rigid_motion_sweep:
                self._rigid_motion_rotation_sign = 1.
            self._rigid_initial_tangent_angles[:tangents.size] = tangents
        root_quaternion = self.data.qpos[self.cable_free_qadr + 3:self.cable_free_qadr + 7]
        root_quaternion[:] = [
            math.cos(0.5 * tangents[0]), 0.0, 0.0,
            math.sin(0.5 * tangents[0]),
        ]
        for index, qpos_address in enumerate(self.cable_ball_qadr):
            angle = (
                tangents[index + 1] - tangents[index]
                if index + 1 < tangents.size
                else 0.0
            )
            self.data.qpos[qpos_address:qpos_address + 4] = [
                math.cos(0.5 * angle), 0.0, 0.0, math.sin(0.5 * angle),
            ]
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)

        current_xy = self.data.xpos[ids, :2]
        current_com = np.average(current_xy, axis=0, weights=self.cable_mass)
        relative = current_xy - current_com
        margin = self.cable_radius + 0.01
        minimum_offset = np.full(2, math.inf)
        maximum_offset = np.full(2, -math.inf)
        if check_rigid_motion_sweep:
            duration = self._rigid_motion_duration()
            for time_value in np.linspace(
                self.config.rigid_motion_start_time,
                self.config.rigid_motion_start_time + duration,
                101,
            ):
                path = self._rigid_motion_target(float(time_value))
                swept = path + relative
                minimum_offset = np.minimum(minimum_offset, swept.min(axis=0))
                maximum_offset = np.maximum(maximum_offset, swept.max(axis=0))
        else:
            minimum_offset[:] = relative.min(axis=0)
            maximum_offset[:] = relative.max(axis=0)

        feasible_min = self.table_xy_min + margin - minimum_offset
        feasible_max = self.table_xy_max - margin - maximum_offset
        if np.any(feasible_min > feasible_max):
            raise ValueError("sampled curved cable does not fit on the table")
        start_com = np.clip(desired_com_xy, feasible_min, feasible_max)
        if check_rigid_motion_sweep and not math.isclose(
            float(start_com[1]), self._l1_spawn_y(), abs_tol=1e-12
        ):
            raise ValueError(
                "sampled L1/L2 curve does not fit the Y sweep on the table"
            )
        self.initial_cable_translation[:] += start_com - desired_com_xy
        self.data.qpos[
            self.cable_free_qadr:self.cable_free_qadr + 2
        ] += start_com - current_com
        self.data.qvel[
            self.cable_free_dadr:self.cable_free_dadr + 6
        ] = 0.0
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)

    def _check_directed_spawn(self) -> None:
        points = self.data.xpos[self.cable_ids, :2]
        if np.any(points < self.table_xy_min + self.cable_radius) or np.any(
            points > self.table_xy_max - self.cable_radius
        ):
            raise ValueError("The early-start cable does not fit on the tabletop")

    def _settle_internal_bend_shape(self, seconds: float) -> None:
        """Prepare bend modes in the same isolated model for both robots."""
        model = self._shape_settling_model()
        data = mujoco.MjData(model)
        data.qpos[:] = self.data.qpos[self.cable_free_qadr:]
        steps = round(seconds / model.opt.timestep)
        wave = self._single_bend_wave
        if wave is None:
            mujoco.mj_step(model, data, nstep=steps)
        else:
            target = wave.target_bends(0.)
            addresses = np.asarray(self.cable_ball_qadr) - self.cable_free_qadr
            dofs = self._single_bend_angle_dofs - self.cable_free_dadr
            rotvec = np.empty(3)
            angles = np.empty(len(addresses))
            for _ in range(steps):
                for i, address in enumerate(addresses):
                    mujoco.mju_quat2Vel(rotvec, data.qpos[address:address + 4], 1.)
                    angles[i] = rotvec[2]
                torque = wave.angle_stiffness_nm_per_rad * (target - angles)
                torque -= wave.angle_damping_nm_s_per_rad * data.qvel[dofs]
                limit = wave.angle_torque_limit_nm
                data.qfrc_applied[dofs] = np.clip(torque, -limit, limit)
                mujoco.mj_step(model, data)
        self.data.qpos[self.cable_free_qadr:] = data.qpos

    def _shape_settling_model(self) -> mujoco.MjModel:
        model = getattr(self, "_cable_only_model", None)
        if model is None:
            model = self._load_model(self.config, cable_only=True)
            self._cable_only_model = model
        return model

    def _apply_local_bend_torques(self, torques: np.ndarray) -> None:
        self._internal_bend_torque_rms = float(np.sqrt(np.mean(np.square(torques))))
        # Read the current child axes before the next physics step.
        mujoco.mj_kinematics(self.model, self.data)
        axis = self.data.xmat[self.cable_ids[1:]].reshape(-1, 3, 3)[:, :, 2]
        torque_world = torques[:, None] * axis
        self.data.xfrc_applied[self.cable_ids[:-1], 3:] -= torque_world
        self.data.xfrc_applied[self.cable_ids[1:], 3:] += torque_world

    def _apply_single_bend_feedback(self, time_s: float) -> None:
        wave = self._single_bend_wave
        dofs = self._single_bend_angle_dofs
        for index, address in enumerate(self.cable_ball_qadr):
            mujoco.mju_quat2Vel(self._single_bend_rotvec, self.data.qpos[address:address + 4], 1.)
            self._single_bend_angles[index] = self._single_bend_rotvec[2]
        error = wave.target_bends(time_s) - self._single_bend_angles
        torque = wave.angle_stiffness_nm_per_rad * error - wave.angle_damping_nm_s_per_rad * self.data.qvel[dofs]
        applied = np.clip(torque, -wave.angle_torque_limit_nm, wave.angle_torque_limit_nm)
        self.data.qfrc_applied[dofs] = applied
        self._internal_bend_torque_rms = float(np.sqrt(np.mean(np.square(applied))))

    def _apply_single_bend_wave(self) -> None:
        self._apply_single_bend_feedback(float(self.data.time))
        self._last_ungated_scene_force[:] = 0.
        self._apply_bend_sector_restoration()

    def _apply_bend_sector_restoration(self) -> None:
        positions = self.data.xipos[self.cable_ids]
        center = self._single_bend_weights @ positions
        table_z = self.data.geom_xpos[self.table_geom_id, 2] + self.model.geom_size[self.table_geom_id, 2]
        wave = two_wave_drive.SingleBendWave
        if self.rigid_motion_suspended or self.grasp_confirmed:
            self._single_bend_release_reason = "confirmed_grasp"
            return
        if center[2] > table_z + wave.center_release_height_m:
            self._single_bend_release_reason = "lift"
            return
        grounded = self._surface_table_support_mask()
        if not np.any(grounded):
            self._single_bend_release_reason = "airborne"
            return
        self._single_bend_release_reason = None
        ids = np.asarray(self.cable_ids)
        velocity = (self._single_bend_weights @ self._cable_world_linear_velocities(ids))[:2]
        target = bounded_random_walk.inward_velocity(
            np.zeros(2), bounded_random_walk.sector_boundaries(center[:2]),
        )
        # Only restore when approaching a boundary. Apply a mass-weighted net
        # force on the grounded subset without imposing any node's shape.
        if not np.any(target):
            return
        force = wave.center_damping_ns_per_m * (target - velocity)
        force *= min(1., wave.center_force_limit_n / max(1e-12, float(np.linalg.norm(force))))
        weights = self._single_bend_weights[grounded]
        forces = weights[:, None] / weights.sum() * force
        self._last_ungated_scene_force[grounded, :2] = forces
        self.data.xfrc_applied[ids[grounded], :2] += forces

    def _apply_cable_disturbance(self) -> None:
        self._internal_bend_torque_rms = 0.
        if self._single_bend_wave is not None:
            self._apply_single_bend_wave()
            return
        if self._two_wave_phases is not None:
            self._apply_local_bend_torques(two_wave_drive.joint_torques(
                self._joint_material_s, float(self.data.time), self._two_wave_phases,
                torque_nm=self.config.two_wave_torque_nm, frequencies_hz=self.config.two_wave_frequencies_hz,
            ))
        if self.config.motion_mode == "shape":
            self._last_ungated_scene_force[:] = 0.
            self._apply_bend_sector_restoration()
        elif self._uses_surface_drive:
            self._apply_surface_velocity_drive()

    @property
    def _uses_surface_drive(self) -> bool:
        return self.config.motion_mode in {"rigid", "combined"}

    def _surface_table_support_mask(self) -> np.ndarray:
        """Use collision geometry height, independent of sparse contact pairs.

        The lowest point of each capsule includes its radius and orientation.
        A segment near the tabletop keeps its drive even without a contact pair.
        Only this experimental controller uses the hysteretic support state.
        """
        from .surface_drive import table_support_mask

        table = self.table_geom_id
        rotation = self.data.geom_xmat[table].reshape(3, 3)
        local_centers = (self.data.geom_xpos[self.cable_geom_ids]
                         - self.data.geom_xpos[table]) @ rotation
        capsule_axes = self.data.geom_xmat[self.cable_geom_ids].reshape(-1, 3, 3)[:, :, 2] @ rotation
        radii = self.model.geom_size[self.cable_geom_ids, 0]
        extents = np.abs(capsule_axes) * self._surface_geom_half_lengths[:, None] + radii[:, None]
        gaps = local_centers[:, 2] - extents[:, 2] - self.model.geom_size[table, 2]
        # A low segment outside the tabletop must not acquire conveyor drive.
        overlaps_table = np.all(
            np.abs(local_centers[:, :2]) <= self.model.geom_size[table, :2] + extents[:, :2], axis=1
        )
        gaps = np.where(overlaps_table, gaps, np.inf)
        self._surface_table_gaps[:] = np.inf
        np.minimum.at(self._surface_table_gaps, self._surface_geom_nodes, gaps)
        self._surface_supported[:] = table_support_mask(self._surface_table_gaps, self._surface_supported)
        return self._surface_supported.copy()

    def _cable_world_linear_velocities(self, ids: np.ndarray) -> np.ndarray:
        # MuJoCo cvel is at the root subtree COM; mjOBJ_BODY uses xipos.
        spatial = self.data.cvel[ids]
        origins = self.data.xipos[ids] - self.data.subtree_com[self.model.body_rootid[ids]]
        return spatial[:, 3:] + np.cross(spatial[:, :3], origins)

    def _apply_surface_velocity_drive(self) -> None:
        from .surface_drive import surface_accelerations
        grounded = self._surface_table_support_mask()
        if self.rigid_motion_suspended:
            grounded[:] = False
        self._surface_grounded[:] = grounded
        positions = self.data.xpos[self.cable_ids]
        velocities = np.zeros_like(positions)
        velocities[grounded] = self._cable_world_linear_velocities(np.asarray(self.cable_ids)[grounded])
        target_velocity = np.zeros(2)
        target_rate = target_alpha = 0.
        velocity_gain = self.config.rigid_velocity_gain
        yaw_gain = 9.
        if self._bounded_walk is not None:
            target_velocity, target_rate, target_alpha = self._bounded_walk.at_time(float(self.data.time))
            if np.any(grounded):
                center = np.average(positions[grounded, :2], axis=0, weights=self.cable_mass[grounded])
                target_velocity = bounded_random_walk.inward_velocity(
                    target_velocity, bounded_random_walk.sector_boundaries(center),
                )
                table_limits = tuple(bounded_random_walk.table_boundaries(
                    positions[:, :2], self.table_xy_min + self.cable_radius,
                    self.table_xy_max - self.cable_radius,
                ))
                target_velocity = bounded_random_walk.inward_velocity(target_velocity, table_limits)
                spin_scale = float(np.clip(min(clearance / margin for clearance, _, margin in table_limits), 0., 1.))
                target_rate *= spin_scale
                target_alpha *= spin_scale
        elif self.data.time >= self.config.rigid_motion_start_time:
            target_velocity = np.array([0., self._rigid_motion_speed()])
        use_shape_hold = self.config.motion_mode == "rigid"
        translation, rotation, hold = surface_accelerations(
            positions, velocities, self.cable_mass, grounded, target_velocity, target_rate,
            velocity_gain=velocity_gain, max_acceleration=self.config.rigid_translation_max_acceleration,
            yaw_velocity_gain=yaw_gain, yaw_feedforward=target_alpha,
            reference=self._rigid_reference_xy if use_shape_hold else None,
            shape_stiffness=self.config.rigid_shape_stiffness, shape_damping=self.config.rigid_shape_damping,
            max_shape_acceleration=self.config.rigid_shape_max_acceleration,
        )
        rigid_force = self.cable_mass[:, None]*(translation+rotation+hold)
        self._last_ungated_rigid_force[:] = rigid_force
        self._last_ungated_scene_force[:] = rigid_force
        self.data.xfrc_applied[self.cable_ids, :3] += self._last_ungated_scene_force
        self._last_rigid_translation_acceleration[:] = translation
        self._last_rigid_rotation_acceleration[:] = rotation
        self._last_rigid_shape_hold_acceleration[:] = hold

    def _rigid_motion_speed(self) -> float:
        return self.config.rigid_motion_nominal_speed

    def _rigid_motion_target(self, time_value: float) -> np.ndarray:
        """Return the nominal directed COM displacement."""

        elapsed = max(0.0, float(time_value) - self.config.rigid_motion_start_time)
        speed = self._rigid_motion_speed()
        return np.array([0., min(speed * elapsed, self._l1_travel())])

    def _rigid_motion_duration(self) -> float:
        return self._l1_travel() / self._rigid_motion_speed()

    @property
    def rigid_motion_nominal_finished(self) -> bool:
        return bool(
            self._uses_directed_motion
            and self.data.time
            >= self.config.rigid_motion_start_time + self._rigid_motion_duration()
        )

    @property
    def rigid_motion_com_y(self) -> float:
        return float(np.average(
            self.data.xpos[self.cable_ids, 1], weights=self.cable_mass,
        ))

    @property
    def rigid_motion_finished(self) -> bool:
        """Return whether the directed cable COM crossed the exit line."""
        return bool(
            self._uses_directed_motion
            and self.rigid_motion_com_y >= self.config.rigid_motion_exit_y
        )

    @property
    def hand_position(self) -> np.ndarray:
        """返回实际两指夹持中心的世界坐标。"""
        rotation = self.data.xmat[self.hand_id].reshape(3, 3)
        return self.data.xpos[self.hand_id] + rotation @ self.GRASP_CENTER_LOCAL

    @property
    def finger_aperture(self) -> float:
        """Return the physical jaw opening in metres.

        Panda exposes two positive finger positions.  NERO exposes one positive
        and one negative slide position linked by an equality constraint, so
        summing absolute values gives the same physical opening convention.
        """

        positions = self.data.qpos[self.finger_qpos_adr]
        if self.robot == "nero":
            return float(np.sum(np.abs(positions)))
        return float(np.sum(positions))

    @property
    def gripper_open_ctrl(self) -> float:
        """Command value corresponding to the selected robot's open jaws."""

        ctrl_range = self.model.actuator_ctrlrange[self.gripper_actuator_id]
        return float(np.clip(
            self.robot_spec.gripper_open_ctrl, ctrl_range[0], ctrl_range[1]
        ))

    @property
    def gripper_closed_ctrl(self) -> float:
        """Command value corresponding to the selected robot's closed jaws."""

        return float(self.model.actuator_ctrlrange[self.gripper_actuator_id, 0])

    def vertical_grasp_rotation(self) -> np.ndarray:
        """Return a rotation with the robot's jaw axes in the task convention."""

        closing = self.gripper_closing_axis_local
        approach = self.gripper_approach_axis_local
        longitudinal = np.cross(closing, approach)
        target_closing = np.array([0.0, 1.0, 0.0])
        target_approach = np.array([0.0, 0.0, -1.0])
        target_longitudinal = np.cross(target_closing, target_approach)
        local_basis = np.column_stack((longitudinal, closing, approach))
        target_basis = np.column_stack((
            target_longitudinal, target_closing, target_approach,
        ))
        return target_basis @ local_basis.T

    @property
    def pad_center_position(self) -> np.ndarray:
        """返回两块主内指垫之间的几何中心，与IK控制点完全相同。"""
        return self.hand_position

    def body_linear_velocity(self, body_id: int) -> np.ndarray:
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0
        )
        return velocity[3:].copy()

    def target_position(self) -> np.ndarray:
        return self.data.xpos[self.target_body_id].copy()

    def target_velocity(self) -> np.ndarray:
        return self.body_linear_velocity(self.target_body_id)

    def finger_contacts(self, cable_body: int | None = None) -> list[int]:
        return [body for body, _ in self._finger_contact_pairs(cable_body)]

    def finger_normal_forces(self) -> dict[int, float]:
        """汇总当前线缆对左右内指垫的法向力，单位N。"""
        result = {self.left_finger_id: 0.0, self.right_finger_id: 0.0}
        for _, finger_id, normal_force in self._pad_contact_samples():
            result[finger_id] += normal_force
        return result

    # -------------------------------------------------------------------------
    # 6. 底层接触、几何与模型工具
    # -------------------------------------------------------------------------

    def _current_grasp_error(self) -> float:
        if self.grasp_state is None:
            return math.inf
        return float(np.linalg.norm(
            self.data.xpos[self.grasp_state.body_id] - self.pad_center_position
        ))
    def _pad_contact_samples(self) -> list[tuple[int, int, float]]:
        """读取真实内指垫接触及其法向力，不修改任何物理状态。"""
        if self._pad_contact_cache_active and self._pad_contact_cache is not None:
            return self._pad_contact_cache.copy()
        samples = self._compute_pad_contact_samples()
        if self._pad_contact_cache_active:
            self._pad_contact_cache = samples.copy()
        return samples

    def _invalidate_contact_cache(self) -> None:
        self._pad_contact_cache = None

    def _compute_pad_contact_samples(self) -> list[tuple[int, int, float]]:
        samples: list[tuple[int, int, float]] = []
        contact_force = np.zeros(6)
        for contact_id, contact in enumerate(self.data.contact[:self.data.ncon]):
            pad_geom = None
            cable_body = None
            if contact.geom1 in self.pad_geom_ids:
                other_body = int(self.model.geom_bodyid[contact.geom2])
                if other_body in self.cable_set:
                    pad_geom, cable_body = int(contact.geom1), other_body
            elif contact.geom2 in self.pad_geom_ids:
                other_body = int(self.model.geom_bodyid[contact.geom1])
                if other_body in self.cable_set:
                    pad_geom, cable_body = int(contact.geom2), other_body
            if pad_geom is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, contact_id, contact_force)
            finger_id = int(self.model.geom_bodyid[pad_geom])
            samples.append((
                cable_body,
                finger_id,
                max(0.0, float(contact_force[0])),
            ))
        return samples
    def _finger_contact_pairs(self, cable_body: int | None = None) -> list[tuple[int, int]]:
        """返回内指垫box与线缆的（线缆body，手指body）接触。"""
        return [
            (body_id, finger_id)
            for body_id, finger_id, _ in self._pad_contact_samples()
            if cable_body is None or body_id == cable_body
        ]

    def _finger_body_contact_pairs(
        self, cable_body: int | None = None,
    ) -> list[tuple[int, int]]:
        """Return cable contacts with any collidable surface of either finger.

        Initial grasp confirmation deliberately remains pad-only. This broader
        contact set is used only after bilateral confirmation so a cable that
        shifts from the inner pads while remaining trapped between both finger
        bodies is not mislabeled as a physical slip.
        """

        pairs: list[tuple[int, int]] = []
        for contact in self.data.contact[:self.data.ncon]:
            finger_geom = None
            contacted_cable = None
            if contact.geom1 in self.finger_collision_geom_ids:
                other_body = int(self.model.geom_bodyid[contact.geom2])
                if other_body in self.cable_set:
                    finger_geom, contacted_cable = int(contact.geom1), other_body
            elif contact.geom2 in self.finger_collision_geom_ids:
                other_body = int(self.model.geom_bodyid[contact.geom1])
                if other_body in self.cable_set:
                    finger_geom, contacted_cable = int(contact.geom2), other_body
            if finger_geom is None:
                continue
            if cable_body is not None and contacted_cable != cable_body:
                continue
            pairs.append((
                contacted_cable,
                int(self.model.geom_bodyid[finger_geom]),
            ))
        return pairs
    @staticmethod
    def _load_model(
        config: EnvConfig, *, cable_only: bool = False,
    ) -> mujoco.MjModel:
        # The wheel uses platform-specific library names (.dll/.so/.dylib).
        # Loading the whole bundled plugin directory avoids encoding any one OS.
        plugin_dir = Path(mujoco.__file__).resolve().parent / "plugin"
        if not plugin_dir.is_dir():
            raise FileNotFoundError(
                f"MuJoCo bundled plugin directory was not found: {plugin_dir}"
            )
        mujoco.mj_loadAllPluginLibraries(str(plugin_dir))

        from .cable_discretization import spaced_cable_xml

        scene_xml = spaced_cable_xml(XML_PATH.read_text(), .8 * config.cable_length_scale)
        if cable_only:
            spec = mujoco.MjSpec.from_string(scene_xml, include={"robot.xml": b"<mujoco><worldbody/></mujoco>"})
        else:
            selected_robot = execution_robot_spec(config)
            if not selected_robot.xml_path.is_file():
                raise FileNotFoundError(
                    f"Repository-owned robot definition is missing: {selected_robot.xml_path}"
                )
            if selected_robot.name == "panda":
                robot_assets = _panda_assets(str(resolve_menagerie_panda_dir()))
            else:
                if selected_robot.asset_dir is None or not selected_robot.asset_dir.is_dir():
                    raise FileNotFoundError(f"Robot mesh assets not found: {selected_robot.asset_dir}")
                robot_assets = _robot_assets(str(selected_robot.asset_dir))
            spec = mujoco.MjSpec.from_string(
                scene_xml, include={"robot.xml": selected_robot.xml_path.read_bytes()}, assets=robot_assets,
            )
            base_body = next(body for body in spec.bodies if body.name == selected_robot.base_body_name)
            base_body.pos[:] += selected_robot.base_offset
        table = next(geom for geom in spec.geoms if geom.name == "table")
        table.size[:2] = config.table_half_size
        for geom in list(spec.geoms):
            if geom.name == "table_edge":
                spec.delete(geom)
        spec.stat.extent = max(float(spec.stat.extent), 1.80)

        if config.dynamicvla_cameras_enabled and not cable_only:
            # The yellow cable_marker is a scripted-policy debug aid, not part
            # of DOM observations. Hide it from the zero-shot visual input so
            # the model cannot mistake it for a trained fruit category.
            marker = next(site for site in spec.sites if site.name == "cable_marker")
            marker.rgba[3] = 0.0

            # DOM's fixed camera is expressed in the Panda base frame. This
            # project's Panda base coincides with the MuJoCo world frame.
            opst_camera = spec.worldbody.add_camera()
            opst_camera.name = config.dynamicvla_opst_camera_name
            opst_camera.pos[:] = config.dynamicvla_opst_camera_pos
            opst_camera.quat[:] = config.dynamicvla_opst_camera_quat
            opst_camera.fovy = config.dynamicvla_camera_fovy
            opst_camera.resolution[:] = (
                config.dynamicvla_camera_width,
                config.dynamicvla_camera_height,
            )

            # DynamicVLA attaches its wrist camera directly to the selected TCP body.
            # Isaac Lab and MuJoCo both use an OpenGL optical convention here
            # (camera looks along local -Z), so no extra axis conversion is
            # required for this body-local pose.
            hand_spec = next(
                body for body in spec.bodies
                if body.name == selected_robot.hand_body_name
            )
            wrist_camera = hand_spec.add_camera()
            wrist_camera.name = config.dynamicvla_wrist_camera_name
            wrist_camera.pos[:] = config.dynamicvla_wrist_camera_pos
            wrist_camera.quat[:] = config.dynamicvla_wrist_camera_quat
            wrist_camera.fovy = config.dynamicvla_camera_fovy
            wrist_camera.resolution[:] = (
                config.dynamicvla_camera_width,
                config.dynamicvla_camera_height,
            )

        for geom in spec.geoms:
            if geom.name.startswith("cableG"):
                geom.density *= config.cable_density_scale
                geom.friction[:] *= config.cable_friction_scale
        for joint in spec.joints:
            if joint.name.startswith("cableJ_") and joint.name != "cableJ_first":
                # MjSpec exposes scalar joint damping in some MuJoCo releases
                # and an array-like value in others; in-place scalar scaling
                # works for both representations.
                joint.damping *= config.cable_damping_scale
        # 弹性刚度
        for plugin_spec in spec.plugins:
            plugin_config = dict(plugin_spec.config)
            if "bend" not in plugin_config or "twist" not in plugin_config:
                continue
            plugin_config["bend"] = str(
                float(plugin_config["bend"]) * config.cable_stiffness_scale
            )
            plugin_config["twist"] = str(
                float(plugin_config["twist"]) * config.cable_stiffness_scale
            )
            plugin_spec.config = plugin_config

        return spec.compile()

    def _cable_bodies(self) -> list[int]:
        result = [index for index in range(self.model.nbody)
                  if self.model.body(index).name.startswith("cableB")]
        if not result:
            raise RuntimeError("No cable bodies were generated by the composite")
        return result

    def _find_cable_free_qpos_address(self) -> int:
        first_body = self.cable_ids[0]
        for joint_id in range(self.model.njnt):
            if (self.model.jnt_bodyid[joint_id] == first_body and
                    self.model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE):
                return int(self.model.jnt_qposadr[joint_id])
        raise RuntimeError("Cable root free joint was not found")

def rotation_to_quat(rotation: np.ndarray) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.reshape(-1))
    return quat


def quat_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """计算世界坐标系中的小角度姿态误差。"""
    inverse = np.zeros(4)
    mujoco.mju_negQuat(inverse, current)
    delta = np.zeros(4)
    mujoco.mju_mulQuat(delta, desired, inverse)
    if delta[0] < 0:
        delta *= -1
    return 2.0 * delta[1:4]


def point_jacobian(model: mujoco.MjModel, data: mujoco.MjData,
                   body_id: int, local_offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jac_pos, jac_rot, body_id)
    offset_world = data.xmat[body_id].reshape(3, 3) @ local_offset
    jac_pos += np.cross(jac_rot.T, offset_world).T
    return jac_pos, jac_rot
