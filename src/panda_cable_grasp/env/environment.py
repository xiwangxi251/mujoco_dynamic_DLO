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
    MotionRegularity, RIGID_MOTION_START_TIME,
)
from .control import (
    CONTROLLER_PROFILES, IKExecutionCommand, configure_profile, compose_bounded_pd_gravity,
)
from .contact_cache import cached_contact_reads
from .recovery import RecoveryLog, recovery_log
from . import bounded_random_walk, two_wave_drive
from .objects import (
    DeformableSpec,
    LaneDrive,
    build_scene_xml,
    decoration_geoms,
    family_spec,
    gait_template,
    object_assets,
    template_frame_state,
)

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
NERO_AMPLIFIED_KP = (320., 320., 320., 160., 40., 40., 40.)
NERO_AMPLIFIED_KD = (10., 10., 10., 10., 3., 3., 3.)

# v3 resumes only after 40 ms without penetrating gripper/cable contact.
REPLAY_CONTACT_CLEAR_SECONDS = 0.04
REPLAY_OBSTRUCTION_CONFIRM_SECONDS = 0.10
REPLAY_OBSTRUCTION_MIN_SPEED = 0.03
REPLAY_OBSTRUCTION_MAX_PROGRESS = 0.25
REPLAY_OBSTRUCTION_MIN_LAG = 0.005
REPLAY_OBSTRUCTION_CLEARANCE = 0.002
CONTINUOUS_REPLAY_CONTROLLERS = {"continuous_ff_v2", "continuous_ff_v3", "continuous_ff_v4"}
FORCE_REPLAY_CONTROLLER = "force_tape_v5"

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
    """Panda enhanced6 uses the NERO task frame; legacy layouts stay frozen."""
    spec = robot_spec(config.robot)
    if spec.name == "panda" and config.controller_profile in FULL6_CONTROLLER_PROFILES:
        return replace(spec, base_offset=ROBOT_SPECS["nero"].base_offset,
                       # Offline FK calibration to NERO's ready TCP (0.70, 0, 0.25),
                       # approach down, closing axis +Y. No reset-time IK or teleport.
                       ready_arm_qpos=(0.2054665043, -0.5203041084, -0.2175731198,
                                       -2.7928415042, -0.1416166055, 2.2777934374,
                                       -2.2478998178))
    return spec


@lru_cache(maxsize=8)
def _legacy_replay_node_names(source_robot: str, body_ids: tuple[int, ...]) -> tuple[str, ...]:
    """Resolve archived numeric IDs against their declared source robot scene.

    Names must still match every target material node in order; a mere constant
    ID shift or equal node count is insufficient evidence.
    """
    model, _ = CableGraspEnv._load_model(EnvConfig(robot=source_robot))
    if any(i < 0 or i >= model.nbody for i in body_ids):
        raise ValueError('Archived replay node IDs exceed the declared source model')
    return tuple(model.body(i).name for i in body_ids)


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
RIGID_MOTION_ROTATION = math.radians(24.0)
RIGID_MOTION_PROFILES = {
    "rigid_level1_single_pass_v2",
    "rigid_level2_single_pass_v2",
}
# rigid_replay_v1 用轨迹库中单个材料节点的平面轨迹驱动冻结形状的整根线缆，
# 提供与形变场景目标点运动学一致的随机整体运动对照。
REPLAY_MOTION_PROFILE = "rigid_replay_v1"
RIGID_STYLE_PROFILES = RIGID_MOTION_PROFILES | {REPLAY_MOTION_PROFILE, BOUNDED_OU_PROFILE}

# traveling_wave / standing_wave regularity：单模态形状波驱动参数。
# 时间角频率 3.0 rad/s（frequency_scale=1 时周期约 2.1 s）。侧向系数
# RMS 与 quasiperiodic 分支四模态叠加的 RMS 相当（2.55 对 2.58）。
# 注意：行波在接触摩擦下会产生净输送（类蠕动输运），形状-only 语义
# 更干净的变体是驻波 standing_wave。
WAVE_TRAVELING_CYCLES = 1.5
WAVE_STANDING_CYCLES = 1.0
WAVE_ANGULAR_FREQUENCY = 3.0
WAVE_LATERAL_AMPLITUDE = 3.6
WAVE_VERTICAL_AMPLITUDE = 1.2

# sine_servo regularity：位置伺服正弦驻波参数。与力驱动的波模式不同，
# 该模式直接把各节点 PD 伺服到解析目标曲线——初始构型上叠加横向驻波
# 偏移 A·sin(2πK s + p)·w(ωt)，每个节点的运动都是严格周期的。
# 时间波形 w(θ)=0.9·(sin θ − sin3θ/9) 是三角波的二阶近似：极值处比
# 纯余弦更尖锐，摆动间驻留更短。kp=60, kd=14 对应 ωn≈7.7 rad/s、
# ζ≈0.9；更高增益会激发接触不稳定。注意伺服带宽仅为驱动频率
# 4.5 rad/s 的约 1.7 倍，实际振幅会有衰减与相位滞后。
SINE_SERVO_AMPLITUDE = 0.18
SINE_SERVO_SPATIAL_CYCLES = 2.0
SINE_SERVO_ANGULAR_FREQUENCY = 4.5
SINE_SERVO_KP = 60.0
SINE_SERVO_KD = 14.0


def _wrap_angle(angle: float) -> float:
    """Wrap ``angle`` to the shortest-path representative in (-pi, pi]."""

    return float(
        angle - 2.0 * math.pi * round(angle / (2.0 * math.pi))
    )
RIGID_MOTION_L2_CONTROL = RIGID_MOTION_TRAVEL * np.array([
    [0.00, 0.00],
    [0.16, 0.30],
    [-0.16, 0.70],
    [0.00, 1.00],
])


def _cubic_bezier(control: np.ndarray, u: float | np.ndarray) -> np.ndarray:
    """Evaluate a planar cubic Bezier curve for scalar or vector ``u``."""

    values = np.asarray(u, dtype=float)
    one_minus = 1.0 - values
    return (
        one_minus[..., None] ** 3 * control[0]
        + 3.0 * one_minus[..., None] ** 2 * values[..., None] * control[1]
        + 3.0 * one_minus[..., None] * values[..., None] ** 2 * control[2]
        + values[..., None] ** 3 * control[3]
    )


_L2_ARC_SAMPLES = _cubic_bezier(
    RIGID_MOTION_L2_CONTROL, np.linspace(0.0, 1.0, 1001)
)
RIGID_MOTION_L2_ARC_LENGTH = float(np.linalg.norm(
    np.diff(_L2_ARC_SAMPLES, axis=0), axis=1
).sum())


# -------------------------------------------------------------------------
# 环境参数
# -------------------------------------------------------------------------
@dataclass
class EnvConfig:
    contact_read_cache_enabled: bool = True
    # 基础参数
    robot: str = "panda"
    seed: int = 20260804
    episode_seconds: float = 15.0       
    disturbance_strength: float = 1.5   

    # 场景标记
    scenario_name: str = "legacy_shape_current"
    scenario_id: str | None = None
    scenario_split: str = "legacy"
    # 目标节点选择：环境默认保持随机；规则 scripted 评测在入口处覆盖为 middle。
    target_selection: str = "random"  # random / middle

    # 线缆运动参数
    motion_mode: str = "shape"          # static / rigid / shape / combined
    motion_profile_version: str = "legacy_v1"     # legacy_v1 / factorized_v1/v2 / rigid_level{1,2}_single_pass_v2
    motion_regularity: str = "quasiperiodic"  # regular / quasiperiodic / stochastic / traveling_wave / standing_wave / sine_servo

    # 运动强度/速度相关参数
    motion_frequency_scale: float = 1.0
    # Opt-in range PPO: None preserves the historical shared clock exactly.
    rigid_frequency_scale: float | None = None
    replay_time_scale: float = 1.0
    shape_motion_scale: float = 1.0
    rigid_translation_scale: float = 1.0
    rigid_rotation_scale: float = 1.0
    rigid_motion_nominal_speed: float = 0.25 # L1/L2标称平均速度，单位m/s
    rigid_motion_speed_range: tuple[float, float] | None = None
    rigid_motion_start_time: float = RIGID_MOTION_START_TIME
    cable_motion_version: str | None = None
    initial_placement_version: str = "legacy_v1"
    initial_placement_min_fraction: float = 0.5
    initial_placement_fallback_fraction: float = 0.4
    rigid_motion_exit_y: float = 0.70
    # 传送带模式：整体运动的驱动力只作用于与桌面接触的线缆节点，
    # 被夹起/悬空的节点不再受虚拟体积力驱动（视觉上更像传送带带动）。
    rigid_motion_contact_only: bool = False
    # 初始线缆朝向偏置（度）：0=模型默认（缆主轴沿世界X轴），90=横向（沿Y）。
    # 作用于初始形状生成；L1/L2 驱动的 yaw 伺服在 spawn 朝向之上叠加
    # 其 24° 旋转剖面，即缆全程保持偏置后的横向进入工作区。
    initial_cable_yaw_deg: float = 0.0
    # 可选的单线缆 X 中心基准；None 完整保留模型/轨迹库原始摆位。
    # 显式设置时仍保留随机偏移，并同步平移旧轨迹库的绝对摆位。
    initial_cable_center_x: float | None = None

    # rigid_replay_v1：轨迹库名解析为 <replay_bank_dir>/<replay_bank>.npz；
    # 所选材料节点的记录轨迹提供整体平移和偏航参考。
    replay_bank: str | None = None
    replay_bank_dir: str | None = None   # None -> output_path("motion_banks")
    replay_seed_fallback: str = "resample"  # resample / error：seed 不在库中时的行为
    # Missing in historical configs: preserve the original controller exactly.
    replay_controller_version: str = "legacy_pd_v1"
    replay_weld_shape: bool = True
    rigid_drive_version: str = "feedback_v1"
    replay_position_gain: float = 800.0
    replay_velocity_gain: float = 56.0
    replay_yaw_position_gain: float = 160.0
    replay_yaw_velocity_gain: float = 24.0

    # initial_shape_bank：从同格式轨迹库取一个中间帧构型作为本回合
    # 初始线缆形状（场景内无驱动）。与 rigid_replay_v1 联用时必须等于
    # replay_bank（midshape 回放：冻结快照与回放运动同源）；
    # initial_shape_time_range 为快照时刻在有效步数内的采样比例。
    initial_shape_bank: str | None = None
    # New paired midshape replay uses the snapshot placement, not the source t=0 COM.
    replay_use_snapshot_position: bool = False
    initial_shape_time_range: tuple[float, float] = (0.30, 0.70)

    # 显式机械臂启动等待（秒）；>0 时优先于运动模式及立即启动选项。
    # 等待期间只保持机械臂目标，线缆按场景规则继续运动。
    arm_motion_start_delay: float = 0.0
    # Opt-in immediate execution only when no explicit scene wait is configured.
    arm_motion_start_immediate: bool = False

    # rigid 轨迹控制参数
    rigid_path_position_gain: float = 20.0
    rigid_velocity_gain: float = 32.0
    rigid_translation_max_acceleration: float = 8.0

    # rigid 模式保持线缆形状的参数
    rigid_shape_stiffness: float = 1000.0    # rigid中保持初始平面构型，单位1/s²
    rigid_shape_damping: float = 68.0        # rigid相对运动阻尼，单位1/s
    rigid_shape_max_acceleration: float = 45.0

    # 线缆 OOD 参数相对 XML 标称值缩放（改变长度、质量、弹性、阻尼和摩擦）
    cable_length_scale: float = 1.0
    cable_discretization: str = "legacy_v1"
    cable_density_scale: float = 1.0
    cable_stiffness_scale: float = 1.0
    cable_damping_scale: float = 1.0
    cable_friction_scale: float = 1.0
    table_half_size: tuple[float, float] = (1.20, 1.20)

    # 操作对象族与多对象场景。object_family 为单族简写；
    # object_families 非空时逐对象指定（长度必须等于 n_objects）。
    object_family: str = "cable"
    object_families: tuple[str, ...] = ()
    n_objects: int = 1
    # single=单对象；conveyor=同车道按间距排队的传送带；
    # parallel=平行车道同时出发；crossing=不同方向车道在桌心交叉。
    multi_object_layout: str = "single"
    conveyor_spacing: float = 0.55        # 同车道相邻对象的排队间距（米）
    conveyor_speed: float = 0.22          # 传送带/交叉车道标称速度 m/s
    conveyor_start_delay: float = 0.80    # 车道驱动启动时刻
    conveyor_direction_deg: float = 90.0  # 行进方向（90 = 世界 +Y）
    conveyor_travel: float = 1.40         # 越过终点线的车道投影距离
    crossing_angle_deg: float = 90.0      # crossing 布局相邻对象的方向差
    # 步态公式缩放；gait_swim_speed=None 使用族默认值，0 表示原地摆动。
    gait_amplitude_scale: float = 1.0
    gait_frequency_scale: float = 1.0
    gait_swim_speed: float | None = None
    # 步态模板伺服增益（与 rigid shape_hold 同族的 PD 形状跟踪）
    gait_stiffness: float = 140.0
    gait_damping: float = 24.0
    gait_max_acceleration: float = 30.0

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
    frame_skip: int = 10                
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
    robot_motion_limit_profile: str = "dynamicvla_panda_v4"
    arm_joint_velocity_limits: tuple[float, ...] = DEFAULT_ARM_JOINT_VELOCITY_LIMITS
    arm_velocity_limits_enabled: bool = True
    arm_velocity_limit_scale: float = 1.0
    arm_acceleration_limit_enabled: bool | None = None
    arm_joint_acceleration_limits: tuple[float, ...] = (
        15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0,
    )
    controller_profile: str = DEFAULT_CONTROLLER_PROFILE
    # None keeps explicitly supplied historical low-level settings intact.
    # New callers should select the complete named pipeline instead.
    control_pipeline: str | None = None
    control_pipeline_overrides: dict = field(default_factory=dict)
    control_pipeline_config: dict | None = None
    # None selects the named controller's calibration: enhanced6 keeps the
    # original amplified gains; enhanced7 uses the evaluated reference gains.
    nero_pd_gain_profile: str | None = None
    table_execution_guard_enabled: bool | None = None
    table_execution_guard_parameters: dict = field(default_factory=dict)
    # Enhanced7 only. Enhanced6 always retains the historical execution path.
    continuous_execution_reference_enabled: bool | None = None
    hand_cartesian_velocity_limit_enabled: bool = False
    hand_linear_velocity_limit: float = 1.0
    hand_angular_velocity_limit: float = 2.0
    gripper_finger_velocity_limit: float = 0.20
    low_level_velocity_guard_fraction: float = 1.0

    # Generic geometric safety layer.  The default remains disabled so older
    # checkpoints keep their historical environment semantics until an
    # experiment opts in explicitly.
    geometric_safety_enabled: bool = False
    # The mesh AABB is a broad-phase envelope.  For the NERO finger meshes,
    # AABB clearance 0 is still separated from the actual MuJoCo contact by
    # roughly 4 mm, so use zero as the geometric hard boundary and retain a
    # small integrator cushion in ``fence``.
    geometric_safety_hard_margin: float = 0.0
    geometric_safety_soft_margin: float = 0.003
    geometric_safety_skip_distance: float = 0.08
    geometric_safety_path_samples: int = 8
    geometric_safety_projection_steps: int = 4
    # The fence is checked at every physics substep.  A 20 ms envelope starts
    # normal-direction braking before a full control period of inertia can
    # carry the gripper through the tabletop.
    geometric_safety_braking_time: float = 0.02
    geometric_safety_recovery_lift: float = 0.002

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
            # Preserve raw historical EnvConfig calls; explicit named pipelines
            # use their centralized defaults and can distinguish false from unset.
            if self.arm_acceleration_limit_enabled is None:
                self.arm_acceleration_limit_enabled = False
            if self.table_execution_guard_enabled is None:
                self.table_execution_guard_enabled = False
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
            if self.robot_motion_limit_profile == "dynamicvla_panda_v4":
                self.robot_motion_limit_profile = "nero_v1"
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
        if self.initial_cable_center_x is not None and not math.isfinite(self.initial_cable_center_x):
            raise ValueError("initial_cable_center_x must be finite")
        if self.cable_discretization not in {'legacy_v1', 'spacing_020_v1'}:
            raise ValueError('Unsupported cable discretization')
        if self.cable_discretization != 'legacy_v1' and self._uses_object_scene:
            raise ValueError('Spacing discretization requires a single cable')
        if self.initial_placement_version not in {
            'legacy_v1', 'sector_fraction_v1', 'sector_fraction_yaw_v2',
            'simple_rigid_yaw_v3', two_wave_drive.PLACEMENT,
        }:
            raise ValueError('Unsupported initial placement version')
        internal_bend = self.motion_regularity in INTERNAL_BEND_REGULARITIES
        bounded_ou = self.motion_profile_version == BOUNDED_OU_PROFILE
        if self.cable_motion_version not in {None, CABLE_MOTION_VERSION}:
            raise ValueError("Unsupported cable motion version")
        if not math.isfinite(self.rigid_motion_start_time) or self.rigid_motion_start_time < 0:
            raise ValueError("rigid_motion_start_time must be finite and non-negative")
        if bounded_ou and (
            self.cable_motion_version != CABLE_MOTION_VERSION
            or self.motion_mode != "rigid"
            or self.rigid_drive_version != "surface_velocity_v1"
        ):
            raise ValueError("Bounded OU requires the converged rigid-motion protocol")
        if self.initial_placement_version == two_wave_drive.PLACEMENT and not internal_bend:
            raise ValueError('Center-in-sector placement requires an internal bending drive')
        two_wave_combined = self.motion_mode == 'combined' and self.motion_regularity in {
            MotionRegularity.TWO_WAVE_PERIOD2, MotionRegularity.TWO_WAVE_LOCAL_Z,
        }
        if internal_bend and (
                self.motion_mode not in {'shape', 'combined'} or self._uses_object_scene
                or (self.motion_mode == 'combined' and not two_wave_combined)
                or self.initial_shape_bank is not None
                or (not two_wave_combined and (
                    self.initial_placement_version != two_wave_drive.PLACEMENT
                    or self.initial_placement_min_fraction != .3
                    or self.initial_placement_fallback_fraction != .3))
                or (two_wave_combined and (
                    self.initial_placement_version != 'simple_rigid_yaw_v3'
                    or self.motion_profile_version != 'rigid_level1_single_pass_v2'
                    or self.rigid_drive_version != 'surface_velocity_v1'))):
            raise ValueError('Internal bending requires centered shape placement or periodic L1 surface-motion placement')
        if self.initial_placement_version == 'simple_rigid_yaw_v3' and (
                (self.motion_mode != 'rigid' and not two_wave_combined)
                or self.motion_profile_version != 'rigid_level1_single_pass_v2'
                or self.initial_shape_bank is not None
                or self.n_objects != 1 or self.object_family != 'cable'):
            raise ValueError('Simple rigid yaw requires a single simple-initial L1 cable')
        if self.initial_placement_version in {'sector_fraction_v1', 'sector_fraction_yaw_v2'} and (
                (self.motion_mode != 'static' and not bounded_ou) or self.n_objects != 1 or self.object_family != 'cable'):
            raise ValueError('Sector placement requires a single static cable')
        if not 0 < self.initial_placement_fallback_fraction <= self.initial_placement_min_fraction <= 1:
            raise ValueError('Invalid static placement fractions')
        if self.initial_placement_version == 'sector_fraction_yaw_v2' and (
                self.initial_placement_min_fraction != .3 or self.initial_placement_fallback_fraction != .3):
            raise ValueError('Yaw-diverse static placement requires a strict 30% minimum')
        if self.rigid_motion_speed_range is not None:
            low, high = self.rigid_motion_speed_range
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
                raise ValueError('Invalid rigid speed range')
        if self.motion_mode not in {"static", "rigid", "shape", "combined"}:
            raise ValueError(f"unsupported motion_mode: {self.motion_mode!r}")
        if self.motion_regularity not in {
            "regular", "quasiperiodic", "stochastic",
            "traveling_wave", "standing_wave", "sine_servo", *INTERNAL_BEND_REGULARITIES,
        }:
            raise ValueError(
                f"unsupported motion_regularity: {self.motion_regularity!r}"
            )
        if self.motion_profile_version not in {
            "legacy_v1", "factorized_v1", "factorized_v2",
            "factorized_hidden_velocity_v1",
            "rigid_level1_single_pass_v2", "rigid_level2_single_pass_v2",
            REPLAY_MOTION_PROFILE, BOUNDED_OU_PROFILE,
        }:
            raise ValueError(
                "unsupported motion_profile_version: "
                f"{self.motion_profile_version!r}"
            )
        uses_rigid_trajectory = (
            self.motion_profile_version in RIGID_STYLE_PROFILES
        )
        if self.motion_mode in {"rigid", "combined"} and not uses_rigid_trajectory:
            raise ValueError(
                "rigid and combined motion must explicitly select Level-1/2 "
                "or the replay profile"
            )
        if uses_rigid_trajectory and self.motion_mode not in {"rigid", "combined"}:
            raise ValueError(
                "Level-1/Level-2/replay profiles require rigid or combined motion"
            )
        uses_replay = self.motion_profile_version == REPLAY_MOTION_PROFILE
        if self.rigid_drive_version not in {"feedback_v1", "force_tape_v1", "surface_velocity_v1"}:
            raise ValueError("unsupported rigid_drive_version")
        if self.rigid_drive_version == "force_tape_v1" and (
            self.motion_profile_version not in RIGID_MOTION_PROFILES
            or self.motion_mode not in {"rigid", "combined"}
            or self._uses_object_scene
        ):
            raise ValueError("rigid_drive_version requires canonical L1/L2 rigid or combined motion")
        if self.rigid_drive_version == "surface_velocity_v1" and (
            self.motion_profile_version not in {"rigid_level1_single_pass_v2", REPLAY_MOTION_PROFILE, BOUNDED_OU_PROFILE}
            or self.motion_mode not in {"rigid", "combined"} or self._uses_object_scene
            or self.replay_controller_version == FORCE_REPLAY_CONTROLLER
        ):
            raise ValueError("surface_velocity_v1 requires canonical L1 or replay velocity motion without force tape")
        if self.replay_controller_version not in {"legacy_pd_v1", FORCE_REPLAY_CONTROLLER, *CONTINUOUS_REPLAY_CONTROLLERS}:
            raise ValueError("unsupported replay_controller_version")
        if self.replay_controller_version != "legacy_pd_v1" and not uses_replay:
            raise ValueError("replay_controller_version requires the replay profile")
        if not self.replay_weld_shape and (not uses_replay or self.rigid_drive_version != "surface_velocity_v1"):
            raise ValueError("unwelded replay requires surface velocity replay")
        if uses_replay:
            if self.replay_bank is None or not str(self.replay_bank).strip():
                raise ValueError("rigid_replay_v1 requires a replay_bank name")
            if self.n_objects != 1 or self.object_family != "cable":
                raise ValueError(
                    "rigid_replay_v1 currently supports only the canonical "
                    "single-cable scene"
                )
        elif self.replay_bank is not None:
            raise ValueError(
                "replay_bank is only meaningful with rigid_replay_v1"
            )
        if self.replay_seed_fallback not in {"resample", "error"}:
            raise ValueError(
                "replay_seed_fallback must be 'resample' or 'error'"
            )
        if not isinstance(self.replay_use_snapshot_position, bool):
            raise TypeError("replay_use_snapshot_position must be bool")
        if self.replay_use_snapshot_position and (not uses_replay or self.initial_shape_bank is None):
            raise ValueError("replay_use_snapshot_position requires replay and initial_shape_bank")
        if self.initial_shape_bank is not None:
            if (
                self.motion_profile_version == REPLAY_MOTION_PROFILE
                and self.initial_shape_bank != self.replay_bank
            ):
                raise ValueError(
                    "initial_shape_bank with rigid_replay_v1 must equal "
                    "replay_bank so the frozen shape snapshot and the "
                    "replayed motion come from the same source episode"
                )
            if self.n_objects != 1 or self.object_family != "cable":
                raise ValueError(
                    "initial_shape_bank currently supports only the "
                    "canonical single-cable scene"
                )
            range_lo, range_hi = (
                float(v) for v in self.initial_shape_time_range
            )
            if not 0.0 <= range_lo <= range_hi <= 1.0:
                raise ValueError(
                    "initial_shape_time_range must lie within [0, 1]"
                )
        nonnegative = (
            "disturbance_strength",
            "motion_frequency_scale",
            "shape_motion_scale",
            "arm_motion_start_delay",
            "rigid_translation_scale",
            "rigid_rotation_scale",
            "rigid_motion_nominal_speed",
            "rigid_path_position_gain",
            "rigid_velocity_gain",
            "rigid_shape_stiffness",
            "rigid_shape_damping",
            "rigid_shape_max_acceleration",
            "replay_position_gain",
            "replay_velocity_gain",
            "replay_yaw_position_gain",
            "replay_yaw_velocity_gain",
        )
        positive = (
            "replay_time_scale",
            "episode_seconds",
            "cable_length_scale",
            "cable_density_scale",
            "cable_stiffness_scale",
            "cable_damping_scale",
            "cable_friction_scale",
            "rigid_translation_max_acceleration",
        )
        for name in (*nonnegative, *positive):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            if name in nonnegative and value < 0.0:
                raise ValueError(f"{name} must be non-negative")
            if name in positive and value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.rigid_frequency_scale is not None and (
            not math.isfinite(self.rigid_frequency_scale) or self.rigid_frequency_scale <= 0):
            raise ValueError('rigid_frequency_scale must be positive or None')
        if not math.isfinite(self.rigid_motion_exit_y):
            raise ValueError("rigid_motion_exit_y must be finite")
        if (
            self.motion_profile_version in RIGID_MOTION_PROFILES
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
        if self.nero_pd_gain_profile not in {None, "reference_v1", "amplified_v1"}:
            raise ValueError("Unknown nero_pd_gain_profile")
        if not isinstance(self.continuous_execution_reference_enabled, bool):
            raise ValueError("continuous_execution_reference_enabled must be boolean")
        if self.table_execution_guard_enabled and self.controller_profile == "legacy":
            raise ValueError("table_execution_guard requires an enhanced6/enhanced7 controller")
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
        if not isinstance(self.geometric_safety_enabled, bool):
            raise ValueError("geometric_safety_enabled must be boolean")
        for name in (
            "geometric_safety_hard_margin",
            "geometric_safety_soft_margin",
            "geometric_safety_skip_distance",
            "geometric_safety_braking_time",
            "geometric_safety_recovery_lift",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.geometric_safety_soft_margin < self.geometric_safety_hard_margin:
            raise ValueError(
                "geometric_safety_soft_margin must be >= hard_margin"
            )
        for name in (
            "geometric_safety_path_samples",
            "geometric_safety_projection_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        # 操作对象族与多对象场景校验
        from .objects import OBJECT_FAMILIES
        if self.object_family not in OBJECT_FAMILIES:
            raise ValueError(
                f"unsupported object_family: {self.object_family!r}; "
                f"choices: {sorted(OBJECT_FAMILIES)}"
            )
        if (
            isinstance(self.n_objects, bool)
            or not isinstance(self.n_objects, int)
            or not 1 <= self.n_objects <= 4
        ):
            raise ValueError("n_objects must be an integer in [1, 4]")
        if self.multi_object_layout not in {
            "single", "conveyor", "parallel", "crossing",
        }:
            raise ValueError(
                f"unsupported multi_object_layout: {self.multi_object_layout!r}"
            )
        if self.multi_object_layout == "single" and self.n_objects != 1:
            raise ValueError("single layout requires n_objects=1")
        if self.multi_object_layout != "single" and self.n_objects < 2:
            raise ValueError("multi-object layouts require n_objects >= 2")
        if self.multi_object_layout == "crossing" and self.n_objects != 2:
            raise ValueError("crossing layout currently requires n_objects=2")
        families = tuple(self.object_families)
        if families:
            if len(families) != self.n_objects:
                raise ValueError(
                    "object_families must be empty or contain n_objects entries"
                )
            unknown = [f for f in families if f not in OBJECT_FAMILIES]
            if unknown:
                raise ValueError(f"unknown object_families: {unknown!r}")
        for name in (
            "conveyor_spacing", "conveyor_speed", "conveyor_start_delay",
            "conveyor_direction_deg", "conveyor_travel",
            "crossing_angle_deg", "gait_amplitude_scale",
            "gait_frequency_scale", "gait_stiffness", "gait_damping",
            "gait_max_acceleration",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in (
            "conveyor_spacing", "conveyor_travel",
            "gait_amplitude_scale", "gait_frequency_scale",
            "gait_stiffness", "gait_damping", "gait_max_acceleration",
        ):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if float(self.conveyor_speed) < 0.0:
            raise ValueError("conveyor_speed must be non-negative")
        if float(self.conveyor_start_delay) < 0.0:
            raise ValueError("conveyor_start_delay must be non-negative")
        if self.gait_swim_speed is not None and not math.isfinite(
            float(self.gait_swim_speed)
        ):
            raise ValueError("gait_swim_speed must be finite or None")
        # 传送带排队需要桌面在行进反方向留出候场空间；默认桌面尺寸时自动扩展。
        if self.multi_object_layout == "conveyor":
            queue_y = (
                RIGID_MOTION_START_Y
                - (self.n_objects - 1) * float(self.conveyor_spacing)
            )
            required_half_y = abs(queue_y) + 0.60
            if self.table_half_size == (1.20, 1.20) and required_half_y > 1.20:
                self.table_half_size = (1.20, required_half_y)

    @property
    def _uses_object_scene(self) -> bool:
        """是否启用生成的多对象/非线缆场景（默认单线缆沿用原 XML）。"""

        return bool(
            self.object_families
            or self.object_family != "cable"
            or self.multi_object_layout != "single"
            or self.n_objects != 1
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


@dataclass
class _ObjectRuntime:
    """单条可变形对象的运行时状态（每个 composite 一份）。"""

    spec: "DeformableSpec"
    ids: list[int]                       # 节点 body id（链序）
    index0: int                          # 在扁平 cable_ids 中的起始下标
    mass: np.ndarray
    s: np.ndarray                        # 归一化弧长 0..1
    geom_ids: np.ndarray
    radius: float
    free_qadr: int
    free_dadr: int
    ball_qadr: np.ndarray
    lateral_space: np.ndarray
    longitudinal_space: np.ndarray
    vertical_space: np.ndarray
    # 车道驱动（传送带/平行/交叉）；gait 对象保留车道仅用于越线判定
    lane: "LaneDrive | None" = None
    lane_origin: np.ndarray = field(default_factory=lambda: np.zeros(2))
    lane_dir: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 1.0])
    )
    start_com: np.ndarray = field(default_factory=lambda: np.zeros(2))
    gait_phase: float = 0.0
    progress: float = 0.0
    exited: bool = False
    reference_xy: np.ndarray | None = None
    reference_com_xy: np.ndarray | None = None
    initial_tangent_angles: np.ndarray | None = None
    shape_family: str = "none"
    rotation_sign: float = 1.0
    # Legacy object metadata; not a physical grasp qualification gate.
    aperture_limit: float = 0.050
    # sine_servo 伺服锚定：初始主轴/静止构型/静止高度，首次驱动时惰性初始化。
    sine_axis: np.ndarray | None = None
    sine_rest_xy: np.ndarray | None = None
    sine_rest_z: np.ndarray | None = None


def id_of(model: mujoco.MjModel, obj: int, name: str) -> int:
    result = mujoco.mj_name2id(model, obj, name)
    if result < 0:
        raise RuntimeError(f"Missing {name!r} in model")
    return result


class GeometricSafetyFilter:
    """Fast tabletop clearance filter shared by all controller interfaces.

    The runtime path uses conservative world-aligned AABBs for robot geoms
    and the static table box.  A cloned MuJoCo forward pass is only used when
    the current pose is near the table or a target needs projection.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        table_geom_id: int,
        robot_geom_ids: tuple[int, ...],
        hard_margin: float,
        soft_margin: float,
        skip_distance: float,
        path_samples: int,
        projection_steps: int,
        braking_time: float,
        recovery_lift: float,
    ) -> None:
        self.model = model
        self.table_geom_id = int(table_geom_id)
        self.robot_geom_ids = tuple(int(value) for value in robot_geom_ids)
        self.robot_geom_id_set = frozenset(self.robot_geom_ids)
        self.hard_margin = float(hard_margin)
        self.soft_margin = float(soft_margin)
        self.skip_distance = float(skip_distance)
        self.path_samples = int(path_samples)
        self.projection_steps = int(projection_steps)
        self.braking_time = float(braking_time)
        self.recovery_lift = float(recovery_lift)
        self.probe_data = mujoco.MjData(model)
        self.total_probe_count = 0
        self.last_probe_count = 0
        self.last_predicted_step_safe = False
        self.last = {
            "active": False,
            "alpha": 1.0,
            "current_distance": float("inf"),
            "predicted_distance": float("inf"),
            "candidate_distance": float("inf"),
        }
        self._mesh_bounds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for geom_id in self.robot_geom_ids:
            if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh_id = int(model.geom_dataid[geom_id])
            if mesh_id < 0:
                continue
            start = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            vertices = np.asarray(model.mesh_vert[start:start + count])
            if vertices.size == 0:
                continue
            self._mesh_bounds[geom_id] = (
                vertices.min(axis=0).astype(float),
                vertices.max(axis=0).astype(float),
            )

    def _local_box(self, geom_id: int) -> tuple[np.ndarray, np.ndarray]:
        geom_type = self.model.geom_type[geom_id]
        size = np.asarray(self.model.geom_size[geom_id], dtype=float)
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH and geom_id in self._mesh_bounds:
            lower, upper = self._mesh_bounds[geom_id]
            return 0.5 * (lower + upper), 0.5 * (upper - lower)
        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            return np.zeros(3), size[:3]
        if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return np.zeros(3), np.array([size[0], size[0], size[0] + size[1]])
        if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
            return np.zeros(3), np.array([size[0], size[0], size[1]])
        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            return np.zeros(3), np.repeat(size[0], 3)
        if geom_type == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            return np.zeros(3), size[:3]
        radius = float(max(size[0], 1e-6))
        return np.zeros(3), np.repeat(radius, 3)

    def _world_aabb(
        self, data: mujoco.MjData, geom_id: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        center_local, half_local = self._local_box(geom_id)
        rotation = np.asarray(data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
        center = np.asarray(data.geom_xpos[geom_id], dtype=float) + rotation @ center_local
        half = np.abs(rotation) @ half_local
        return center, half

    def closest_clearance(
        self, data: mujoco.MjData,
    ) -> tuple[float, int | None]:
        table_center, table_half = self._world_aabb(data, self.table_geom_id)
        minimum = float("inf")
        closest_geom: int | None = None
        for geom_id in self.robot_geom_ids:
            center, half = self._world_aabb(data, geom_id)
            if (
                abs(center[0] - table_center[0]) > half[0] + table_half[0]
                or abs(center[1] - table_center[1]) > half[1] + table_half[1]
            ):
                continue
            distance = float(
                center[2] - half[2] - (table_center[2] + table_half[2])
            )
            if distance < minimum:
                minimum = distance
                closest_geom = geom_id
        return minimum, closest_geom

    def minimum_clearance(self, data: mujoco.MjData) -> float:
        return self.closest_clearance(data)[0]

    def has_robot_table_contact(self, data: mujoco.MjData) -> bool:
        """Return whether MuJoCo reports a contact for a guarded robot geom."""
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.table_geom_id in pair and pair & self.robot_geom_id_set:
                return True
        return False

    def emergency_target(
        self,
        data: mujoco.MjData,
        arm_qpos_adr: np.ndarray,
        arm_dof_adr: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        """Return a small geometry-gradient recovery target when braking."""
        current_qpos = np.asarray(data.qpos[arm_qpos_adr], dtype=float).copy()
        distance, geom_id = self.closest_clearance(data)
        if geom_id is None:
            return current_qpos, False
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacGeom(self.model, data, jacp, jacr, int(geom_id))
        gradient = np.asarray(jacp[2, arm_dof_adr], dtype=float)
        gradient_norm_sq = float(gradient @ gradient)
        if gradient_norm_sq <= 1e-10:
            return current_qpos, False
        requested_lift = max(
            self.hard_margin + self.recovery_lift - distance,
            self.recovery_lift,
        )
        q_delta = gradient * requested_lift / gradient_norm_sq
        q_delta = np.clip(q_delta, -0.02, 0.02)
        return current_qpos + q_delta, True

    def fence(
        self,
        data: mujoco.MjData,
        arm_qpos_adr: np.ndarray,
        arm_dof_adr: np.ndarray,
        guarded_action: np.ndarray,
        *,
        enabled: bool,
        timestep: float,
    ) -> tuple[np.ndarray, bool, bool]:
        """Cheap 500 Hz braking fence using cached geometry transforms."""
        self.last_predicted_step_safe = False
        if not enabled or not self.robot_geom_ids:
            return guarded_action, False, False
        distance, geom_id = self.closest_clearance(data)
        if geom_id is None:
            return guarded_action, False, False
        if self.has_robot_table_contact(data):
            return guarded_action, True, True
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacGeom(self.model, data, jacp, jacr, int(geom_id))
        downward_speed = max(
            0.0, -float(jacp[2, :] @ data.qvel)
        )
        arm_gradient = np.asarray(jacp[2, arm_dof_adr], dtype=float)
        braking_buffer = downward_speed * self.braking_time
        if distance > self.hard_margin + braking_buffer:
            return guarded_action, False, False
        # Position actuators alone cannot remove momentum in one substep.  In
        # the near-table band, project only the arm's generalized velocity so
        # the closest robot geom has no remaining downward normal velocity.
        # This is a local safety intervention; cable and non-arm velocities
        # remain untouched.
        arm_gradient_norm_sq = float(arm_gradient @ arm_gradient)
        if downward_speed > 0.0 and arm_gradient_norm_sq > 1e-10:
            data.qvel[arm_dof_adr] += (
                arm_gradient * downward_speed / arm_gradient_norm_sq
            )
        # A target-only check can still miss dynamic overshoot within the next
        # 2 ms MuJoCo step.  Use the full trial step only when the current
        # normal velocity can cross the boundary in that one step; slower
        # near-table motion stays on the cheap Jacobian path.
        one_step_buffer = downward_speed * max(float(timestep), 0.0)
        if distance > self.hard_margin + one_step_buffer:
            return guarded_action, True, False
        # If the trial would create a contact, hold the current arm pose for
        # this substep and let the next control decision try again; do not
        # execute the unsafe real step.
        mujoco.mj_copyData(self.probe_data, self.model, data)
        self.probe_data.ctrl[:] = guarded_action
        mujoco.mj_step(self.model, self.probe_data)
        self.total_probe_count += 1
        self.last_probe_count += 1
        if self.has_robot_table_contact(self.probe_data):
            held_action = guarded_action.copy()
            held_action[:7] = np.asarray(data.qpos[arm_qpos_adr], dtype=float)
            mujoco.mj_copyData(self.probe_data, self.model, data)
            self.probe_data.ctrl[:] = held_action
            mujoco.mj_step(self.model, self.probe_data)
            self.total_probe_count += 1
            self.last_probe_count += 1
            if self.has_robot_table_contact(self.probe_data):
                return held_action, True, True
            guarded_action = held_action
        self.last_predicted_step_safe = True
        # Predictive fence: the target has already been projected along the
        # requested path by ``project``.  Keep its tangential component intact
        # and use the velocity projection above to remove only the downward
        # normal component.  Replacing the whole target by an upward recovery
        # pose would also destroy horizontal approach to a cable on the table.
        # Keep an integrator cushion so the subsequent physics step cannot
        # jump from the recovery band to just below the hard margin.
        return guarded_action, True, self.has_robot_table_contact(data)

    def _probe_clearance(
        self,
        data: mujoco.MjData,
        arm_qpos_adr: np.ndarray,
        target_qpos: np.ndarray,
    ) -> float:
        self.probe_data.qpos[:] = data.qpos
        self.probe_data.qpos[np.asarray(arm_qpos_adr, dtype=int)] = target_qpos
        mujoco.mj_forward(self.model, self.probe_data)
        self.total_probe_count += 1
        self.last_probe_count += 1
        return self.minimum_clearance(self.probe_data)

    def _path_clear(
        self,
        data: mujoco.MjData,
        arm_qpos_adr: np.ndarray,
        start_qpos: np.ndarray,
        target_qpos: np.ndarray,
    ) -> tuple[bool, float]:
        minimum = float("inf")
        fractions = np.linspace(
            1.0 / self.path_samples,
            1.0,
            self.path_samples,
        )
        for fraction in fractions:
            probe_qpos = start_qpos + float(fraction) * (target_qpos - start_qpos)
            distance = self._probe_clearance(data, arm_qpos_adr, probe_qpos)
            minimum = min(minimum, distance)
            if distance < self.hard_margin:
                return False, minimum
        return True, minimum

    def project(
        self,
        data: mujoco.MjData,
        arm_qpos_adr: np.ndarray,
        candidate_qpos: np.ndarray,
        *,
        start_qpos: np.ndarray | None = None,
        arm_dof_adr: np.ndarray | None = None,
        control_dt: float = 0.0,
        enabled: bool,
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        self.last_probe_count = 0
        current_qpos = np.asarray(data.qpos[arm_qpos_adr], dtype=float).copy()
        planning_start_qpos = (
            current_qpos
            if start_qpos is None
            else np.asarray(start_qpos, dtype=float).copy()
        )
        candidate_qpos = np.asarray(candidate_qpos, dtype=float).copy()
        current_distance = self.minimum_clearance(data)
        diagnostics: dict[str, float | bool] = {
            "active": False,
            "alpha": 1.0,
            "current_distance": current_distance,
            "predicted_distance": current_distance,
            "candidate_distance": float("inf"),
        }
        if not enabled or not self.robot_geom_ids:
            self.last = diagnostics
            return candidate_qpos, diagnostics
        # ``inf`` means the robot is currently outside the table footprint;
        # the next target can still enter that footprint, so probe that case
        # instead of taking the far-field fast path.
        if math.isfinite(current_distance) and current_distance > self.skip_distance:
            self.last = diagnostics
            return candidate_qpos, diagnostics

        candidate_distance = self._probe_clearance(
            data, arm_qpos_adr, candidate_qpos
        )
        diagnostics["candidate_distance"] = candidate_distance
        if candidate_distance >= self.hard_margin:
            if min(current_distance, candidate_distance) <= self.soft_margin:
                clear, path_minimum = self._path_clear(
                    data, arm_qpos_adr, planning_start_qpos, candidate_qpos,
                )
                diagnostics["predicted_distance"] = path_minimum
                if clear:
                    self.last = diagnostics
                    return candidate_qpos, diagnostics
            else:
                diagnostics["predicted_distance"] = candidate_distance
                self.last = diagnostics
                return candidate_qpos, diagnostics

        if current_distance < self.hard_margin:
            diagnostics["active"] = True
            diagnostics["alpha"] = 0.0
            diagnostics["predicted_distance"] = current_distance
            self.last = diagnostics
            return planning_start_qpos, diagnostics

        low = 0.0
        high = 1.0
        safe_qpos = planning_start_qpos.copy()
        safe_distance = current_distance
        for _ in range(self.projection_steps):
            alpha = 0.5 * (low + high)
            probe_qpos = (
                planning_start_qpos
                + alpha * (candidate_qpos - planning_start_qpos)
            )
            probe_distance = self._probe_clearance(
                data, arm_qpos_adr, probe_qpos
            )
            if probe_distance >= self.hard_margin:
                low = alpha
                safe_qpos = probe_qpos
                safe_distance = probe_distance
            else:
                high = alpha
        diagnostics["active"] = True
        diagnostics["alpha"] = low
        diagnostics["predicted_distance"] = safe_distance
        self.last = diagnostics
        return safe_qpos, diagnostics

# -------------------------------------------------------------------------
# 环境
# -------------------------------------------------------------------------
class CableGraspEnv:

    GRASP_CENTER_LOCAL = np.array([0.0, 0.0, 0.1029])
    READY_ARM_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

    def __init__(self, config: EnvConfig | None = None):
        if config is None:
            config = EnvConfig(control_pipeline=DEFAULT_CONTROLLER_PROFILE)
        self.config = config
        if self._converged_cable_motion and config.robot == "panda" and config.controller_profile == "legacy":
            raise ValueError("The converged cable motion family requires enhanced7_continuous_v1 for Panda's calibrated base")
        self.robot_spec = execution_robot_spec(self.config)
        self.robot = self.robot_spec.name
        self.GRASP_CENTER_LOCAL = np.asarray(
            self.robot_spec.grasp_center_local, dtype=float
        )
        self.READY_ARM_QPOS = np.asarray(
            self.robot_spec.ready_arm_qpos, dtype=float
        )
        self.rng = np.random.default_rng(self.config.seed)
        self.model, self._object_specs = self._load_model(self.config)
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
        self.replay_gripper_geom_ids = {
            geom_id for geom_id in range(self.model.ngeom)
            if int(self.model.geom_bodyid[geom_id]) in self.finger_ids | {self.hand_id}
            and (self.model.geom_contype[geom_id] != 0 or self.model.geom_conaffinity[geom_id] != 0)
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
        # rigid_replay_v1 的休眠刚化 weld 组（spec 构建时以 active=False 编译，
        # 回放回合按放置位姿写 relpose 并激活）。
        self._replay_weld_eq_ids = np.asarray([
            eq_id
            for eq_id in range(self.model.neq)
            if (
                mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_id
                ) or ""
            ).startswith("replay_rigidify_")
        ], dtype=np.int64)
        self._replay_weld_body_ids = np.asarray(
            self.model.eq_obj2id[self._replay_weld_eq_ids], dtype=np.int64
        )
        self._replay_weld_root_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "cableB_first"
        )
        robot_root_id = id_of(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.robot_spec.base_body_name
        )
        robot_body_ids: set[int] = set()
        for body_id in range(self.model.nbody):
            parent_id = body_id
            while parent_id != 0 and parent_id != robot_root_id:
                parent_id = int(self.model.body_parentid[parent_id])
            if parent_id == robot_root_id:
                robot_body_ids.add(body_id)
        robot_geom_ids = tuple(
            int(geom_id)
            for geom_id in range(self.model.ngeom)
            if (
                int(self.model.geom_bodyid[geom_id]) in robot_body_ids
                and int(self.model.geom_contype[geom_id]) != 0
            )
        )
        self.geometric_safety_geom_ids = robot_geom_ids
        self._geometric_safety_filter = GeometricSafetyFilter(
            self.model,
            table_geom_id=self.table_geom_id,
            robot_geom_ids=robot_geom_ids,
            hard_margin=self.config.geometric_safety_hard_margin,
            soft_margin=self.config.geometric_safety_soft_margin,
            skip_distance=self.config.geometric_safety_skip_distance,
            path_samples=self.config.geometric_safety_path_samples,
            projection_steps=self.config.geometric_safety_projection_steps,
            braking_time=self.config.geometric_safety_braking_time,
            recovery_lift=self.config.geometric_safety_recovery_lift,
        )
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

        # 每对象运行时结构与扁平索引映射（单对象时与 cable_* 字段一致）。
        self._objects = self._build_object_runtimes()
        self._object_of_body = {
            body_id: index
            for index, obj in enumerate(self._objects)
            for body_id in obj.ids
        }
        self._object_slices = [
            slice(obj.index0, obj.index0 + len(obj.ids))
            for obj in self._objects
        ]
        self._node_object = np.zeros(len(self.cable_ids), dtype=int)
        for index, obj in enumerate(self._objects):
            self._node_object[self._object_slices[index]] = index
        self._target_object = 0
        for obj, (start_xy, lane) in zip(self._objects, self._layout_plan()):
            obj.start_com = start_xy
            obj.lane = lane
            obj.lane_origin = start_xy.copy()
            if lane is not None:
                lane_angle = math.radians(lane.direction_deg)
                obj.lane_dir = np.array([
                    math.cos(lane_angle), math.sin(lane_angle),
                ])
            elif obj.spec.gait is not None:
                heading = math.radians(obj.spec.gait.heading_deg)
                obj.lane_dir = np.array([
                    math.cos(heading), math.sin(heading),
                ])

        # 预计算相位矩阵，用于之后的扰动外力控制
        self._lateral_space = math.pi * np.outer(
            np.array([3.3, 7.7, 13.1, 19.3]), self.cable_s
        )
        self._longitudinal_space = math.pi * np.outer(
            np.array([5.1, 11.6]), self.cable_s
        )
        self._vertical_space = math.pi * np.outer(
            np.array([4.6, 10.4]), self.cable_s
        )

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
        self._hidden_velocity_direction = 1.0
        self._stochastic_shape_frequency = np.ones(8)
        self._stochastic_shape_direction = np.ones(8)
        self._stochastic_shape_phase = np.zeros(8)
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
        self._sine_axis: np.ndarray | None = None
        self._sine_rest_xy: np.ndarray | None = None
        self._sine_rest_z: np.ndarray | None = None

        # rigid_replay_v1 状态：库缓存、选中条目、回放时钟与参考轨迹。
        self._replay_banks: dict[str, "ReplayBank"] = {}
        self._replay_rng = np.random.default_rng(
            (0 if self.config.seed is None else int(self.config.seed))
            ^ 0x5EED5EED
        )
        self._replay_bank_active: "ReplayBank | None" = None
        self._replay_entry = 0
        self._replay_entry_seed: int | None = None
        self._replay_tracked_index = 0
        self._replay_elapsed = 0.0
        self._replay_dt = 0.02
        self._replay_horizon = 0
        self._replay_delta = np.zeros((1, 2))
        self._replay_vel = np.zeros((1, 2))
        self._replay_yaw = np.zeros(1)
        self._replay_yaw_rate = np.zeros(1)
        self._replay_valid_steps = 0
        self._replay_placed_com = np.zeros(2)
        self._replay_source_motion_mode = "rigid"
        # 回放参考的锚定位姿：reset 时为放置位姿，抓取松开重锚到实际位姿。
        self._replay_anchor_tracked = np.zeros(2)
        self._replay_anchor_yaw = 0.0
        self._replay_anchor_index = 0
        self._replay_anchor_elapsed = 0.0
        self._replay_reference = None
        self._replay_force_tape = None
        self._replay_force_compiler = None
        self._last_ungated_scene_force = np.zeros((node_count, 3))
        self._last_ungated_rigid_force = np.zeros((node_count, 3))
        self._last_replay_force_grounded = np.zeros(node_count, dtype=bool)
        self._surface_supported = np.zeros(node_count, dtype=bool)
        self._surface_table_gaps = np.full(node_count, np.inf)
        self._replay_was_suspended = False
        self._replay_contact_blocked = False
        self._replay_gripper_contact_count = 0
        self._replay_last_gripper_contact_time = -math.inf
        self._replay_obstruction_started_at = None
        self._replay_obstruction_geom_pairs = set()
        self._replay_motion_progress_ratio = None
        self._replay_motion_lag_m = None

        # initial_shape_bank 状态：库与回放库同格式，只取一帧构型。
        self._shape_banks: dict[str, "ReplayBank"] = {}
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
        self.success_hold = 0.0
        self._success_hold_object_index: int | None = None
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
        self._geometric_safety_filter_count = 0
        self._geometric_safety_fence_steps = 0
        self._last_geometric_safety = self._geometric_safety_filter.last.copy()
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
        self.reset()
        self.trial_index = 0

    # -------------------------------------------------------------------------
    # 1. 生命周期主接口：重置环境、执行动作
    # -------------------------------------------------------------------------

    @property
    def _uses_replay_motion(self) -> bool:
        return self.config.motion_profile_version == REPLAY_MOTION_PROFILE

    @property
    def _uses_l12_motion(self) -> bool:
        return self.config.motion_profile_version in RIGID_MOTION_PROFILES

    @property
    def _converged_cable_motion(self) -> bool:
        return self.config.cable_motion_version == CABLE_MOTION_VERSION

    def _l1_spawn_y(self) -> float:
        lead_time = max(0., RIGID_MOTION_START_TIME - self.config.rigid_motion_start_time)
        return RIGID_MOTION_START_Y - self._rigid_motion_speed() * lead_time

    def _l1_travel(self) -> float:
        return RIGID_MOTION_START_Y + RIGID_MOTION_TRAVEL - self._l1_spawn_y()

    def _replay_bank_dir(self) -> Path:
        if self.config.replay_bank_dir:
            return Path(self.config.replay_bank_dir)
        return output_path("motion_banks")

    def _load_replay_bank(self) -> "ReplayBank":
        """加载（或复用缓存的）当前 ``config.replay_bank`` 轨迹库。"""
        from .replay_bank import ReplayBank

        name = str(self.config.replay_bank)
        bank = self._replay_banks.get(name)
        if bank is None:
            path = self._replay_bank_dir() / f"{name}.npz"
            bank = ReplayBank(path)
            self._replay_banks[name] = bank
        control_dt = float(
            self.model.opt.timestep * max(1, self.config.frame_skip)
        )
        self._check_replay_bank_compatible(bank, control_dt)
        return bank

    def _check_replay_bank_compatible(self, bank, control_dt):
        if self.config.cable_discretization != bank.meta.get("cable_discretization", "legacy_v1"):
            raise ValueError("Replay bank cable discretization/collision model mismatch")
        if self.config.cable_discretization != "legacy_v1":
            scale = bank.meta.get("source_env_overrides", {}).get("cable_length_scale", 1.0)
            if not math.isclose(scale, self.config.cable_length_scale, abs_tol=1e-12):
                raise ValueError("Replay bank compiled cable length mismatch")
        identities = {}
        source_robot = bank.meta.get('robot')
        if source_robot in ROBOT_SPECS and source_robot != self.robot:
            identities = dict(
                node_names=tuple(self.model.body(int(i)).name for i in self.cable_ids),
                bank_node_names=_legacy_replay_node_names(
                    source_robot, tuple(map(int, bank.cable_ids))))
        bank.check_compatible(np.asarray(self.cable_ids), control_dt, **identities)

    def _prepare_replay_entry(self) -> None:
        """选择本回合的回放条目与追踪节点并预计算参考轨迹。

        显式 seed 命中库时按 seed 配对（与源场景同 seed 回合严格对应）；
        无 seed 的 reset（构造/训练回合）总是随机抽取；显式 seed 未命中时
        按 ``replay_seed_fallback`` 随机抽取或报错。追踪节点
        直接复用本回合已抽取的目标材料索引，使回放刚体的目标点运动学与
        配对形变场景的目标点逐点一致。所有抽取均使用独立的
        ``_replay_rng``，不扰动 ``self.rng`` 的配对抽签序列。
        """
        bank = self._load_replay_bank()
        self._replay_bank_active = bank
        entry = (
            None
            if self.episode_seed is None
            else bank.index_for_seed(self.episode_seed)
        )
        if entry is None:
            if (
                self.episode_seed is not None
                and self.config.replay_seed_fallback == "error"
            ):
                raise KeyError(
                    f"episode seed {self.episode_seed} is not present in "
                    f"replay bank {self.config.replay_bank!r}"
                )
            entry = int(self._replay_rng.integers(bank.entry_count))
        self._replay_entry = entry
        self._replay_entry_seed = int(bank.seeds[entry])
        self._replay_tracked_index = int(self.cable_index[self.target_body_id])
        trajectory = bank.trajectory(entry, self._replay_tracked_index)
        self._replay_dt = bank.control_dt
        self._replay_horizon = int(trajectory.delta_position.shape[0])
        self._replay_delta = trajectory.delta_position
        self._replay_vel = trajectory.velocity
        self._replay_yaw = trajectory.delta_yaw
        self._replay_yaw_rate = trajectory.yaw_rate
        self._replay_valid_steps = int(bank.valid_steps[entry])
        if self._uses_surface_drive or self.config.replay_controller_version in CONTINUOUS_REPLAY_CONTROLLERS | {FORCE_REPLAY_CONTROLLER}:
            from .replay_bank import ContinuousReplayReference
            self._replay_reference = ContinuousReplayReference(
                trajectory, self._replay_dt, self._replay_valid_steps,
            )
        else:
            self._replay_reference = None
        self._replay_placed_com = bank.placed_com_xy[entry].astype(float)
        if self.config.initial_cable_center_x is not None:
            self._replay_placed_com[0] += (
                self.config.initial_cable_center_x
                - float(bank.meta.get("source_initial_cable_center_x", 0.62))
            )
        self._replay_source_motion_mode = bank.source_motion_mode
        self._replay_elapsed = 0.0

    @property
    def _uses_initial_shape_bank(self) -> bool:
        return self.config.initial_shape_bank is not None

    def _load_initial_shape_bank(self) -> "ReplayBank":
        """加载（或复用缓存的）初始形状库；与回放库同格式。"""
        from .replay_bank import ReplayBank

        name = str(self.config.initial_shape_bank)
        bank = self._shape_banks.get(name)
        if bank is None:
            bank = ReplayBank(self._replay_bank_dir() / f"{name}.npz")
            self._shape_banks[name] = bank
        control_dt = float(
            self.model.opt.timestep * max(1, self.config.frame_skip)
        )
        self._check_replay_bank_compatible(bank, control_dt)
        return bank

    def _prepare_initial_shape(
        self, entry: int | None = None,
    ) -> None:
        """从形变轨迹库取一个中间帧构型作为本回合初始形状。

        显式 seed 命中库时与同 seed 源回合配对；未命中按
        ``replay_seed_fallback`` 重抽或报错。快照时刻在有效区间的
        ``initial_shape_time_range`` 比例内由独立 Generator 采样，
        不消耗 ``self.rng``，保证与配对场景共享同一抽签序列。
        ``entry`` 非空时直接使用给定条目（midshape 回放用来把冻结
        快照钉到与回放运动同一源条目）。
        """
        bank = self._load_initial_shape_bank()
        if entry is not None:
            entry = int(entry)
            if not 0 <= entry < bank.entry_count:
                raise IndexError(
                    f"initial shape entry {entry} out of range for bank "
                    f"{self.config.initial_shape_bank!r}"
                )
        else:
            entry = (
                None
                if self.episode_seed is None
                else bank.index_for_seed(self.episode_seed)
            )
        if entry is None:
            if (
                self.episode_seed is not None
                and self.config.replay_seed_fallback == "error"
            ):
                raise KeyError(
                    f"episode seed {self.episode_seed} is not present in "
                    f"initial shape bank {self.config.initial_shape_bank!r}"
                )
            entry = int(self._shape_rng.integers(bank.entry_count))
        valid = max(1, int(bank.valid_steps[entry]))
        range_lo, range_hi = (
            float(v) for v in self.config.initial_shape_time_range
        )
        if self.episode_seed is None:
            frac = float(self._shape_rng.uniform(range_lo, range_hi))
        else:
            step_rng = np.random.default_rng(
                int(self.episode_seed) ^ 0x5A9E17
            )
            frac = float(step_rng.uniform(range_lo, range_hi))
        step = min(max(int(frac * valid), 0), valid - 1)
        positions = np.asarray(
            bank.positions_xy[entry, step], dtype=np.float64
        )
        diffs = np.diff(positions, axis=0)
        self._initial_shape_entry = int(entry)
        self._initial_shape_step = int(step)
        self._initial_shape_tangents = np.arctan2(diffs[:, 1], diffs[:, 0])
        self._initial_shape_com = positions.mean(axis=0)
        if self.config.initial_cable_center_x is not None:
            self._initial_shape_com[0] += (
                self.config.initial_cable_center_x
                - float(bank.meta.get("source_initial_cable_center_x", 0.62))
            )
        self._initial_shape_source_seed = int(bank.seeds[entry])

    def _activate_replay_welds(self) -> None:
        """把线缆焊成一根刚体。

        spec 构建时已把每个 ``cableB_i``（i>=1）到 ``cableB_first`` 的休眠
        weld 编译进模型；这里按放置完成后的实际位姿写各 weld 的
        ``relpose``，再置 ``eq_active=1``。非回放回合由 ``mj_resetData``
        依 ``eq_active0=0`` 自动保持休眠，物理与无约束完全一致。
        """
        eq_ids = self._replay_weld_eq_ids
        if eq_ids.size == 0 or self._replay_weld_root_id < 0:
            return
        root = self._replay_weld_root_id
        inv = self.data.xquat[root].copy()
        inv[1:] *= -1.0
        rel_p = np.zeros(3)
        rel_q = np.zeros(4)
        for eq_id, body_id in zip(eq_ids, self._replay_weld_body_ids):
            mujoco.mju_rotVecQuat(
                rel_p,
                self.data.xpos[body_id] - self.data.xpos[root],
                inv,
            )
            mujoco.mju_mulQuat(rel_q, inv, self.data.xquat[body_id])
            eq_data = self.model.eq_data[eq_id]
            eq_data[0:3] = 0.0
            eq_data[3:6] = rel_p
            eq_data[6:10] = rel_q
            eq_data[10] = 1.0
        self.data.eq_active[eq_ids] = 1.0
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)

    def _replay_index(self) -> int:
        if self._replay_horizon <= 0:
            return 0
        return min(
            int(self._replay_elapsed / self._replay_dt),
            self._replay_horizon - 1,
        )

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
        if self.config.initial_placement_version == 'simple_rigid_yaw_v3':
            # Independent stream preserves the original curve, speed draw,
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

        uses_rigid_motion = (
            self.config.motion_profile_version in RIGID_STYLE_PROFILES
        )
        uses_curved_initial_shape = (
            self.config.motion_profile_version == "factorized_v2"
            or self.config.motion_profile_version == "factorized_hidden_velocity_v1"
            or uses_rigid_motion
        )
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

        if (
            self.config.initial_cable_center_x is not None
            and self.config.n_objects == 1
            and self.config.object_family == "cable"
        ):
            dx += self.config.initial_cable_center_x - float(base_com_xy[0])

        if self._uses_replay_motion:
            # 先确定回放条目与追踪节点，再用库中记录的初始摆位放置线缆；
            # 选择过程只使用独立 Generator，不消耗 self.rng，保证同 seed 下
            # 与形变场景的初始曲线/目标索引抽签序列完全一致。
            self._prepare_replay_entry()
            if self._uses_initial_shape_bank:
                # 回放+复杂构型：冻结形状取自同一回放条目的中间帧快照，
                # 运动仍按 t=0 起完整回放（delta 相对量，与快照来源帧无关）。
                self._prepare_initial_shape(entry=self._replay_entry)
        elif self._uses_initial_shape_bank:
            # 同回放路径：条目/时刻的抽取只用独立 Generator，不扰动 self.rng。
            self._prepare_initial_shape()
        else:
            self._initial_shape_entry = None
            self._initial_shape_source_seed = None
        self._single_bend_wave = None
        self._bounded_walk = None
        if self.config.motion_profile_version == BOUNDED_OU_PROFILE:
            walk_seed = int(seed) if seed is not None else int(self._ou_episode_rng.integers(2**32))
            self._bounded_walk = bounded_random_walk.BoundedRandomWalkDrive(walk_seed)
        if self.config.motion_regularity in {
            MotionRegularity.SINGLE_WAVE_LOCAL_Z, MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z,
        }:
            phase_rng = self.rng if seed is None else np.random.default_rng([int(seed), 0xB3A])
            phase = float(phase_rng.uniform(0., 2 * np.pi)) if randomize else 0.
            angle_tracking = self.config.motion_regularity == MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z
            self._single_bend_wave = two_wave_drive.SingleBendWave(
                len(self.cable_ball_qadr), phase, angle_tracking=angle_tracking,
                match_initial_target=self._converged_cable_motion and angle_tracking,
            )
            if angle_tracking:
                self._single_bend_angle_dofs = self.model.jnt_dofadr[self.cable_ball_joint_ids] + 2
                self._single_bend_angles = np.empty(len(self.cable_ball_qadr))
                self._single_bend_rotvec = np.empty(3)
        if self.config.n_objects > 1:
            # 多对象场景：按布局逐对象摆位，车道起点取实际放置质心。
            self.initial_cable_translation[:] = [dx, dy]
            for index, obj in enumerate(self._objects):
                if index == 0:
                    object_delta = np.array([dx, dy])
                else:
                    object_delta = np.array([
                        float(self.rng.uniform(-0.06, 0.06)),
                        float(self.rng.uniform(-0.06, 0.06)),
                    ])
                desired = np.asarray(obj.start_com, dtype=float) + object_delta
                sweep = None
                if obj.lane is not None:
                    sweep = [
                        (obj.lane_dir * progress, 0.0)
                        for progress in np.linspace(
                            0.0, float(obj.lane.travel), 51,
                        )
                    ]
                self._set_curved_initial_shape(
                    desired_com_xy=desired,
                    randomize=randomize,
                    check_rigid_motion_sweep=False,
                    obj=obj,
                    sweep=sweep,
                )
                placed_xy = self.data.xpos[np.asarray(obj.ids), :2]
                placed_com = np.average(
                    placed_xy, axis=0, weights=obj.mass
                )
                obj.start_com = placed_com
                obj.lane_origin = placed_com
                obj.progress = 0.0
                obj.exited = False
            self._update_target_object()
        elif self.config.motion_regularity in INTERNAL_BEND_REGULARITIES:
            combined = self.config.motion_mode == "combined"
            self.initial_cable_translation[:] = 0.0
            heading = math.atan2(*(base_cable_xy[-1] - base_cable_xy[0])[::-1])
            desired_com = base_cable_xy.mean(axis=0)
            directed = combined and self._uses_l12_motion
            if directed:
                heading += math.radians(self._initial_rigid_yaw_deg)
                desired_com = np.array([base_com_xy[0] + dx, self._l1_spawn_y()])
                self.initial_cable_translation[:] = desired_com - base_com_xy
            tangents = np.full(len(self.cable_ids) - 1, heading)
            if self._single_bend_wave is not None:
                bends = self._single_bend_wave.initial_bends()
                tangents[1:] += np.cumsum(bends[:-1])
            self._set_curved_initial_shape(
                desired_com_xy=desired_com,
                randomize=False,
                check_rigid_motion_sweep=False,
                tangents_override=tangents,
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
            # Let the shape settle on the table before sampling its world placement.
            for _ in range(round(settle_seconds / self.model.opt.timestep)):
                if self._single_bend_wave is not None:
                    self.data.xfrc_applied[:] = 0.
                    if self._converged_cable_motion and self._single_bend_wave.angle_tracking:
                        self._apply_single_bend_feedback(0.)
                    else:
                        self._apply_local_bend_torques(self._single_bend_wave.torques(0.))
                mujoco.mj_step(self.model, self.data)
            if self._single_bend_wave is not None:
                self.data.xfrc_applied[:] = 0.
                self.data.qacc_warmstart[:] = 0.
            self.data.time = 0.0
            self.data.qvel[:] = 0.0
            if self._converged_cable_motion:
                self.data.qfrc_applied[self.cable_free_dadr:] = 0.
            if directed:
                # Passive settling may move the COM slightly. Anchor the L1
                # path at its canonical start using the actual settled shape.
                mujoco.mj_forward(self.model, self.data)
                settled_com = np.average(
                    self.data.xpos[self.cable_ids, :2], axis=0, weights=self.cable_mass,
                )
                shift = desired_com - settled_com
                self.data.qpos[self.cable_free_qadr:self.cable_free_qadr + 2] += shift
                self.initial_cable_translation[:] += shift
                if self._converged_cable_motion:
                    mujoco.mj_forward(self.model, self.data)
                    self._check_directed_spawn()
        elif uses_curved_initial_shape:
            # 所有新实验场景共享随机弯曲初始分布；相同seed可配对比较。
            if self._uses_l12_motion:
                dy = self._l1_spawn_y() - float(base_com_xy[1])
                desired_com_xy = base_com_xy + np.array([dx, dy])
                self.initial_cable_translation[:] = [dx, dy]
            elif self._uses_replay_motion:
                # 普通回放取源起点位置；新复杂回放取快照位置，与复杂静态配对。
                desired_com_xy = (
                    self._initial_shape_com.copy()
                    if self.config.replay_use_snapshot_position
                    else self._replay_placed_com.copy()
                )
                self.initial_cable_translation[:] = (
                    desired_com_xy - base_com_xy
                )
            elif self._uses_initial_shape_bank:
                # 采用快照时刻的源回合实际质心，配对 seed 下形状与位置
                # 均与形变场景中间帧逐点一致。
                desired_com_xy = self._initial_shape_com.copy()
                self.initial_cable_translation[:] = (
                    desired_com_xy - base_com_xy
                )
            else:
                desired_com_xy = base_com_xy + np.array([dx, dy])
                self.initial_cable_translation[:] = [dx, dy]
            self._set_curved_initial_shape(
                desired_com_xy=desired_com_xy,
                randomize=randomize,
                check_rigid_motion_sweep=self._uses_l12_motion,
                tangents_override=(
                    self._initial_shape_tangents
                    if self._uses_initial_shape_bank
                    else None
                ),
            )
        else:
            # 长线缆OOD的初始端点仍放在桌面内，避免长度变化被初始坠桌混淆。
            lower = self.table_xy_min + self.cable_radius - base_cable_xy.min(axis=0)
            upper = self.table_xy_max - self.cable_radius - base_cable_xy.max(axis=0)
            if np.any(lower > upper):
                raise ValueError(
                    "configured cable does not fit on the table at reset: "
                    f"length_scale={self.config.cable_length_scale}"
                )
            dx = float(np.clip(dx, lower[0], upper[0]))
            dy = float(np.clip(dy, lower[1], upper[1]))
            self.initial_cable_translation[:] = [dx, dy]
            self.data.qpos[
                self.cable_free_qadr:self.cable_free_qadr + 3
            ] += [dx, dy, 0.0]
            self._rigid_initial_shape_family = "none"
            self._rigid_initial_tangent_angles[:] = 0.0
            self._rigid_motion_rotation_sign = 1.0

        for obj in self._objects:
            obj.gait_phase = (
                float(self.rng.uniform(0.0, 2.0 * math.pi))
                if randomize and obj.spec.gait is not None
                else 0.0
            )
        self._reset_stochastic_motion(randomize=randomize)
        if self.config.motion_profile_version == "factorized_hidden_velocity_v1":
            self._hidden_velocity_direction = (
                -1.0 if int(self.rng.integers(0, 2)) == 0 else 1.0
            ) if randomize else 1.0
            self.data.qvel[
                self.cable_free_dadr:self.cable_free_dadr + 3
            ] = [0.0, 0.08 * self._hidden_velocity_direction, 0.0]
        else:
            self._hidden_velocity_direction = 1.0
        profile_header = (
            f"{self.config.motion_profile_version}|{self.config.motion_mode}|"
            f"{self.config.motion_regularity}|"
            f"{self.config.disturbance_strength:.17g}|"
            f"{self.config.motion_frequency_scale:.17g}|"
            f"{self.config.shape_motion_scale:.17g}|"
            f"{self.phase_offset:.17g}|{self.spatial_phase:.17g}"
        ).encode("ascii")
        if self._converged_cable_motion:
            profile_header = (
                f"{self.config.cable_motion_version}|{self.config.motion_profile_version}|"
                f"{self.config.motion_mode}|{self.config.motion_regularity}|{self.config.rigid_motion_start_time}|"
                f"{self.phase_offset:.17g}|{self.spatial_phase:.17g}"
            ).encode("ascii")
        if self._bounded_walk is not None:
            profile_header += json.dumps(self._bounded_walk.metadata(), sort_keys=True).encode("ascii")
        if self._initial_rigid_yaw_deg is not None:
            profile_header += f'|simple_rigid_yaw_v3|{self._initial_rigid_yaw_deg:.17g}'.encode('ascii')
        self._two_wave_phases = None
        self._random_bend_torque = None
        if self._single_bend_wave is not None:
            profile_header += np.float64(self._single_bend_wave.phase_rad).tobytes()
            if self._converged_cable_motion:
                profile_header += np.asarray([
                    self._single_bend_wave.frequency_hz, self._single_bend_wave.target_amplitude_rad,
                ]).tobytes()
        if self.config.motion_regularity == MotionRegularity.RANDOM_BEND_LOCAL_Z:
            rng = None
            if randomize:
                rng = self.rng if seed is None else np.random.default_rng([int(seed), 0xB3E])
            self._random_bend_torque = two_wave_drive.RandomBendTorque(self._joint_material_s, rng)
            profile_header += self._random_bend_torque.coefficients.tobytes()
        elif self.config.motion_regularity in INTERNAL_BEND_REGULARITIES and self._single_bend_wave is None:
            # Keep phase draws paired even when the combined scene samples speed.
            phase_rng = self.rng if seed is None else np.random.default_rng([int(seed), 0xB3D])
            self._two_wave_phases = phase_rng.uniform(0, 2 * np.pi, 2) if randomize else np.zeros(2)
            profile_header += self._two_wave_phases.tobytes()
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)
        if self._converged_cable_motion and self._uses_initial_shape_bank:
            # Planar reconstruction can leave a little contact stress. Relax
            # before selecting the placement and storing the motion reference.
            center_before = np.average(self.data.xpos[self.cable_ids, :2], axis=0, weights=self.cable_mass)
            settle_seconds = 15.0 if self.config.motion_mode == "static" else 2.5
            for _ in range(round(settle_seconds / self.model.opt.timestep)):
                mujoco.mj_step(self.model, self.data)
            self.data.time = 0.
            self.data.qvel[:] = 0.
            self.data.qacc_warmstart[:] = 0.
            self.data.qpos[:9] = self.ready_qpos
            mujoco.mj_forward(self.model, self.data)
            center_after = np.average(self.data.xpos[self.cable_ids, :2], axis=0, weights=self.cable_mass)
            self.data.qpos[self.cable_free_qadr:self.cable_free_qadr+2] += center_before - center_after
            self._invalidate_contact_cache()
            mujoco.mj_forward(self.model, self.data)
        self._rigid_reference_xy[:] = self.data.xpos[self.cable_ids, :2]
        self._initial_sector_coverage = None
        self._initial_sector_fraction_used = None
        self._initial_sector_yaw_deg = None
        if self.config.initial_placement_version == 'sector_fraction_v1':
            from .sector_placement import sample_translation
            placement_rng = self.rng if seed is None else np.random.default_rng(int(seed) ^ 0x5EC70)
            shift, coverage, fraction = sample_translation(
                self._rigid_reference_xy, placement_rng,
                self.table_xy_min + self.cable_radius, self.table_xy_max - self.cable_radius,
                self.config.initial_placement_min_fraction, self.config.initial_placement_fallback_fraction)
            self.data.qpos[self.cable_free_qadr:self.cable_free_qadr + 2] += shift
            self.initial_cable_translation[:] += shift
            self._invalidate_contact_cache()
            mujoco.mj_forward(self.model, self.data)
            self._rigid_reference_xy[:] = self.data.xpos[self.cable_ids, :2]
            self._initial_sector_coverage = coverage
            self._initial_sector_fraction_used = fraction
            profile_header += f'|sector_fraction_v1|{coverage:.17g}|{fraction:.17g}'.encode('ascii')
        elif self.config.initial_placement_version in {'sector_fraction_yaw_v2', two_wave_drive.PLACEMENT}:
            from .sector_placement import centerline_centroid, sample_rotated_translation
            placement_rng = self.rng if seed is None else np.random.default_rng(int(seed) ^ 0x5EC70)
            reference = self._rigid_reference_xy.copy()
            centerline_xy = None
            if self.config.initial_placement_version == two_wave_drive.PLACEMENT:
                centerline_xy = centerline_centroid(self.data.xpos[self.cable_ids])[:2]
            yaw, shift, coverage, fraction = sample_rotated_translation(
                reference, placement_rng, self.table_xy_min+self.cable_radius,
                self.table_xy_max-self.cable_radius, self.config.initial_placement_min_fraction,
                centerline_xy=centerline_xy)
            rotation = self._planar_rotation(yaw).T
            center = reference.mean(axis=0)
            root = self.data.qpos[self.cable_free_qadr:self.cable_free_qadr+2].copy()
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
            placement = self.config.initial_placement_version
            profile_header += f'|{placement}|{yaw:.17g}|{coverage:.17g}|{fraction:.17g}'.encode('ascii')
        if self.config.rigid_motion_speed_range is not None:
            profile_header += f'|rigid_speed_range|{self.config.rigid_motion_nominal_speed:.17g}'.encode('ascii')
        if self._converged_cable_motion and self._uses_l12_motion:
            self._check_directed_spawn()
            self.data.qvel[self.cable_free_dadr + 1] = self._rigid_motion_speed()
            mujoco.mj_forward(self.model, self.data)
        self._rigid_reference_com_xy[:] = np.average(
            self._rigid_reference_xy, axis=0, weights=self.cable_mass
        )
        if self._single_bend_wave is not None or (
            self._converged_cable_motion and self.config.motion_mode == "shape"
        ):
            self._single_bend_weights = self.cable_mass / self.cable_mass.sum()
            self._single_bend_anchor_xy = self._single_bend_weights @ self.data.xipos[self.cable_ids, :2]
            self._single_bend_release_reason = None
        if self._uses_replay_motion:
            if self.config.replay_weld_shape:
                self._activate_replay_welds()
            self._replay_anchor_tracked = self._rigid_reference_xy[
                self._replay_tracked_index
            ].copy()
            self._replay_anchor_yaw = 0.0
            self._replay_anchor_index = 0
            self._replay_anchor_elapsed = 0.0
        for obj in self._objects:
            obj.reference_xy = self.data.xpos[
                np.asarray(obj.ids), :2
            ].copy()
            obj.reference_com_xy = np.average(
                obj.reference_xy, axis=0, weights=obj.mass,
            )
            obj.start_com = obj.reference_com_xy.copy()
            obj.lane_origin = obj.reference_com_xy.copy()
        profile_bytes = b"".join((
            profile_header,
            self._stochastic_shape_frequency.tobytes(),
            self._stochastic_shape_direction.tobytes(),
            self._stochastic_shape_phase.tobytes(),
            np.asarray([self._hidden_velocity_direction]).tobytes(),
            self._rigid_reference_xy.tobytes(),
            self._rigid_initial_shape_family.encode("ascii"),
            np.asarray([self._rigid_motion_rotation_sign]).tobytes(),
            (
                f"{self.config.replay_bank}|{self._replay_entry_seed}|"
                f"{self._replay_tracked_index}"
            ).encode("ascii") if self._uses_replay_motion else b"",
        ))
        if self._uses_replay_motion and self.config.replay_controller_version != "legacy_pd_v1":
            profile_bytes += (
                f"|{self.config.replay_controller_version}|{self.config.replay_position_gain:.17g}"
                f"|{self.config.replay_velocity_gain:.17g}|{self.config.replay_yaw_position_gain:.17g}"
                f"|{self.config.replay_yaw_velocity_gain:.17g}"
            ).encode("ascii")
        if not self.config.replay_weld_shape:
            profile_bytes += b"|unwelded_surface_shape_hold"
        self.motion_profile_hash = hashlib.sha256(profile_bytes).hexdigest()
        if self.config.rigid_drive_version != "feedback_v1":
            self.motion_profile_hash = hashlib.sha256(
                (self.motion_profile_hash + "|" + self.config.rigid_drive_version).encode("ascii")
            ).hexdigest()

        self.grasp_state = None
        self._material_grasp_states = None
        self.success_hold = 0.0
        self._success_hold_object_index = None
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
        self._replay_elapsed = 0.0
        self._replay_was_suspended = False
        self._replay_contact_blocked = False
        self._replay_gripper_contact_count = 0
        self._replay_last_gripper_contact_time = -math.inf
        self._replay_obstruction_started_at = None
        self._replay_obstruction_geom_pairs = set()
        self._replay_motion_progress_ratio = None
        self._replay_motion_lag_m = None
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
        self._geometric_safety_filter_count = 0
        self._geometric_safety_fence_steps = 0
        self._geometric_safety_filter.total_probe_count = 0
        self._geometric_safety_filter.last_probe_count = 0
        self._last_geometric_safety = self._geometric_safety_filter.last.copy()
        self._max_abs_actual_arm_velocity[:] = 0.0
        self._max_abs_pre_limit_arm_velocity[:] = 0.0
        self._max_actual_hand_linear_speed = 0.0
        self._max_actual_hand_angular_speed = 0.0
        self._max_pre_limit_hand_linear_speed = 0.0
        self._max_pre_limit_hand_angular_speed = 0.0
        self._dynamicvla_camera_frame_time = None
        self._dynamicvla_camera_frames.clear()
        self.trial_index += 1
        self._replay_force_tape = None
        self._replay_force_compiler = None
        self._last_ungated_scene_force[:] = 0.
        self._last_ungated_rigid_force[:] = 0.
        self._last_replay_force_grounded[:] = False
        self._surface_supported[:] = False
        self._surface_table_gaps[:] = np.inf
        if self._uses_force_replay:
            from .force_replay import prepare_force_replay
            self._replay_force_compiler = prepare_force_replay(self)
        return self.observation(), self.info()

    @cached_contact_reads
    def step(
        self, action: np.ndarray, *, ik_command: IKExecutionCommand | None = None,
    ) -> tuple[dict, float, bool, bool, dict]:
        """一个50 Hz控制动作内部执行十个500 Hz物理子步。"""
        # action裁剪。
        action = np.asarray(action, dtype=float)
        if action.shape != (8,):
            raise ValueError(f"Expected action shape (8,), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError("Action values must be finite")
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
            if self._converged_cable_motion:
                # The arm gravity feedforward owns its separate applied-force slice.
                self.data.qfrc_applied[self.cable_free_dadr:] = 0.
            self._apply_cable_disturbance()
            # 执行动作
            continuous_execution = self._uses_continuous_execution_reference()
            if continuous_execution:
                # The final coordinated projection below owns both speed and
                # table protection; do not first reset targets to current q.
                guarded_action, velocity_guard_active = applied_action.copy(), False
            else:
                guarded_action, velocity_guard_active = (
                    self._velocity_guarded_action(applied_action)
                )
            (
                guarded_action,
                geometric_safety_fence_active,
                geometric_safety_abort,
            ) = (
                self._geometric_safety_filter.fence(
                    self.data,
                    self.arm_qpos_adr,
                    self.arm_dof_adr,
                    guarded_action,
                    enabled=self.config.geometric_safety_enabled,
                    timestep=self.model.opt.timestep,
                )
            )
            self._geometric_safety_fence_steps += int(
                geometric_safety_fence_active
            )
            if geometric_safety_abort:
                self.last_termination_reason = "geometric_safety_violation"
                truncated = True
                break
            if self.config.table_execution_guard_enabled or continuous_execution:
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
            if self._geometric_safety_filter.last_predicted_step_safe and not self._gravity_ff_enabled:
                # The near-table trial step was already advanced on the
                # reusable probe data; commit that exact state instead of
                # integrating the real data a second, slightly different way.
                mujoco.mj_copyData(
                    self.data, self.model, self._geometric_safety_filter.probe_data
                )
                self._geometric_safety_filter.last_predicted_step_safe = False
                pre_limit_qvel = self.data.qvel.copy()
            else:
                self._geometric_safety_filter.last_predicted_step_safe = False
                pre_limit_qvel = self._physics_step()
            self._record_actual_robot_velocity(
                velocity_guard_active, pre_limit_qvel
            )
            if self.physics_step_observer is not None:
                self.physics_step_observer()

            # 更新抓取候选
            self._last_contact_count = len(self._finger_contact_pairs())
            self._update_physical_grasp_state(gripper_closed)
            self._update_rigid_motion_suspension_state()
            self._update_target_object()

            # 任务成功所要求的几何条件检查
            last_qualification = self._success_qualification(gripper_closed)
            # Optional task predicate changes scoring only, never contact or motion.
            task_filter = getattr(self, "task_success_filter", None)
            if task_filter is not None:
                self._update_material_grasp_states()
                last_qualification = bool(task_filter(last_qualification))
            if self.config.public_success_version == PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION:
                if last_qualification:
                    target_object_index = int(self._target_object)
                    if self._success_hold_object_index != target_object_index:
                        self.success_hold = 0.0
                        self._success_hold_object_index = target_object_index
                else:
                    self._success_hold_object_index = None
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
            if rigid_motion_boundary_crossed:
                self.last_termination_reason = "rigid_motion_boundary_crossed"
            elif self.data.time >= self.config.episode_seconds:
                self.last_termination_reason = "episode_time_limit"
            truncated = self.last_termination_reason is not None
            if truncated:
                break

        success = self.ever_success
        info = self.info()
        reward = float(last_qualification) + 5.0 * float(success)
        return self.observation(), reward, success, truncated, info

    def _arm_motion_start_time(self) -> float:
        """Honor an explicit scene wait before legacy mode/start-protocol rules."""
        if self.config.arm_motion_start_delay > 0.0:
            return float(self.config.arm_motion_start_delay)
        if self.config.arm_motion_start_immediate:
            return 0.0
        if self.config.motion_mode not in {"rigid", "combined"}:
            return float(self.config.arm_motion_start_delay)
        control_dt = float(
            self.model.opt.timestep * max(1, self.config.frame_skip)
        )
        if self._uses_replay_motion:
            # 与库源场景的机械臂解锁时刻对齐：shape 源立即释放，
            # rigid/combined 源沿用 0.8 s 延迟。
            if self._replay_source_motion_mode == "shape":
                return 0.0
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
        arm_motion_start_time = self._arm_motion_start_time()
        arm_motion_delayed = self.data.time < arm_motion_start_time
        if (ik_command is not None and not arm_motion_delayed
                and not self.config.geometric_safety_enabled):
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

        # The optional historical geometry filter retains its common path.
        # The 500 Hz table execution guard runs later, inside step().
        safe_arm_target, safety_info = self._geometric_safety_filter.project(
            self.data,
            self.arm_qpos_adr,
            applied_action[:7],
            start_qpos=self._last_applied_action[:7],
            arm_dof_adr=self.arm_dof_adr,
            control_dt=control_dt,
            enabled=self.config.geometric_safety_enabled,
        )
        applied_action[:7] = safe_arm_target
        self._last_geometric_safety = safety_info
        self._geometric_safety_filter_count += int(safety_info["active"])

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
                    and self.config.arm_velocity_limits_enabled
                    and not self.config.geometric_safety_enabled)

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
        return dict(version=("panda_shared_base_enhanced6_v1" if self.robot == "panda"
                             and self.config.controller_profile != "legacy" else "original_v1"),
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
        if self.config.table_execution_guard_enabled and profile == "legacy":
            raise ValueError("Table execution guard requires an enhanced6/enhanced7 controller")
        if self._profile_actuation_initialized and profile == "legacy":
            raise ValueError("cannot revert an initialized model's actuator gains in-place")
        if self._profile_actuation_initialized and profile != self.config.controller_profile:
            raise ValueError("Reconstruct the environment to switch controller versions")
        if (profile in FULL6_CONTROLLER_PROFILES and self.robot == "panda"
                and self.robot_spec.base_offset != ROBOT_SPECS["nero"].base_offset):
            raise ValueError("Construct Panda with enhanced6 before compiling its task-frame layout")
        configure_profile(self.config, profile)
        if profile in FULL6_CONTROLLER_PROFILES:
            if not self._profile_actuation_initialized:
                # Absolute NERO gains, not another multiplier on native XML.
                # Panda keeps its native actuation and force limits.
                if self.robot == "nero":
                    self.configure_nero_pd_gains(self.config.nero_pd_gain_profile or (
                        "reference_v1" if profile == "enhanced7_continuous_v1" else "amplified_v1"))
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
        if profile == "reference_v1":
            kp, kd = NERO_REFERENCE_KP, NERO_REFERENCE_KD
        elif profile == "amplified_v1":
            kp, kd = NERO_AMPLIFIED_KP, NERO_AMPLIFIED_KD
        else:
            raise ValueError("Unknown NERO PD gain profile")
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
            "target_object_index": int(self._target_object),
            "object_positions": [
                self.data.xpos[np.asarray(obj.ids)].copy()
                for obj in self._objects
            ],
            "object_families": [
                obj.spec.family for obj in self._objects
            ],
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
        force_compiler_parameters = None
        if self._uses_force_replay and self._uses_replay_motion:
            from .force_replay import FORCE_COMPILER_PARAMETERS
            force_compiler_parameters = dict(FORCE_COMPILER_PARAMETERS)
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
        uses_rigid_motion = (
            self.config.motion_profile_version in RIGID_STYLE_PROFILES
        )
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
            "motion_regularity": self.config.motion_regularity,
            **({"two_wave_drive": {
                "wavenumbers": two_wave_drive.WAVENUMBERS,
                "frequencies_hz": two_wave_drive.FREQUENCIES_HZ,
                "directions": two_wave_drive.DIRECTIONS,
                "torque_nm_per_wave": two_wave_drive.TORQUE_NM_PER_WAVE,
                "phases_rad": self._two_wave_phases.tolist(),
            }} if self._two_wave_phases is not None else {}),
            **({"bend_torque_axis": "child_local_z"} if self.config.motion_regularity in {
                MotionRegularity.TWO_WAVE_LOCAL_Z, MotionRegularity.RANDOM_BEND_LOCAL_Z,
                MotionRegularity.SINGLE_WAVE_LOCAL_Z, MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z,
            } else {}),
            **({"single_bend_wave": {
                "frequency_hz": self._single_bend_wave.frequency_hz,
                "phase_rad": self._single_bend_wave.phase_rad,
                **({
                    "control": "angle_feedback",
                    "target_amplitude_rad": self._single_bend_wave.target_amplitude_rad,
                    "target_period_s": self._single_bend_wave.target_period_s,
                    "position_gain_nm_per_rad": self._single_bend_wave.angle_stiffness_nm_per_rad,
                    "velocity_gain_nm_s_per_rad": self._single_bend_wave.angle_damping_nm_s_per_rad,
                    "torque_limit_nm": self._single_bend_wave.angle_torque_limit_nm,
                } if self._single_bend_wave.angle_tracking else {
                    "control": "open_loop_torque",
                    "torque_amplitude_nm": self._single_bend_wave.torque_amplitude_nm,
                    "torque_phase_lead_rad": self._single_bend_wave.torque_phase_lead_rad,
                }),
                "center_anchor_xy_m": self._single_bend_anchor_xy.tolist(),
                "center_release_reason": self._single_bend_release_reason,
            }} if self._single_bend_wave is not None else {}),
            **({"random_bend_drive": {
                "sample_period_s": self._random_bend_torque.sample_period_s,
                "correlation_time_s": self._random_bend_torque.correlation_time_s,
                "sigma_nm": self._random_bend_torque.sigma_nm,
                "limit_nm": self._random_bend_torque.limit_nm,
                "coefficients_nm": self._random_bend_torque.coefficients.tolist(),
            }} if self._random_bend_torque is not None else {}),
            "motion_frequency_scale": self.config.motion_frequency_scale,
            "hidden_velocity_direction": self._hidden_velocity_direction,
            "disturbance_strength": self.config.disturbance_strength,
            "shape_motion_scale": self.config.shape_motion_scale,
            "rigid_translation_scale": self.config.rigid_translation_scale,
            "rigid_rotation_scale": self.config.rigid_rotation_scale,
            "motion_profile_hash": self.motion_profile_hash,
            "rigid_motion_duration": (
                self._rigid_motion_duration() if uses_rigid_motion else None
            ),
            "rigid_motion_nominal_finished": self.rigid_motion_nominal_finished,
            "rigid_motion_exit_y": (
                self.config.rigid_motion_exit_y if uses_rigid_motion else None
            ),
            "rigid_motion_control": (
                "table_supported_velocity_v1" if self._uses_surface_drive
                else "material_force_tape_v5" if self._uses_force_replay
                else "actual_progress_velocity_v1" if uses_rigid_motion else None
            ),
            "arm_motion_start_time": arm_motion_start_time,
            "arm_motion_delayed": bool(
                self.data.time < arm_motion_start_time
            ),
            "rigid_path_position_gain": self.config.rigid_path_position_gain,
            "rigid_velocity_gain": self.config.rigid_velocity_gain,
            "rigid_translation_max_acceleration": (
                self.config.rigid_translation_max_acceleration
                if not self._uses_force_replay else None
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
            "replay_contact_blocked": self._replay_contact_blocked,
            "replay_gripper_contact_count": self._replay_gripper_contact_count,
            "replay_motion_progress_ratio": self._replay_motion_progress_ratio,
            "replay_motion_lag_m": self._replay_motion_lag_m,
            "replay_suspension_reason": (
                "confirmed_grasp" if self.rigid_motion_suspended and self.grasp_confirmed
                else (
                    "gripper_obstruction" if self.config.replay_controller_version == "continuous_ff_v4"
                    else "gripper_contact"
                ) if self._replay_contact_blocked else None
            ),
            "termination_reason": self.last_termination_reason,
            "initial_shape_family": self._rigid_initial_shape_family,
            "rigid_initial_shape_family": self._rigid_initial_shape_family,
            "rigid_motion_rotation_sign": self._rigid_motion_rotation_sign,
            "rigid_motion_rotation_total_rad": (
                (
                    float(self._replay_yaw[-1])
                    if self._uses_replay_motion
                    else self._rigid_motion_rotation_target(
                        self.config.rigid_motion_start_time + self._rigid_motion_duration()
                    )
                ) if uses_rigid_motion and self._bounded_walk is None else None
            ),
            "replay_bank": (
                self.config.replay_bank if self._uses_replay_motion else None
            ),
            "replay_entry_index": (
                self._replay_entry if self._uses_replay_motion else None
            ),
            "replay_entry_seed": (
                self._replay_entry_seed if self._uses_replay_motion else None
            ),
            "replay_tracked_index": (
                self._replay_tracked_index if self._uses_replay_motion else None
            ),
            "replay_elapsed": (
                float(self._replay_elapsed) if self._uses_replay_motion else None
            ),
            "replay_controller_version": (
                self.config.replay_controller_version if self._uses_replay_motion else None
            ),
            "replay_force_tape_sha256": (
                self._replay_force_tape.sha256 if self._replay_force_tape is not None else None
            ),
            "replay_force_max_node_force_n": (
                self._replay_force_tape.max_node_force_n
                if self._replay_force_tape is not None else None
            ),
            "replay_force_compiler_parameters": force_compiler_parameters,
            "rigid_drive_version": self.config.rigid_drive_version,
            "surface_drive_grounded_nodes": (
                int(self._last_replay_force_grounded.sum()) if self._uses_surface_drive else None
            ),
            "surface_drive_elapsed": self._replay_elapsed if self._uses_surface_drive else None,
            "rigid_force_elapsed": self._replay_elapsed if self._uses_force_replay else None,
            "replay_force_tape_step": (
                self._replay_force_tape.index(self.data.time) if self._replay_force_tape is not None else None
            ),
            "replay_force_grounded_nodes": (
                int(self._last_replay_force_grounded.sum()) if self._uses_force_replay else None
            ),
            "replay_source_motion_mode": (
                self._replay_source_motion_mode
                if self._uses_replay_motion else None
            ),
            "initial_shape_bank": (
                self.config.initial_shape_bank
                if self._uses_initial_shape_bank else None
            ),
            "initial_shape_entry": self._initial_shape_entry,
            "initial_placement_version": self.config.initial_placement_version,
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
            "cable_friction_scale": self.config.cable_friction_scale,
            "robot_motion_limit_profile": self.config.robot_motion_limit_profile,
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
            "geometric_safety_enabled": self.config.geometric_safety_enabled,
            "geometric_safety_geom_count": len(self.geometric_safety_geom_ids),
            "geometric_safety_filter_count": self._geometric_safety_filter_count,
            "geometric_safety_fence_steps": self._geometric_safety_fence_steps,
            "geometric_safety_probe_count": (
                self._geometric_safety_filter.total_probe_count
            ),
            "geometric_safety_filter_active": bool(
                self._last_geometric_safety["active"]
            ),
            "geometric_safety_projection_alpha": float(
                self._last_geometric_safety["alpha"]
            ),
            "geometric_safety_min_distance": float(
                self._geometric_safety_filter.minimum_clearance(self.data)
            ),
            "geometric_safety_predicted_distance": float(
                self._last_geometric_safety["predicted_distance"]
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
            "lifted_fraction": float(np.mean(
                cable_positions[
                    self._object_slices[
                        self._object_of_body.get(
                            self.grasp_state.body_id
                            if self.grasp_state is not None
                            else self.target_body_id,
                            self._target_object,
                        )
                    ], 2
                ] > 0.055
            )),
            "target_object_index": int(self._target_object),
            "object_families": [
                obj.spec.family for obj in self._objects
            ],
            "object_coms": [
                np.average(
                    self.data.xpos[np.asarray(obj.ids), :2],
                    axis=0, weights=obj.mass,
                ).tolist()
                for obj in self._objects
            ],
            "objects_exited": int(sum(
                obj.exited for obj in self._objects
            )),
            "object_progress": [
                float(obj.progress) for obj in self._objects
            ],
            "success_hold": self.success_hold,
            "success_now": self.success_now,
            "success": self.ever_success,
            "grasp_break_count": len(self.grasp_break_history),
            "grasp_judgement_version": "physical_holding_v3_no_aperture",
            "public_success_version": self.config.public_success_version,
            "success_highest_node_z": self._success_lift_geometry()[0],
            "success_lifted_fraction": self._success_lift_geometry()[1],
            "success_height_qualified": self._success_height_qualified(),
            "success_hold_object_index": self._success_hold_object_index,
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
        """Suspend for grasp, or sustained measured obstruction in current replay.

        覆盖 L1/L2 扫描和 ``rigid_replay_v1`` 回放：确认抓取期间整体驱动
        与回放时钟一起暂停，松开后从暂停处续走而不是追赶进度。
        """
        if self._uses_force_replay or self._uses_surface_drive:
            # Grasp/contact still participate in task judgement. Neither tape
            # playback nor live surface feedback pauses or reanchors on grasp.
            self.rigid_motion_suspended = False
            self._replay_contact_blocked = False
            self._replay_was_suspended = False
            self._replay_gripper_contact_count = self._replay_gripper_contact_count_now()
            return
        was_contact_blocked = self._replay_contact_blocked
        self._replay_gripper_contact_count = 0
        self._replay_contact_blocked = False
        self._replay_motion_progress_ratio = None
        self._replay_motion_lag_m = None
        confirmed = self.grasp_confirmed
        version = self.config.replay_controller_version
        if self._uses_replay_motion and version in {"continuous_ff_v3", "continuous_ff_v4"}:
            self._replay_gripper_contact_count = self._replay_gripper_contact_count_now()
            if self._replay_gripper_contact_count:
                self._replay_last_gripper_contact_time = float(self.data.time)
            if version == "continuous_ff_v4" and was_contact_blocked and self._replay_obstruction_still_near():
                # Unloading a real obstruction may remove solver contacts by
                # micrometres. That is not evidence the obstacle was removed.
                self._replay_last_gripper_contact_time = float(self.data.time)
            contact_recent = (
                self.data.time - self._replay_last_gripper_contact_time
                < REPLAY_CONTACT_CLEAR_SECONDS - 1e-12
            )
            if version == "continuous_ff_v3":
                self._replay_contact_blocked = contact_recent
            elif was_contact_blocked:
                self._replay_contact_blocked = contact_recent
                self._replay_obstruction_started_at = None
            elif not confirmed and self._replay_gripper_contact_count and self._replay_obstruction_evidence():
                if self._replay_obstruction_started_at is None:
                    self._replay_obstruction_started_at = float(self.data.time)
                self._replay_contact_blocked = (
                    self.data.time - self._replay_obstruction_started_at
                    >= REPLAY_OBSTRUCTION_CONFIRM_SECONDS - 1e-12
                )
                if self._replay_contact_blocked:
                    self._replay_obstruction_geom_pairs = set(self._replay_gripper_contact_geom_pairs())
            else:
                self._replay_obstruction_started_at = None
            if version == "continuous_ff_v4" and not self._replay_contact_blocked:
                self._replay_obstruction_geom_pairs.clear()
        self.rigid_motion_suspended = bool(
            self.config.motion_profile_version in RIGID_STYLE_PROFILES
            and (confirmed or self._replay_contact_blocked)
        )
        was_suspended = getattr(self, "_replay_was_suspended", False)
        if self.rigid_motion_suspended and confirmed:
            # Preserve the old field as an "ever released" diagnostic so
            # existing episode logs remain comparable.
            self.rigid_motion_released = True
        if was_suspended and not self.rigid_motion_suspended and self._uses_replay_motion:
            self._replay_reanchor()
        self._replay_was_suspended = self.rigid_motion_suspended

    def _replay_gripper_contact_count_now(self) -> int:
        return len(self._replay_gripper_contact_geom_pairs())

    def _replay_gripper_contact_bodies(self) -> list[int]:
        return [int(self.model.geom_bodyid[cable]) for _, cable in self._replay_gripper_contact_geom_pairs()]

    def _replay_gripper_contact_geom_pairs(self) -> list[tuple[int, int]]:
        """Any finger/palm cable contact, including unilateral or outer surfaces.

        Contact is evidence to inspect, not sufficient to pause the v4 drive.
        Positive-distance margins, table and visual-only geoms do not count.
        """
        pairs = []
        for contact in self.data.contact[:self.data.ncon]:
            if contact.dist > 0.0:
                continue
            g1, g2 = int(contact.geom1), int(contact.geom2)
            if g1 in self.replay_gripper_geom_ids and int(self.model.geom_bodyid[g2]) in self.cable_set:
                pairs.append((g1, g2))
            elif g2 in self.replay_gripper_geom_ids and int(self.model.geom_bodyid[g1]) in self.cable_set:
                pairs.append((g2, g1))
        return pairs

    def _replay_obstruction_still_near(self) -> bool:
        # Only inspect pairs from a confirmed sustained obstruction. Mere
        # proximity or a fresh touch cannot activate this latch.
        return any(
            mujoco.mj_geomDistance(
                self.model, self.data, gripper, cable,
                2.*REPLAY_OBSTRUCTION_CLEARANCE, None,
            ) <= REPLAY_OBSTRUCTION_CLEARANCE
            for gripper, cable in self._replay_obstruction_geom_pairs
        )

    def _replay_obstruction_evidence(self) -> bool:
        """Contacted material nodes must actually lag and stop progressing.

        Use planar rigid material velocities, including yaw, rather than COM
        speed alone. A glancing/sliding contact or a naturally stationary
        reference is not obstruction. Repeated contacts on one node count once.
        """
        bodies = sorted(set(self._replay_gripper_contact_bodies()))
        if not bodies:
            return False
        indices = np.array([self.cable_index[body] for body in bodies])
        position, velocity, _, yaw, rate, _ = self._continuous_replay_targets()
        relative = (
            self._rigid_reference_xy[indices] - self._rigid_reference_com_xy
        ) @ self._planar_rotation(yaw)
        desired_velocity = velocity + rate * np.column_stack((-relative[:, 1], relative[:, 0]))
        speed_squared = float(np.sum(desired_velocity**2))
        if math.sqrt(speed_squared / len(bodies)) < REPLAY_OBSTRUCTION_MIN_SPEED:
            return False
        actual_velocity = np.array([self.body_linear_velocity(body)[:2] for body in bodies])
        error = position + relative - self.data.xpos[bodies, :2]
        self._replay_motion_progress_ratio = float(np.sum(actual_velocity * desired_velocity) / speed_squared)
        self._replay_motion_lag_m = float(
            np.sum(error * desired_velocity) / np.sum(np.linalg.norm(desired_velocity, axis=1))
        )
        return (
            self._replay_motion_progress_ratio < REPLAY_OBSTRUCTION_MAX_PROGRESS
            and self._replay_motion_lag_m > REPLAY_OBSTRUCTION_MIN_LAG
        )

    def _replay_reanchor(self) -> None:
        """抓取松开后把回放参考重锚到线缆当前实际位姿。

        悬挂期间回放时钟冻结，但夹爪可能已把线缆拖离暂停位姿；直接恢复
        冻结参考会产生一段高速「追赶」运动。这里把参考轨迹平移/旋转到
        当前位姿：后续只回放剩余的相对运动，追踪节点无跳变续走。
        """
        index = self._replay_index()
        _, current_yaw = self._current_rigid_pose()
        self._replay_anchor_tracked = self.data.xpos[
            self.cable_ids[self._replay_tracked_index], :2
        ].copy()
        self._replay_anchor_yaw = float(current_yaw)
        self._replay_anchor_index = index
        self._replay_anchor_elapsed = float(self._replay_elapsed)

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
            center_object = self._node_object[center_index]
            radius = self.config.confirmed_grasp_contact_index_radius
            raw_pairs = [
                (body_id, finger_id)
                for body_id, finger_id in self._finger_body_contact_pairs()
                if (
                    abs(self.cable_index[body_id] - center_index) <= radius
                    and self._node_object[self.cable_index[body_id]]
                    == center_object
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
            object_index = self._node_object[index]
            object_slice = self._object_slices[object_index]
            neighborhood = set(
                self.cable_ids[
                    max(object_slice.start, index - radius):
                    min(object_slice.stop, index + radius + 1)
                ]
            )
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
            object_index = self._node_object[index]
            if np.linalg.norm(self.data.xpos[state.body_id] - self.pad_center_position) > 1.5 * self.config.max_pad_distance:
                continue
            neighbors = [body for body in pending
                         if self._node_object[self.cable_index[body]] == object_index
                         and abs(self.cable_index[body] - index) <= radius]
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
                           if self._node_object[self.cable_index[body]] == object_index
                           and abs(self.cable_index[body] - index) <= self.config.confirmed_grasp_contact_index_radius}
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
        object_index = self._node_object[center]
        fingers = {
            finger for body, finger in self._finger_contact_pairs()
            if self._node_object[self.cable_index[body]] == object_index
            and abs(self.cable_index[body] - center)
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
        object_slice = self._object_slices[
            self._object_of_body[body_id]
        ]
        cable_z = self.data.xpos[
            self.cable_ids[object_slice], 2
        ]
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
        object_slice = self._object_slices[int(self._target_object)]
        cable_z = self.data.xpos[self.cable_ids[object_slice], 2]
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

    def _sample_initial_tangents(
        self, randomize: bool, obj: "_ObjectRuntime | None" = None,
    ) -> np.ndarray:
        """生成长度不变、无自交的C/S/样条型平面初始构型。"""

        node_count = len(obj.ids) if obj is not None else len(self.cable_ids)
        segment_s = np.linspace(0.0, 1.0, node_count - 1)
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

        if obj is not None:
            obj.shape_family = family
            obj.rotation_sign = rotation_sign
            obj.initial_tangent_angles = tangents
        else:
            # 单线缆路径：可选的整体朝向偏置（initial_cable_yaw_deg），
            # 多对象场景不套用——各对象朝向由布局/步态航向决定。
            tangents = tangents + math.radians(
                self.config.initial_cable_yaw_deg
            )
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
        obj: "_ObjectRuntime | None" = None,
        sweep: list[tuple[np.ndarray, float]] | None = None,
        tangents_override: np.ndarray | None = None,
    ) -> None:
        """直接设置球关节得到弯曲构型，并确保所需扫掠范围位于桌内。

        ``sweep`` 为 ``(path_xy, yaw)`` 采样序列；``None`` 时对象 0 沿用
        L1/L2 扫掠校验（``check_rigid_motion_sweep=True``），否则仅检查
        静止构型占位。``tangents_override`` 非空时覆盖参数化初始形状，
        直接使用给定的各段平面朝向角（如轨迹库中间帧构型）。
        """

        if obj is None:
            obj = self._objects[0]
        ids = np.asarray(obj.ids, dtype=int)
        if tangents_override is None:
            tangents = self._sample_initial_tangents(
                randomize, obj=obj if obj is not self._objects[0] else None,
            )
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
                self._sample_initial_tangents(
                    randomize, obj=obj if obj is not self._objects[0] else None,
                )
            if obj is self._objects[0]:
                self._rigid_initial_shape_family = "bank"
                if not check_rigid_motion_sweep:
                    self._rigid_motion_rotation_sign = 1.0
                self._rigid_initial_tangent_angles[: tangents.size] = tangents
            else:
                obj.shape_family = "bank"
                if not check_rigid_motion_sweep:
                    obj.rotation_sign = 1.0
                obj.initial_tangent_angles = tangents
        root_quaternion = self.data.qpos[
            obj.free_qadr + 3:obj.free_qadr + 7
        ]
        root_quaternion[:] = [
            math.cos(0.5 * tangents[0]), 0.0, 0.0,
            math.sin(0.5 * tangents[0]),
        ]
        for index, qpos_address in enumerate(obj.ball_qadr):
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
        current_com = np.average(current_xy, axis=0, weights=obj.mass)
        relative = current_xy - current_com
        margin = obj.radius + 0.01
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
                yaw = self._rigid_motion_rotation_target(float(time_value))
                swept = path + relative @ self._planar_rotation(yaw)
                minimum_offset = np.minimum(minimum_offset, swept.min(axis=0))
                maximum_offset = np.maximum(maximum_offset, swept.max(axis=0))
        elif sweep is not None:
            for path, yaw in sweep:
                swept = np.asarray(path, dtype=float) + relative @ (
                    self._planar_rotation(yaw)
                )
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
        if obj is self._objects[0]:
            self.initial_cable_translation[:] += start_com - desired_com_xy
        self.data.qpos[
            obj.free_qadr:obj.free_qadr + 2
        ] += start_com - current_com
        self.data.qvel[
            obj.free_dadr:obj.free_dadr + 6
        ] = 0.0
        self._invalidate_contact_cache()
        mujoco.mj_forward(self.model, self.data)

    def _cable_table_contact_mask(self) -> np.ndarray:
        """返回与桌面实际接触的线缆节点掩码（用上一步求解的接触对）。"""

        mask = np.zeros(len(self.cable_ids), dtype=bool)
        table_geom = self.table_geom_id
        for contact in self.data.contact[: self.data.ncon]:
            cable_geom = -1
            if int(contact.geom1) == table_geom:
                cable_geom = int(contact.geom2)
            elif int(contact.geom2) == table_geom:
                cable_geom = int(contact.geom1)
            if cable_geom < 0:
                continue
            body = int(self.model.geom_bodyid[cable_geom])
            if body in self.cable_set:
                mask[self.cable_index[body]] = True
        return mask

    def _check_directed_spawn(self) -> None:
        points = self.data.xpos[self.cable_ids, :2]
        if np.any(points < self.table_xy_min + self.cable_radius) or np.any(
            points > self.table_xy_max - self.cable_radius
        ):
            raise ValueError("The early-start cable does not fit on the tabletop")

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
        wave = self._single_bend_wave
        time_s = float(self.data.time)
        if wave.angle_tracking:
            if not self._converged_cable_motion:
                mujoco.mj_kinematics(self.model, self.data)
            self._apply_single_bend_feedback(time_s)
        else:
            self._apply_local_bend_torques(wave.torques(time_s))
        self._last_ungated_scene_force[:] = 0.
        if self._converged_cable_motion:
            self._apply_bend_sector_restoration()
            return
        if self._single_bend_release_reason is not None:
            return

        positions = self.data.xipos[self.cable_ids]
        center = self._single_bend_weights @ positions
        table = self.table_geom_id
        table_z = self.data.geom_xpos[table, 2] + self.model.geom_size[table, 2]
        if center[2] > table_z + wave.center_release_height_m:
            self._single_bend_release_reason = "lift"
            return
        for contact in self.data.contact:
            if contact.efc_address < 0:
                continue
            first, second = int(contact.geom1), int(contact.geom2)
            bodies = self.model.geom_bodyid
            if ((first in self.pad_geom_ids and int(bodies[second]) in self.cable_set)
                    or (second in self.pad_geom_ids and int(bodies[first]) in self.cable_set)):
                self._single_bend_release_reason = "pad_contact"
                return

        spatial = self.data.cvel[self.cable_ids]
        roots = self.model.body_rootid[self.cable_ids]
        velocities = spatial[:, 3:] + np.cross(spatial[:, :3], positions - self.data.subtree_com[roots])
        force = -wave.center_stiffness_n_per_m * (center[:2] - self._single_bend_anchor_xy)
        force -= wave.center_damping_ns_per_m * (self._single_bend_weights @ velocities[:, :2])
        force *= min(1., wave.center_force_limit_n / max(1e-12, float(np.linalg.norm(force))))
        middle = len(self.cable_ids) // 2
        self._last_ungated_scene_force[middle, :2] = force
        self.data.xfrc_applied[self.cable_ids[middle], :2] += force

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
        """按场景组合静止、整体运动和局部形变三个可审计分量。"""

        self._internal_bend_torque_rms = 0.
        if self._single_bend_wave is not None:
            self._apply_single_bend_wave()
            return
        if self._random_bend_torque is not None:
            self._apply_local_bend_torques(self._random_bend_torque.at_time(float(self.data.time)))
        elif self.config.motion_regularity == MotionRegularity.TWO_WAVE_LOCAL_Z:
            self._apply_local_bend_torques(two_wave_drive.joint_torques(
                self._joint_material_s, float(self.data.time), self._two_wave_phases,
            ))
        elif self._two_wave_phases is not None:
            self.data.xfrc_applied[self.cable_ids, 5] += two_wave_drive.body_torques_z(
                self._joint_material_s, float(self.data.time), self._two_wave_phases,
            )
        if self._converged_cable_motion and self.config.motion_mode == "shape":
            self._last_ungated_scene_force[:] = 0.
            self._apply_bend_sector_restoration()
            return
        if self._two_wave_phases is not None and not self._internal_bend_torque_rms:
            torques = two_wave_drive.joint_torques(
                self._joint_material_s, float(self.data.time), self._two_wave_phases,
            )
            self._internal_bend_torque_rms = float(np.sqrt(np.mean(np.square(torques))))
        if self._uses_surface_drive:
            self._apply_surface_velocity_drive()
            return
        if self._uses_force_replay:
            self._apply_replay_force_tape()
            return

        if self.config._uses_object_scene:
            self._apply_objects_drive()
            return

        elapsed_time = float(self.data.time)
        temporal_direction = (
            self._hidden_velocity_direction
            if self.config.motion_profile_version == "factorized_hidden_velocity_v1"
            else 1.0
        )
        t = (
            self.phase_offset
            + temporal_direction * self.config.motion_frequency_scale * elapsed_time
        )
        p = self.spatial_phase

        shape = np.zeros((len(self.cable_ids), 3))
        translation = np.zeros_like(shape)
        rotation = np.zeros_like(shape)
        shape_hold = np.zeros_like(shape)

        if self.config.motion_mode in {"shape", "combined"}:
            shape = self._shape_acceleration(t, p)
        if self.config.motion_mode in {"rigid", "combined"}:
            # All rigid motion is now an explicit L1/L2 single pass.  It stops
            # during confirmed bilateral grasp and resumes after grasp loss or
            # an active-open command; combined shape motion always continues.
            if not self.rigid_motion_suspended:
                velocity_xy = np.array([
                    self.body_linear_velocity(body_id)[:2]
                    for body_id in self.cable_ids
                ])
                translation, rotation = self._rigid_motion_acceleration(
                    elapsed_time, velocity_xy
                )
                if self.config.motion_mode == "rigid":
                    shape_hold = self._rigid_shape_hold_acceleration(
                        elapsed_time, velocity_xy
                    )
                if self._uses_replay_motion:
                    # 回放时钟随真实驱动同步前进；悬挂期间暂停，语义与
                    # L1/L2 的进度式路径一致（抓取松开后续走而非补时）。
                    self._replay_elapsed += float(self.model.opt.timestep) * self.config.replay_time_scale

        self._last_ungated_scene_force[:] = self.cable_mass[:, None] * (
            shape + translation + rotation + shape_hold
        )
        self._last_ungated_rigid_force[:] = self.cable_mass[:, None] * (
            translation + rotation + shape_hold
        )
        if (
            self.config.rigid_motion_contact_only
            and self.config.motion_mode in {"rigid", "combined"}
        ):
            grounded = self._cable_table_contact_mask()
            translation[~grounded] = 0.0
            rotation[~grounded] = 0.0
            shape_hold[~grounded] = 0.0

        intended = shape + translation + rotation + shape_hold

        # 记录统计
        self._last_shape_acceleration[:] = shape
        self._last_rigid_translation_acceleration[:] = translation
        self._last_rigid_rotation_acceleration[:] = rotation
        self._last_rigid_shape_hold_acceleration[:] = shape_hold
        # 施加外力
        self.data.xfrc_applied[self.cable_ids, :3] += (
            self.cable_mass[:, None] * intended
        )

    @property
    def _uses_surface_drive(self) -> bool:
        return getattr(self.config, "rigid_drive_version", "feedback_v1") == "surface_velocity_v1"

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
        if self._converged_cable_motion and self.rigid_motion_suspended:
            grounded[:] = False
        self._last_replay_force_grounded[:] = grounded
        positions = self.data.xpos[self.cable_ids]
        velocities = np.zeros_like(positions)
        if self._converged_cable_motion:
            velocities[grounded] = self._cable_world_linear_velocities(np.asarray(self.cable_ids)[grounded])
        else:
            for index in np.flatnonzero(grounded):
                velocities[index] = self.body_linear_velocity(int(self.cable_ids[index]))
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
        elif self._uses_replay_motion:
            # Read only current-time derivatives; ignore position and yaw errors.
            self._replay_elapsed = float(self.data.time)*self.config.replay_time_scale
            _, target_velocity, _, yaw, target_rate, target_alpha = self._continuous_replay_targets()
            if np.any(grounded):
                offset = (np.average(self._rigid_reference_xy[grounded], axis=0,
                          weights=self.cable_mass[grounded])-self._rigid_reference_com_xy)@self._planar_rotation(yaw)
                target_velocity = target_velocity+target_rate*np.array([-offset[1], offset[0]])
            velocity_gain = self.config.replay_velocity_gain
            yaw_gain = self.config.replay_yaw_velocity_gain
        elif self.data.time >= self.config.rigid_motion_start_time:
            target_velocity = np.array([0., self._rigid_motion_speed()])
            if np.any(grounded):
                m = self.cable_mass[grounded]
                offset = np.average(positions[grounded, :2]-self._rigid_reference_xy[grounded], axis=0, weights=m)
                _, tangent, progress, metric = self._rigid_motion_path_state(offset)
                actual_velocity = np.average(velocities[grounded, :2], axis=0, weights=m)
                _, target_rate = self._rigid_motion_rotation_state(progress, metric, tangent, actual_velocity)
        # Unwelded replay uses the same finite, table-supported shape correction as L1.
        # Historical replay retains its welded shape and skips this force term.
        use_shape_hold = self.config.motion_mode == "rigid" and (
            not self._uses_replay_motion or not self.config.replay_weld_shape
        )
        translation, rotation, hold = surface_accelerations(
            positions, velocities, self.cable_mass, grounded, target_velocity, target_rate,
            velocity_gain=velocity_gain, max_acceleration=self.config.rigid_translation_max_acceleration,
            yaw_velocity_gain=yaw_gain, yaw_feedforward=target_alpha,
            reference=self._rigid_reference_xy if use_shape_hold else None,
            shape_stiffness=self.config.rigid_shape_stiffness, shape_damping=self.config.rigid_shape_damping,
            max_shape_acceleration=self.config.rigid_shape_max_acceleration,
        )
        shape = np.zeros_like(positions)
        if self.config.motion_mode == "combined":
            t = self.phase_offset+self.config.motion_frequency_scale*float(self.data.time)
            shape = self._shape_acceleration(t, self.spatial_phase)
        rigid_force = self.cable_mass[:, None]*(translation+rotation+hold)
        self._last_ungated_rigid_force[:] = rigid_force
        self._last_ungated_scene_force[:] = rigid_force+self.cable_mass[:, None]*shape
        self.data.xfrc_applied[self.cable_ids, :3] += self._last_ungated_scene_force
        self._last_shape_acceleration[:] = shape
        self._last_rigid_translation_acceleration[:] = translation
        self._last_rigid_rotation_acceleration[:] = rotation
        self._last_rigid_shape_hold_acceleration[:] = hold
        self._replay_elapsed = (float(self.data.time)+self.model.opt.timestep)*self.config.replay_time_scale

    @property
    def _uses_force_replay(self) -> bool:
        return (
            self._uses_replay_motion and self.config.replay_controller_version == FORCE_REPLAY_CONTROLLER
        ) or getattr(self.config, "rigid_drive_version", "feedback_v1") == "force_tape_v1"

    def _apply_replay_force_tape(self) -> None:
        if self._replay_force_tape is None:
            from .force_replay import compile_force_replay
            assert self._replay_force_compiler is not None
            self._replay_force_tape = compile_force_replay(self._replay_force_compiler)
            self._replay_force_compiler = None
            self.motion_profile_hash = hashlib.sha256(
                (self.motion_profile_hash + "|" + self._replay_force_tape.sha256).encode("ascii")
            ).hexdigest()
        assert self._replay_force_tape is not None
        forces = self._replay_force_tape.sample(float(self.data.time))
        self._last_ungated_scene_force[:] = forces
        self._last_ungated_rigid_force[:] = forces
        grounded = self._cable_table_contact_mask()
        self._last_replay_force_grounded[:] = grounded
        forces[~grounded] = 0.
        self.data.xfrc_applied[self.cable_ids, :3] += forces
        shape = np.zeros_like(forces)
        if getattr(self.config, "motion_mode", "rigid") == "combined":
            t = self.phase_offset + self.config.motion_frequency_scale * float(self.data.time)
            shape = self._shape_acceleration(t, self.spatial_phase)
            self.data.xfrc_applied[self.cable_ids, :3] += self.cable_mass[:, None] * shape
        self._last_shape_acceleration[:] = shape
        self._last_rigid_translation_acceleration[:] = forces / self.cable_mass[:, None]
        self._last_rigid_rotation_acceleration[:] = 0.
        self._last_rigid_shape_hold_acceleration[:] = 0.
        # Clock describes the next integration tick; it advances even when
        # every node is airborne, or when a confirmed grasp is active.
        self._replay_elapsed = (
            float(self.data.time) + float(self.model.opt.timestep)
        ) * self.config.replay_time_scale

    # ---------------------------------------------------------------------
    # 多对象 / 对象族驱动
    # ---------------------------------------------------------------------

    def _apply_objects_drive(self) -> None:
        """逐对象施加驱动：步态模板伺服 + 形变扰动 + 车道平移/形状保持。"""

        elapsed_time = float(self.data.time)
        shape_all = np.zeros((len(self.cable_ids), 3))
        translation_all = np.zeros_like(shape_all)
        hold_all = np.zeros_like(shape_all)

        for object_index, obj in enumerate(self._objects):
            ids = np.asarray(obj.ids, dtype=int)
            node_slice = self._object_slices[object_index]
            count = len(obj.ids)
            shape = np.zeros((count, 3))
            translation = np.zeros_like(shape)
            hold = np.zeros_like(shape)

            velocity_xy = np.array([
                self.body_linear_velocity(body_id)[:2] for body_id in ids
            ])

            # 步态模板伺服：行波形状 + 模板整体泳动
            if obj.spec.gait is not None:
                shape += self._gait_acceleration(obj, elapsed_time)

            # 形变扰动通道（creature 在 shape/combined 下叠加环境扰动）
            if self.config.motion_mode in {"shape", "combined"}:
                t = (
                    self.phase_offset
                    + self.config.motion_frequency_scale * elapsed_time
                    + obj.gait_phase
                )
                shape += self._shape_acceleration_for(
                    obj, t, self.spatial_phase,
                )

            # 车道驱动（传送带/平行/交叉）；被抓取对象悬挂车道力
            grasped_object = (
                self.grasp_state is not None
                and self._object_of_body.get(self.grasp_state.body_id, -1)
                == object_index
            )
            lane_drive = (
                obj.lane is not None
                and obj.spec.gait is None
                and not obj.exited
                and not grasped_object
            )
            if lane_drive:
                translation += self._lane_acceleration(
                    obj, elapsed_time, velocity_xy,
                )
                if obj.lane.hold_shape:
                    hold += self._lane_shape_hold_acceleration(
                        obj, velocity_xy,
                    )

            # 进度跟踪与越线判定：越线以世界坐标系终点线为准
            # （与 L1 的 exit_y 语义一致——排队对象依次离开工作区）。
            if obj.lane is not None or obj.spec.gait is not None:
                com_xy = np.average(
                    self.data.xpos[ids, :2], axis=0, weights=obj.mass,
                )
                obj.progress = float(np.dot(
                    com_xy - obj.lane_origin, obj.lane_dir,
                ))
                world_center = np.array([0.55, 0.0])
                world_progress = float(np.dot(
                    com_xy - world_center, obj.lane_dir,
                ))
                exit_offset = float(self.config.conveyor_travel) - 0.70
                if world_progress >= exit_offset:
                    obj.exited = True

            intended = shape + translation + hold
            self.data.xfrc_applied[ids, :3] += obj.mass[:, None] * intended
            shape_all[node_slice] = shape
            translation_all[node_slice] = translation
            hold_all[node_slice] = hold

        self._last_shape_acceleration[:] = shape_all
        self._last_rigid_translation_acceleration[:] = translation_all
        self._last_rigid_rotation_acceleration[:] = 0.0
        self._last_rigid_shape_hold_acceleration[:] = hold_all

    def _gait_acceleration(
        self, obj: "_ObjectRuntime", time_value: float,
    ) -> np.ndarray:
        """行步态模板跟踪伺服：PD 跟踪行波节点目标，含模板整体运动。"""

        gait = obj.spec.gait
        if gait is None:
            return np.zeros((len(obj.ids), 3))
        local_pos, local_vel = gait_template(
            gait, obj.spec.length, obj.s, time_value, obj.gait_phase,
        )
        positions = self.data.xpos[np.asarray(obj.ids)]
        velocities = np.array([
            self.body_linear_velocity(body_id)
            for body_id in obj.ids
        ])
        if obj.lane is not None:
            # 车道上的生物对象：传送带托着模板前进（挣扎的鱼被输送），
            # 模板航向取车道方向，行波照常驱动形状。越线后模板冻结在
            # 当前位置（不再继续输送），对象留在终点线附近扭动。
            if obj.exited:
                com_xy = np.average(
                    positions[:, :2], axis=0, weights=obj.mass,
                )
                offset = com_xy - np.asarray(obj.start_com)
                frame_vel = np.zeros(2)
            else:
                elapsed = max(0.0, time_value - obj.lane.start_time)
                offset = obj.lane_dir * obj.lane.speed * elapsed
                frame_vel = obj.lane_dir * obj.lane.speed
            heading = math.atan2(obj.lane_dir[1], obj.lane_dir[0])
            turn_rate = 0.0
        else:
            offset, heading, frame_vel, turn_rate = template_frame_state(
                gait, time_value,
            )
        rotation = self._planar_rotation(heading)
        rel_xy = local_pos[:, :2] @ rotation
        ref = np.zeros((len(obj.ids), 3))
        ref[:, :2] = obj.start_com + offset + rel_xy
        ref[:, 2] = obj.radius + local_pos[:, 2]
        ref_vel = np.zeros_like(ref)
        ref_vel[:, :2] = (
            frame_vel
            + local_vel[:, :2] @ rotation
            + turn_rate * np.column_stack((-rel_xy[:, 1], rel_xy[:, 0]))
        )
        # 启动后 0.5s 平滑淡入，避免把静置构型瞬间拉到行波模板
        ramp = float(np.clip(
            (time_value - gait.start_delay) / 0.5, 0.0, 1.0,
        ))
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        acceleration = (
            self.config.gait_stiffness * (ref - positions)
            + self.config.gait_damping * (ref_vel - velocities)
        ) * ramp
        norms = np.linalg.norm(acceleration, axis=1)
        maximum = float(self.config.gait_max_acceleration)
        over = norms > maximum
        if np.any(over):
            acceleration[over] *= (maximum / norms[over])[:, None]
        return acceleration

    def _lane_acceleration(
        self,
        obj: "_ObjectRuntime",
        time_value: float,
        velocity_xy: np.ndarray,
    ) -> np.ndarray:
        """直线车道进度伺服（与 L1 相同的实际进度控制，无追赶爆发）。"""

        lane = obj.lane
        if lane is None or time_value < lane.start_time:
            return np.zeros((len(obj.ids), 3))
        ids = np.asarray(obj.ids, dtype=int)
        com_xy = np.average(
            self.data.xpos[ids, :2], axis=0, weights=obj.mass,
        )
        com_velocity = np.average(velocity_xy, axis=0, weights=obj.mass)
        progress = float(np.dot(com_xy - obj.lane_origin, obj.lane_dir))
        path_point = obj.lane_origin + obj.lane_dir * progress
        path_error = path_point - com_xy
        desired_velocity = lane.speed * obj.lane_dir
        acceleration_xy = (
            lane.path_position_gain * path_error
            + lane.velocity_gain * (desired_velocity - com_velocity)
        )
        norm = float(np.linalg.norm(acceleration_xy))
        if norm > lane.max_acceleration:
            acceleration_xy *= lane.max_acceleration / norm
        return np.broadcast_to(
            np.r_[acceleration_xy, 0.0], (len(obj.ids), 3),
        ).copy()

    def _lane_shape_hold_acceleration(
        self,
        obj: "_ObjectRuntime",
        velocity_xy: np.ndarray,
    ) -> np.ndarray:
        """车道上保持初始平面构型（无旋转跟踪；不产生净平移/净转矩）。"""

        if obj.reference_xy is None or obj.reference_com_xy is None:
            return np.zeros((len(obj.ids), 3))
        ids = np.asarray(obj.ids, dtype=int)
        current_xy = self.data.xpos[ids, :2]
        current_com = np.average(current_xy, axis=0, weights=obj.mass)
        reference_relative = obj.reference_xy - obj.reference_com_xy
        current_relative = current_xy - current_com
        desired_relative = reference_relative
        com_velocity = np.average(velocity_xy, axis=0, weights=obj.mass)
        relative_velocity = velocity_xy - com_velocity
        correction = (
            obj.lane.shape_stiffness * (desired_relative - current_relative)
            - obj.lane.shape_damping * relative_velocity
        )
        correction -= np.average(correction, axis=0, weights=obj.mass)
        torque = np.sum(
            obj.mass
            * (
                current_relative[:, 0] * correction[:, 1]
                - current_relative[:, 1] * correction[:, 0]
            )
        )
        inertia = float(np.sum(
            obj.mass * np.sum(current_relative * current_relative, axis=1)
        ))
        angular_velocity = torque / max(inertia, 1e-12)
        correction[:, 0] -= angular_velocity * current_relative[:, 1]
        correction[:, 1] += angular_velocity * current_relative[:, 0]
        norms = np.linalg.norm(correction, axis=1)
        maximum = float(obj.lane.shape_max_acceleration)
        over = norms > maximum
        if np.any(over):
            correction[over] *= (maximum / norms[over])[:, None]
        return np.column_stack((correction, np.zeros(len(obj.ids))))

    def _shape_acceleration_for(
        self, obj: "_ObjectRuntime", t: float, p: float,
    ) -> np.ndarray:
        """按对象相位矩阵计算去净平动/净转动的形变加速度。"""

        if self.config.motion_regularity == "regular":
            lateral = (
                2.30 * np.sin(obj.lateral_space[0] - 2.4 * t + p)
                + 2.00 * np.sin(obj.lateral_space[1] + 3.6 * t - 0.4 * p)
                + 1.60 * np.sin(obj.lateral_space[2] - 4.8 * t + 0.7)
                + 1.20 * np.sin(obj.lateral_space[3] + 6.0 * t + 0.35 * p)
            )
            longitudinal = (
                0.55 * np.sin(obj.longitudinal_space[0] + 2.4 * t + 0.2 * p)
                + 0.45 * np.sin(obj.longitudinal_space[1] - 4.8 * t)
            )
            vertical = (
                0.75 * np.sin(obj.vertical_space[0] - 3.6 * t + 0.5 * p)
                + 0.55 * np.sin(obj.vertical_space[1] + 6.0 * t)
            )
        elif self.config.motion_regularity == "traveling_wave":
            # 单模态行波：同一正弦相位沿材料坐标传播，严格周期。
            phase = (
                2.0 * math.pi * WAVE_TRAVELING_CYCLES * obj.s
                - WAVE_ANGULAR_FREQUENCY * t
                + p
            )
            lateral = WAVE_LATERAL_AMPLITUDE * np.sin(phase)
            longitudinal = np.zeros_like(phase)
            vertical = WAVE_VERTICAL_AMPLITUDE * np.cos(phase)
        elif self.config.motion_regularity == "standing_wave":
            # 单模态驻波：空间上固定节点/腹点的正弦包络随时间同步振荡；
            # 垂直分量在时间上滞后 1/4 周期，将法向力调制与侧向推力
            # 去相关以减小摩擦净输送。对称结构、严格周期。
            lat_osc = math.cos(WAVE_ANGULAR_FREQUENCY * t)
            vert_osc = math.sin(WAVE_ANGULAR_FREQUENCY * t)
            envelope = np.sin(
                2.0 * math.pi * WAVE_STANDING_CYCLES * obj.s + p
            )
            envelope_z = np.cos(
                2.0 * math.pi * WAVE_STANDING_CYCLES * obj.s + p
            )
            lateral = WAVE_LATERAL_AMPLITUDE * envelope * lat_osc
            longitudinal = np.zeros_like(envelope)
            vertical = WAVE_VERTICAL_AMPLITUDE * envelope_z * vert_osc
        elif self.config.motion_regularity == "sine_servo":
            # 与 _shape_acceleration 相同的 PD 正弦伺服：reset 参考构型
            # 逐节点叠加横向正弦驻波偏移。
            ids = np.asarray(obj.ids, dtype=int)
            if obj.sine_axis is None:
                ref = self.data.xpos[ids]
                obj.sine_rest_xy = ref[:, :2].copy()
                obj.sine_rest_z = ref[:, 2].copy()
                centered = ref[:, :2] - np.average(
                    ref[:, :2], axis=0, weights=obj.mass
                )
                _, vecs = np.linalg.eigh(centered.T @ centered)
                axis = vecs[:, -1]
                if axis[0] < 0.0:
                    axis = -axis
                obj.sine_axis = axis
            positions = self.data.xpos[ids]
            velocities = self.data.cvel[ids, 3:]
            perp = np.array([-obj.sine_axis[1], obj.sine_axis[0]])
            osc_t = SINE_SERVO_ANGULAR_FREQUENCY * t
            wave = 0.9 * (
                math.sin(osc_t) - math.sin(3.0 * osc_t) / 9.0
            )
            wave_vel = 0.9 * SINE_SERVO_ANGULAR_FREQUENCY * (
                math.cos(osc_t) - math.cos(3.0 * osc_t) / 3.0
            )
            envelope = SINE_SERVO_AMPLITUDE * np.sin(
                2.0 * math.pi * SINE_SERVO_SPATIAL_CYCLES * obj.s + p
            )
            target_xy = obj.sine_rest_xy + np.outer(
                envelope * wave, perp
            )
            target_vel_xy = np.outer(envelope * wave_vel, perp)
            pos_err = np.column_stack((
                target_xy - positions[:, :2],
                obj.sine_rest_z - positions[:, 2],
            ))
            vel_err = np.column_stack((
                target_vel_xy - velocities[:, :2], -velocities[:, 2]
            ))
            desired = SINE_SERVO_KP * pos_err + SINE_SERVO_KD * vel_err
            gain = max(
                self.config.disturbance_strength
                * self.config.shape_motion_scale,
                1e-6,
            )
            longitudinal = desired[:, 0] / (5.0 * gain)
            lateral = desired[:, 1] / (19.0 * gain)
            vertical = desired[:, 2] / (9.0 * gain)
        elif self.config.motion_regularity == "quasiperiodic":
            lateral = (
                2.30 * np.sin(
                    obj.lateral_space[0] - 3.4 * t + p
                    + 0.65 * np.sin(1.9 * t)
                )
                + 2.00 * np.sin(
                    obj.lateral_space[1] + 2.8 * t - 0.4 * p
                    + 0.55 * np.sin(2.7 * t + p)
                )
                + 1.60 * np.sin(obj.lateral_space[2] - 4.6 * t + 0.7)
                + 1.20 * np.sin(obj.lateral_space[3] + 5.2 * t + 0.35 * p)
            )
            longitudinal = (
                0.55 * np.sin(obj.longitudinal_space[0] + 2.3 * t + 0.2 * p)
                + 0.45 * np.sin(obj.longitudinal_space[1] - 3.1 * t)
            )
            vertical = (
                0.75 * np.sin(obj.vertical_space[0] - 2.5 * t + 0.5 * p)
                + 0.55 * np.sin(obj.vertical_space[1] + 3.4 * t)
            )
        else:
            frequency = self._stochastic_shape_frequency
            direction = self._stochastic_shape_direction
            phase = self._stochastic_shape_phase
            lateral = sum(
                coefficient * np.sin(
                    obj.lateral_space[index]
                    + direction[index] * frequency[index] * t
                    + phase[index] + (0.25 * index - 0.3) * p
                )
                for index, coefficient in enumerate((2.30, 2.00, 1.60, 1.20))
            )
            longitudinal = sum(
                coefficient * np.sin(
                    obj.longitudinal_space[index]
                    + direction[index + 4] * frequency[index + 4] * t
                    + phase[index + 4] + 0.2 * p
                )
                for index, coefficient in enumerate((0.55, 0.45))
            )
            vertical = sum(
                coefficient * np.sin(
                    obj.vertical_space[index]
                    + direction[index + 6] * frequency[index + 6] * t
                    + phase[index + 6] + 0.4 * p
                )
                for index, coefficient in enumerate((0.75, 0.55))
            )

        raw = (
            self.config.disturbance_strength
            * self.config.shape_motion_scale
            * np.column_stack((
                5.0 * longitudinal,
                19.0 * lateral,
                9.0 * vertical,
            ))
        )
        ids = np.asarray(obj.ids, dtype=int)
        raw -= np.average(raw, axis=0, weights=obj.mass)
        positions = self.data.xpos[ids]
        center = np.average(positions, axis=0, weights=obj.mass)
        relative = positions - center
        inertia = (
            np.eye(3) * np.sum(obj.mass * np.sum(relative * relative, axis=1))
            - np.einsum(
                "n,ni,nj->ij", obj.mass, relative, relative,
                optimize=True,
            )
        )
        torque = np.sum(
            np.cross(relative, obj.mass[:, None] * raw), axis=0
        )
        angular_acceleration = np.linalg.pinv(inertia, rcond=1e-10) @ torque
        shape = raw - np.cross(
            np.broadcast_to(angular_acceleration, relative.shape), relative
        )
        shape -= np.average(shape, axis=0, weights=obj.mass)
        return shape

    def _update_target_object(self) -> None:
        """把抓取目标更新为离拦截点最近的未越线对象（多对象场景）。"""

        if self.config.n_objects <= 1:
            return
        intercept_xy = np.array([0.55, 0.0])
        best_index = self._target_object
        best_distance = math.inf
        for index, obj in enumerate(self._objects):
            if obj.exited:
                continue
            com_xy = np.average(
                self.data.xpos[np.asarray(obj.ids), :2],
                axis=0, weights=obj.mass,
            )
            distance = float(np.linalg.norm(com_xy - intercept_xy))
            if distance < best_distance:
                best_distance = distance
                best_index = index
        self._target_object = best_index
        obj = self._objects[best_index]
        middle = obj.ids[len(obj.ids) // 2]
        self.target_body_id = middle

    def _shape_acceleration(self, t: float, p: float) -> np.ndarray:
        """返回去除净平动与净转动的局部形变加速度。"""

        if self.config.motion_regularity in INTERNAL_BEND_REGULARITIES:
            return np.zeros((len(self.cable_ids), 3))
        if self.config.motion_regularity == "regular":
            # 所有时间频率均为 1.2 rad/s 的整数倍，整段轨迹严格周期重复。
            lateral = (
                2.30 * np.sin(self._lateral_space[0] - 2.4 * t + p)
                + 2.00 * np.sin(self._lateral_space[1] + 3.6 * t - 0.4 * p)
                + 1.60 * np.sin(self._lateral_space[2] - 4.8 * t + 0.7)
                + 1.20 * np.sin(self._lateral_space[3] + 6.0 * t + 0.35 * p)
            )
            longitudinal = (
                0.55 * np.sin(self._longitudinal_space[0] + 2.4 * t + 0.2 * p)
                + 0.45 * np.sin(self._longitudinal_space[1] - 4.8 * t)
            )
            vertical = (
                0.75 * np.sin(self._vertical_space[0] - 3.6 * t + 0.5 * p)
                + 0.55 * np.sin(self._vertical_space[1] + 6.0 * t)
            )
        elif self.config.motion_regularity == "traveling_wave":
            # 单模态行波：空间上 WAVE_TRAVELING_CYCLES 个周期的横向分量沿
            # 材料坐标传播，垂直分量滞后 1/4 周期形成椭圆极化；所有时间
            # 频率相同，整段轨迹以 2*pi/WAVE_ANGULAR_FREQUENCY 严格周期重复。
            phase = (
                2.0 * math.pi * WAVE_TRAVELING_CYCLES * self.cable_s
                - WAVE_ANGULAR_FREQUENCY * t
                + p
            )
            lateral = WAVE_LATERAL_AMPLITUDE * np.sin(phase)
            longitudinal = np.zeros_like(phase)
            vertical = WAVE_VERTICAL_AMPLITUDE * np.cos(phase)
        elif self.config.motion_regularity == "standing_wave":
            # 单模态驻波：空间上 WAVE_STANDING_CYCLES 个周期的正弦包络
            # 随时间同步振荡，节点/腹点固定；垂直包络与侧向错开 1/4 个
            # 空间周期，且在时间上滞后 1/4 周期（法向力调制与侧向推力
            # 去相关，显著减小接触摩擦造成的净输送）。对称结构、严格
            # 周期，残余漂移主要来自摩擦各向异性与初始构型。
            lat_osc = math.cos(WAVE_ANGULAR_FREQUENCY * t)
            vert_osc = math.sin(WAVE_ANGULAR_FREQUENCY * t)
            envelope = np.sin(
                2.0 * math.pi * WAVE_STANDING_CYCLES * self.cable_s + p
            )
            envelope_z = np.cos(
                2.0 * math.pi * WAVE_STANDING_CYCLES * self.cable_s + p
            )
            lateral = WAVE_LATERAL_AMPLITUDE * envelope * lat_osc
            longitudinal = np.zeros_like(envelope)
            vertical = WAVE_VERTICAL_AMPLITUDE * envelope_z * vert_osc
        elif self.config.motion_regularity == "sine_servo":
            # 位置伺服驻波：各节点 PD 伺服到解析目标曲线——reset 时的初始
            # 构型逐节点叠加横向正弦驻波偏移 A·sin(2πK s + p)·w(ωt)，
            # 竖直方向伺服回初始高度。w(θ)=0.9·(sinθ−sin3θ/9) 是三角波
            # 近似，极值驻留比纯余弦短；整体仍是严格周期的解析运动。
            if self._sine_axis is None:
                ref = self.data.xpos[self.cable_ids]
                self._sine_rest_xy = ref[:, :2].copy()
                self._sine_rest_z = ref[:, 2].copy()
                centered = ref[:, :2] - np.average(
                    ref[:, :2], axis=0, weights=self.cable_mass
                )
                _, vecs = np.linalg.eigh(centered.T @ centered)
                axis = vecs[:, -1]
                if axis[0] < 0.0:
                    axis = -axis
                self._sine_axis = axis
            positions = self.data.xpos[self.cable_ids]
            velocities = self.data.cvel[self.cable_ids, 3:]
            perp = np.array([-self._sine_axis[1], self._sine_axis[0]])
            osc_t = SINE_SERVO_ANGULAR_FREQUENCY * t
            wave = 0.9 * (
                math.sin(osc_t) - math.sin(3.0 * osc_t) / 9.0
            )
            wave_vel = 0.9 * SINE_SERVO_ANGULAR_FREQUENCY * (
                math.cos(osc_t) - math.cos(3.0 * osc_t) / 3.0
            )
            envelope = SINE_SERVO_AMPLITUDE * np.sin(
                2.0 * math.pi * SINE_SERVO_SPATIAL_CYCLES * self.cable_s + p
            )
            target_xy = self._sine_rest_xy + np.outer(
                envelope * wave, perp
            )
            target_vel_xy = np.outer(envelope * wave_vel, perp)
            pos_err = np.column_stack((
                target_xy - positions[:, :2],
                self._sine_rest_z - positions[:, 2],
            ))
            vel_err = np.column_stack((
                target_vel_xy - velocities[:, :2], -velocities[:, 2]
            ))
            desired = SINE_SERVO_KP * pos_err + SINE_SERVO_KD * vel_err
            # 反解到 (longitudinal, lateral, vertical) 系数空间，复用公共
            # 的强度缩放、净平动去除与刚体转动投影。
            gain = max(
                self.config.disturbance_strength
                * self.config.shape_motion_scale,
                1e-6,
            )
            longitudinal = desired[:, 0] / (5.0 * gain)
            lateral = desired[:, 1] / (19.0 * gain)
            vertical = desired[:, 2] / (9.0 * gain)
        elif self.config.motion_regularity == "quasiperiodic":
            # 频率固定，但互不整除，并且还有相位调制。
            lateral = (
                2.30 * np.sin(
                    self._lateral_space[0] - 3.4 * t + p
                    + 0.65 * np.sin(1.9 * t)
                )
                + 2.00 * np.sin(
                    self._lateral_space[1] + 2.8 * t - 0.4 * p
                    + 0.55 * np.sin(2.7 * t + p)
                )
                + 1.60 * np.sin(self._lateral_space[2] - 4.6 * t + 0.7)
                + 1.20 * np.sin(self._lateral_space[3] + 5.2 * t + 0.35 * p)
            )
            longitudinal = (
                0.55 * np.sin(self._longitudinal_space[0] + 2.3 * t + 0.2 * p)
                + 0.45 * np.sin(self._longitudinal_space[1] - 3.1 * t)
            )
            vertical = (
                0.75 * np.sin(self._vertical_space[0] - 2.5 * t + 0.5 * p)
                + 0.55 * np.sin(self._vertical_space[1] + 3.4 * t)
            )
        else:
            # 每个 episode 随机生成一组频率、方向和相位，但 episode 内仍然是平滑、连续、确定的正弦运动。
            frequency = self._stochastic_shape_frequency
            direction = self._stochastic_shape_direction
            phase = self._stochastic_shape_phase
            lateral = sum(
                coefficient * np.sin(
                    self._lateral_space[index]
                    + direction[index] * frequency[index] * t
                    + phase[index] + (0.25 * index - 0.3) * p
                )
                for index, coefficient in enumerate((2.30, 2.00, 1.60, 1.20))
            )
            longitudinal = sum(
                coefficient * np.sin(
                    self._longitudinal_space[index]
                    + direction[index + 4] * frequency[index + 4] * t
                    + phase[index + 4] + 0.2 * p
                )
                for index, coefficient in enumerate((0.55, 0.45))
            )
            vertical = sum(
                coefficient * np.sin(
                    self._vertical_space[index]
                    + direction[index + 6] * frequency[index + 6] * t
                    + phase[index + 6] + 0.4 * p
                )
                for index, coefficient in enumerate((0.75, 0.55))
            )

        # legacy_v1 减去每轴均值，使总和为0
        if self.config.motion_profile_version == "legacy_v1":
            lateral -= lateral.mean()
            longitudinal -= longitudinal.mean()
            vertical -= vertical.mean()
            return (
                self.config.disturbance_strength
                * self.config.shape_motion_scale
                * np.column_stack((
                    5.0 * longitudinal,
                    19.0 * lateral,
                    9.0 * vertical,
                ))
            )

        # 先去平移，再投影掉当前构型的刚体旋转子空间。仅去算术均值会残留
        # 净力矩，把“shape”场景污染成整体旋转；这里用质量内积做严格投影。
        raw = (
            self.config.disturbance_strength
            * self.config.shape_motion_scale
            * np.column_stack((
                5.0 * longitudinal,
                19.0 * lateral,
                9.0 * vertical,
            ))
        )
        raw -= np.average(raw, axis=0, weights=self.cable_mass)
        positions = self.data.xpos[self.cable_ids]
        center = np.average(positions, axis=0, weights=self.cable_mass)
        relative = positions - center
        inertia = (
            np.eye(3) * np.sum(self.cable_mass * np.sum(relative * relative, axis=1))
            - np.einsum(
                "n,ni,nj->ij", self.cable_mass, relative, relative,
                optimize=True,
            )
        )
        torque = np.sum(
            np.cross(relative, self.cable_mass[:, None] * raw), axis=0
        )
        angular_acceleration = np.linalg.pinv(inertia, rcond=1e-10) @ torque
        shape = raw - np.cross(
            np.broadcast_to(angular_acceleration, relative.shape), relative
        )
        # 浮点尾差再次去除，保证净力为数值零；不逐时刻归一化，从而保持旧环境
        # 的幅度随相位自然起伏，而所有新模式共享同一个强度定义。
        shape -= np.average(shape, axis=0, weights=self.cable_mass)
        return shape

    def _rigid_motion_acceleration(
        self, time_value: float, velocity_xy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return actual-progress L1/L2 translation and rotation fields.

        The controller never stores longitudinal path error against wall-clock
        time. Contact may therefore slow the cable, but releasing that contact
        only restores the nominal velocity instead of commanding a catch-up
        burst.
        """

        if self._uses_replay_motion:
            return self._replay_motion_acceleration(velocity_xy)

        current_xy = self.data.xpos[self.cable_ids, :2]
        current_com = np.average(current_xy, axis=0, weights=self.cable_mass)
        current_velocity = np.average(
            velocity_xy, axis=0, weights=self.cable_mass
        )
        current_offset = current_com - self._rigid_reference_com_xy
        path_point, tangent, progress, progress_metric = (
            self._rigid_motion_path_state(current_offset)
        )

        if time_value < self.config.rigid_motion_start_time:
            acceleration_xy = np.zeros(2)
        else:
            path_error = path_point - current_offset
            # Correct only normal displacement. Deliberately discard the
            # tangential component: that component is the old catch-up error.
            cross_track_error = path_error - tangent * np.dot(path_error, tangent)
            desired_velocity = self._rigid_motion_speed() * tangent
            acceleration_xy = (
                self.config.rigid_path_position_gain * cross_track_error
                + self.config.rigid_velocity_gain
                * (desired_velocity - current_velocity)
            )
        norm = float(np.linalg.norm(acceleration_xy))
        maximum = self.config.rigid_translation_max_acceleration
        if norm > maximum:
            acceleration_xy *= maximum / norm
        translation = np.broadcast_to(
            np.r_[acceleration_xy, 0.0], (len(self.cable_ids), 3)
        ).copy()

        desired_yaw, desired_yaw_rate = self._rigid_motion_rotation_state(
            progress, progress_metric, tangent, current_velocity,
        )
        if time_value < self.config.rigid_motion_start_time:
            desired_yaw = 0.0
            desired_yaw_rate = 0.0
        _, current_yaw = self._current_rigid_pose()
        velocity_relative = velocity_xy - current_velocity
        current_relative_xy = self.data.xpos[self.cable_ids, :2] - current_com
        planar_inertia = float(np.sum(
            self.cable_mass
            * np.sum(current_relative_xy * current_relative_xy, axis=1)
        ))
        current_yaw_rate = float(np.sum(
            self.cable_mass * (
                current_relative_xy[:, 0] * velocity_relative[:, 1]
                - current_relative_xy[:, 1] * velocity_relative[:, 0]
            )
        ) / max(planar_inertia, 1e-12))
        angular_acceleration = (
            32.0 * _wrap_angle(desired_yaw - current_yaw)
            + 9.0 * (desired_yaw_rate - current_yaw_rate)
        )
        angular_acceleration = float(np.clip(
            angular_acceleration, -18.0, 18.0
        ))
        positions = self.data.xpos[self.cable_ids]
        center = np.average(positions, axis=0, weights=self.cable_mass)
        relative = positions - center
        alpha = np.array([0.0, 0.0, angular_acceleration])
        omega = np.array([0.0, 0.0, desired_yaw_rate])
        rotation = (
            np.cross(np.broadcast_to(alpha, relative.shape), relative)
            + np.cross(
                np.broadcast_to(omega, relative.shape),
                np.cross(np.broadcast_to(omega, relative.shape), relative),
            )
        )
        rotation -= np.average(rotation, axis=0, weights=self.cable_mass)
        return translation, rotation

    def _replay_motion_acceleration(
        self, velocity_xy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """沿记录轨迹的时间索引 PD 伺服：COM 平移 + 绕 COM 的 yaw 旋转。

        期望 yaw 为整缆 Kabsch 全局旋转增量（叠加锚点 yaw）；期望 COM 取
        「锚点/落位参考 + 追踪节点的锚系相对位移 − 追踪节点的旋转偏移」，
        使追踪节点本身精确落到记录轨迹，其余节点随刚体变换共动。抓取
        松开后参考经 `_replay_reanchor` 重锚，无追赶段。
        """

        if self.config.replay_controller_version in CONTINUOUS_REPLAY_CONTROLLERS:
            return self._continuous_replay_motion_acceleration(velocity_xy)

        index = self._replay_index()
        anchor_index = self._replay_anchor_index
        anchor_yaw = self._replay_anchor_yaw
        # 期望 yaw = 锚点 yaw + 自锚定帧以来的记录 yaw 增量（Kabsch 全局）。
        desired_yaw = float(
            anchor_yaw + self._replay_yaw[index] - self._replay_yaw[anchor_index]
        )
        desired_yaw_rate = float(self._replay_yaw_rate[index]) * self.config.replay_time_scale
        current_xy = self.data.xpos[self.cable_ids, :2]
        current_com = np.average(current_xy, axis=0, weights=self.cable_mass)
        current_velocity = np.average(
            velocity_xy, axis=0, weights=self.cable_mass
        )
        # 追踪节点的期望位置 = 锚点位置 + 锚系旋转后的记录相对位移；期望
        # COM = 期望追踪点 − 其旋转偏移（旋转分量不会被计两次）。
        tracked_relative = (
            self._rigid_reference_xy[self._replay_tracked_index]
            - self._rigid_reference_com_xy
        )
        delta_rel = (
            self._replay_delta[index] - self._replay_delta[anchor_index]
        )
        desired_tracked = self._replay_anchor_tracked + delta_rel @ (
            self._planar_rotation(anchor_yaw)
        )
        desired_com = desired_tracked - tracked_relative @ (
            self._planar_rotation(desired_yaw)
        )
        cosine, sine = math.cos(desired_yaw), math.sin(desired_yaw)
        rotation_rate_correction = desired_yaw_rate * (
            tracked_relative @ np.array([[-sine, cosine], [-cosine, -sine]])
        )
        desired_velocity = self.config.replay_time_scale * self._replay_vel[index] @ (
            self._planar_rotation(anchor_yaw)
        ) - rotation_rate_correction
        acceleration_xy = (
            self.config.rigid_path_position_gain * (desired_com - current_com)
            + self.config.rigid_velocity_gain
            * (desired_velocity - current_velocity)
        )
        norm = float(np.linalg.norm(acceleration_xy))
        maximum = self.config.rigid_translation_max_acceleration
        if norm > maximum:
            acceleration_xy *= maximum / norm
        translation = np.broadcast_to(
            np.r_[acceleration_xy, 0.0], (len(self.cable_ids), 3)
        ).copy()

        _, current_yaw = self._current_rigid_pose()
        velocity_relative = velocity_xy - current_velocity
        current_relative_xy = current_xy - current_com
        planar_inertia = float(np.sum(
            self.cable_mass
            * np.sum(current_relative_xy * current_relative_xy, axis=1)
        ))
        current_yaw_rate = float(np.sum(
            self.cable_mass * (
                current_relative_xy[:, 0] * velocity_relative[:, 1]
                - current_relative_xy[:, 1] * velocity_relative[:, 0]
            )
        ) / max(planar_inertia, 1e-12))
        # desired_yaw 可能是累积无界角（回放轨迹），current_yaw 包裹在
        # (-pi, pi]；误差必须取 mod-2pi 最短路径，否则过界时伺服会命令
        # 线缆绕一整圈（表现为 ~15 rad/s 的高速自旋爆发）。
        angular_acceleration = (
            32.0 * _wrap_angle(desired_yaw - current_yaw)
            + 9.0 * (desired_yaw_rate - current_yaw_rate)
        )
        angular_acceleration = float(np.clip(
            angular_acceleration, -18.0, 18.0
        ))
        positions = self.data.xpos[self.cable_ids]
        center = np.average(positions, axis=0, weights=self.cable_mass)
        relative = positions - center
        alpha = np.array([0.0, 0.0, angular_acceleration])
        omega = np.array([0.0, 0.0, desired_yaw_rate])
        rotation = (
            np.cross(np.broadcast_to(alpha, relative.shape), relative)
            + np.cross(
                np.broadcast_to(omega, relative.shape),
                np.cross(np.broadcast_to(omega, relative.shape), relative),
            )
        )
        rotation -= np.average(rotation, axis=0, weights=self.cable_mass)
        return translation, rotation

    def _continuous_replay_targets(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        """COM position/velocity/acceleration and yaw derivatives in world time."""
        assert self._replay_reference is not None
        sample = self._replay_reference.sample(self._replay_elapsed)
        anchor = self._replay_reference.sample(self._replay_anchor_elapsed)
        scale = self.config.replay_time_scale
        yaw = self._replay_anchor_yaw + sample.yaw - anchor.yaw
        rate = sample.yaw_rate * scale
        alpha = sample.yaw_acceleration * scale**2
        anchor_rotation = self._planar_rotation(self._replay_anchor_yaw - anchor.yaw)
        tracked_offset = (
            self._rigid_reference_xy[self._replay_tracked_index]
            - self._rigid_reference_com_xy
        ) @ self._planar_rotation(yaw)
        tangent = np.array([-tracked_offset[1], tracked_offset[0]])
        position = (
            self._replay_anchor_tracked
            + (sample.position - anchor.position) @ anchor_rotation - tracked_offset
        )
        velocity = scale * sample.velocity @ anchor_rotation - rate * tangent
        acceleration = (
            scale**2 * sample.acceleration @ anchor_rotation
            - alpha * tangent + rate**2 * tracked_offset
        )
        return position, velocity, acceleration, yaw, rate, alpha

    def _continuous_replay_motion_acceleration(
        self, velocity_xy: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        position, velocity, feedforward, yaw, rate, alpha = self._continuous_replay_targets()
        xy = self.data.xpos[self.cable_ids, :2]
        com = np.average(xy, axis=0, weights=self.cable_mass)
        com_velocity = np.average(velocity_xy, axis=0, weights=self.cable_mass)
        acceleration = (
            feedforward + self.config.replay_position_gain * (position - com)
            + self.config.replay_velocity_gain * (velocity - com_velocity)
        )
        norm = float(np.linalg.norm(acceleration))
        if norm > self.config.rigid_translation_max_acceleration:
            acceleration *= self.config.rigid_translation_max_acceleration / norm
        translation = np.zeros((len(self.cable_ids), 3))
        translation[:, :2] = acceleration
        relative = xy - com
        relative_velocity = velocity_xy - com_velocity
        inertia = float(np.sum(self.cable_mass * np.sum(relative**2, axis=1)))
        actual_rate = float(np.sum(self.cable_mass * (
            relative[:, 0] * relative_velocity[:, 1]
            - relative[:, 1] * relative_velocity[:, 0]
        )) / max(inertia, 1e-12))
        _, actual_yaw = self._current_rigid_pose()
        angular_acceleration = float(np.clip(
            alpha + self.config.replay_yaw_position_gain * _wrap_angle(yaw - actual_yaw)
            + self.config.replay_yaw_velocity_gain * (rate - actual_rate), -18., 18.,
        ))
        rotation = np.zeros_like(translation)
        rotation[:, :2] = angular_acceleration * np.column_stack((
            -relative[:, 1], relative[:, 0],
        )) - actual_rate**2 * relative
        rotation -= np.average(rotation, axis=0, weights=self.cable_mass)
        return translation, rotation

    def _rigid_motion_speed(self) -> float:
        if self._converged_cable_motion:
            return self.config.rigid_motion_nominal_speed
        return (
            self.config.rigid_motion_nominal_speed
            * (self.config.motion_frequency_scale if self.config.rigid_frequency_scale is None
               else self.config.rigid_frequency_scale)
        )

    def _rigid_motion_path_state(
        self, current_offset: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Project the real cable COM onto L1/L2 and return local path state.

        The final scalar is metres per unit progress. Past the nominal end the
        final tangent remains active until the real COM crosses the exit line.
        """

        if self.config.motion_profile_version == "rigid_level1_single_pass_v2":
            distance = float(np.clip(
                current_offset[1], 0.0, self._l1_travel(),
            ))
            return (
                np.array([0.0, distance]),
                np.array([0.0, 1.0]),
                distance / self._l1_travel(),
                self._l1_travel(),
            )

        x_sign = 1.0 if math.cos(self.phase_offset) >= 0.0 else -1.0
        reflection = np.array([x_sign, 1.0])
        samples = _L2_ARC_SAMPLES * reflection
        sample_index = int(np.argmin(np.sum(
            (samples - current_offset) ** 2, axis=1,
        )))
        progress = sample_index / float(len(samples) - 1)
        control = RIGID_MOTION_L2_CONTROL * reflection
        one_minus = 1.0 - progress
        derivative = (
            3.0 * one_minus ** 2 * (control[1] - control[0])
            + 6.0 * one_minus * progress * (control[2] - control[1])
            + 3.0 * progress ** 2 * (control[3] - control[2])
        )
        metric = float(np.linalg.norm(derivative))
        tangent = derivative / max(metric, 1e-12)
        return samples[sample_index], tangent, progress, metric

    def _rigid_motion_rotation_from_progress(self, progress: float) -> float:
        progress = float(np.clip(progress, 0.0, 1.0))
        smooth_progress = progress * progress * (3.0 - 2.0 * progress)
        return (
            self._rigid_motion_rotation_sign
            * self.config.rigid_rotation_scale
            * RIGID_MOTION_ROTATION
            * smooth_progress
        )

    def _rigid_motion_rotation_state(
        self,
        progress: float,
        progress_metric: float,
        tangent: np.ndarray,
        current_velocity: np.ndarray,
    ) -> tuple[float, float]:
        """Return yaw and yaw rate driven by real, not scheduled, progress."""

        clipped_progress = float(np.clip(progress, 0.0, 1.0))
        forward_speed = max(float(np.dot(current_velocity, tangent)), 0.0)
        progress_rate = forward_speed / max(progress_metric, 1e-12)
        smooth_derivative = 6.0 * clipped_progress * (1.0 - clipped_progress)
        yaw_rate = (
            self._rigid_motion_rotation_sign
            * self.config.rigid_rotation_scale
            * RIGID_MOTION_ROTATION
            * smooth_derivative
            * progress_rate
        )
        return self._rigid_motion_rotation_from_progress(progress), yaw_rate

    def _rigid_motion_target(self, time_value: float) -> np.ndarray:
        """返回同起终点、无折返的L1直线或L2三次曲线质心位移。"""

        elapsed = max(0.0, float(time_value) - self.config.rigid_motion_start_time)
        speed = self._rigid_motion_speed()
        x_sign = 1.0 if math.cos(self.phase_offset) >= 0.0 else -1.0

        if self.config.motion_profile_version == "rigid_level1_single_pass_v2":
            progress = min(speed * elapsed, self._l1_travel())
            return np.array([0.0, progress])

        duration = RIGID_MOTION_L2_ARC_LENGTH / speed
        u = float(np.clip(elapsed / duration, 0.0, 1.0))
        control = RIGID_MOTION_L2_CONTROL * np.array([x_sign, 1.0])
        return _cubic_bezier(control, u)

    def _rigid_motion_rotation_target(self, time_value: float) -> float:
        """Return the nominal scheduled yaw for diagnostics only."""

        elapsed = max(0.0, float(time_value) - self.config.rigid_motion_start_time)
        progress = float(np.clip(elapsed / self._rigid_motion_duration(), 0.0, 1.0))
        return self._rigid_motion_rotation_from_progress(progress)

    def _rigid_motion_duration(self) -> float:
        if self._uses_replay_motion:
            return self._replay_valid_steps * self._replay_dt / self.config.replay_time_scale
        speed = self._rigid_motion_speed()
        path_length = (
            self._l1_travel()
            if self.config.motion_profile_version == "rigid_level1_single_pass_v2"
            else RIGID_MOTION_L2_ARC_LENGTH
        )
        return path_length / speed

    @property
    def rigid_motion_nominal_finished(self) -> bool:
        if self._uses_replay_motion:
            return bool(
                self._replay_valid_steps > 0
                and self._replay_elapsed
                >= (self._replay_valid_steps - 1) * self._replay_dt
            )
        return bool(
            self.config.motion_profile_version in RIGID_MOTION_PROFILES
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
        """Return whether the real cable COM crossed the L1/L2 exit line.

        多对象场景下语义为「所有车道对象均已越过终点线」。
        """

        if self.config.n_objects > 1:
            lane_objects = [
                obj for obj in self._objects if obj.lane is not None
            ]
            if not lane_objects:
                return False
            return all(obj.exited for obj in lane_objects)
        primary = self._objects[0]
        if primary.spec.gait is not None:
            return bool(primary.exited)
        if self._uses_replay_motion:
            # 仅当被截断的源条目回放完有效段才视为“越线”：
            # 满时长的条目表示源 episode 本身跑满时限，未越线。
            return bool(
                0 < self._replay_valid_steps < self._replay_horizon
                and self._replay_elapsed
                >= (self._replay_valid_steps - 1) * self._replay_dt
            )
        return bool(
            self.config.motion_profile_version in RIGID_MOTION_PROFILES
            and self.rigid_motion_com_y >= self.config.rigid_motion_exit_y
        )

    def _rigid_shape_hold_acceleration(
        self, time_value: float, velocity_xy: np.ndarray,
    ) -> np.ndarray:
        """保持随目标转角旋转的初始构型；不产生净平移或净转矩。"""

        current_xy = self.data.xpos[self.cable_ids, :2]
        current_com = np.average(current_xy, axis=0, weights=self.cable_mass)
        reference_relative = self._rigid_reference_xy - self._rigid_reference_com_xy
        com_velocity = np.average(velocity_xy, axis=0, weights=self.cable_mass)
        if self._uses_replay_motion:
            if self.config.replay_controller_version in CONTINUOUS_REPLAY_CONTROLLERS:
                _, _, _, target_yaw, target_yaw_rate, _ = self._continuous_replay_targets()
            else:
                index = self._replay_index()
                target_yaw = float(self._replay_yaw[index])
                target_yaw_rate = float(self._replay_yaw_rate[index])
        else:
            current_offset = current_com - self._rigid_reference_com_xy
            _, tangent, progress, progress_metric = (
                self._rigid_motion_path_state(current_offset)
            )
            target_yaw, target_yaw_rate = self._rigid_motion_rotation_state(
                progress, progress_metric, tangent, com_velocity,
            )
            if time_value < self.config.rigid_motion_start_time:
                target_yaw = 0.0
                target_yaw_rate = 0.0
        target_relative = reference_relative @ self._planar_rotation(target_yaw)
        current_relative = current_xy - current_com
        position_error = target_relative - current_relative

        relative_velocity = velocity_xy - com_velocity
        target_relative_velocity = target_yaw_rate * np.column_stack((
            -target_relative[:, 1], target_relative[:, 0],
        ))
        correction_xy = (
            self.config.rigid_shape_stiffness * position_error
            - self.config.rigid_shape_damping
            * (relative_velocity - target_relative_velocity)
        )
        correction_xy -= np.average(
            correction_xy, axis=0, weights=self.cable_mass
        )
        inertia = float(np.sum(
            self.cable_mass * np.sum(current_relative * current_relative, axis=1)
        ))
        torque = float(np.sum(
            self.cable_mass * (
                current_relative[:, 0] * correction_xy[:, 1]
                - current_relative[:, 1] * correction_xy[:, 0]
            )
        ))
        if inertia > 1e-12:
            angular_component = torque / inertia
            correction_xy -= angular_component * np.column_stack((
                -current_relative[:, 1], current_relative[:, 0],
            ))
        maximum_norm = float(np.max(np.linalg.norm(correction_xy, axis=1)))
        if maximum_norm > self.config.rigid_shape_max_acceleration:
            correction_xy *= (
                self.config.rigid_shape_max_acceleration / maximum_norm
            )
        result = np.zeros((len(self.cable_ids), 3))
        result[:, :2] = correction_xy
        return result

    def _current_rigid_pose(self) -> tuple[np.ndarray, float]:
        current_xy = self.data.xpos[self.cable_ids, :2]
        current_com = np.average(current_xy, axis=0, weights=self.cable_mass)
        reference = self._rigid_reference_xy - self._rigid_reference_com_xy
        current = current_xy - current_com
        root_mass = np.sqrt(self.cable_mass[:, None])
        covariance = (reference * root_mass).T @ (current * root_mass)
        left, _, right_t = np.linalg.svd(covariance)
        rotation = left @ right_t
        if np.linalg.det(rotation) < 0.0:
            left[:, -1] *= -1.0
            rotation = left @ right_t
        yaw = math.atan2(float(rotation[0, 1]), float(rotation[0, 0]))
        return current_com, yaw

    def _reset_stochastic_motion(self, *, randomize: bool) -> None:
        """为一个 episode 冻结平滑带限随机运动谱。

        随机数只在 reset 时生成；物理子步中只计算这些固定正弦基，因此同一
        seed 与场景对所有方法完全可复现，也不会引入与控制频率相关的白噪声。
        """

        if self.config.motion_regularity != "stochastic":
            self._stochastic_shape_frequency[:] = 1.0
            self._stochastic_shape_direction[:] = 1.0
            self._stochastic_shape_phase[:] = 0.0
            return

        generator = self.rng if randomize else np.random.default_rng(0)
        base_shape_frequency = np.array([
            3.4, 2.8, 4.6, 5.2, 2.3, 3.1, 2.5, 3.4,
        ])
        self._stochastic_shape_frequency[:] = (
            base_shape_frequency * generator.uniform(0.65, 1.35, 8)
        )
        self._stochastic_shape_direction[:] = generator.choice((-1.0, 1.0), 8)
        self._stochastic_shape_phase[:] = generator.uniform(0.0, 2.0 * math.pi, 8)

    # -------------------------------------------------------------------------
    # 5. 常用状态查询接口
    # -------------------------------------------------------------------------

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
        config: EnvConfig,
    ) -> tuple[mujoco.MjModel, list["DeformableSpec"]]:
        # The wheel uses platform-specific library names (.dll/.so/.dylib).
        # Loading the whole bundled plugin directory avoids encoding any one OS.
        plugin_dir = Path(mujoco.__file__).resolve().parent / "plugin"
        if not plugin_dir.is_dir():
            raise FileNotFoundError(
                f"MuJoCo bundled plugin directory was not found: {plugin_dir}"
            )
        mujoco.mj_loadAllPluginLibraries(str(plugin_dir))

        selected_robot = execution_robot_spec(config)
        if not selected_robot.xml_path.is_file():
            raise FileNotFoundError(
                f"Repository-owned {selected_robot.name} model definition is missing: "
                f"{selected_robot.xml_path}"
            )
        if selected_robot.name == "panda":
            panda_dir = resolve_menagerie_panda_dir()
            robot_assets = _panda_assets(str(panda_dir))
        else:
            if selected_robot.asset_dir is None or not selected_robot.asset_dir.is_dir():
                raise FileNotFoundError(
                    f"{selected_robot.name} mesh assets were not found: "
                    f"{selected_robot.asset_dir}"
                )
            robot_assets = _robot_assets(str(selected_robot.asset_dir))

        # 所有场景都从同一源模型编译，在编译阶段扩大真实碰撞桌面并删除旧的
        # 单侧实体挡板。机器人 XML 由当前配置注入，避免为每个机器人复制整套场景。
        object_specs = _build_object_specs(config)
        if config._uses_object_scene:
            offsets = _generated_composite_offsets(object_specs)
            scene_xml = build_scene_xml(
                object_specs,
                table_half_size=config.table_half_size,
                composite_offsets=offsets,
                njmax=1200 + 900 * (len(object_specs) - 1),
                nconmax=600 + 500 * (len(object_specs) - 1),
            )
            spec = mujoco.MjSpec.from_string(
                scene_xml,
                include={"robot.xml": selected_robot.xml_path.read_bytes()},
                assets={**robot_assets, **object_assets(object_specs)},
            )
        else:
            if config.cable_discretization == "spacing_020_v1":
                from .cable_discretization import spaced_cable_xml
                spec = mujoco.MjSpec.from_string(
                    spaced_cable_xml(XML_PATH.read_text(), .8 * config.cable_length_scale),
                    include={"robot.xml": selected_robot.xml_path.read_bytes()}, assets=robot_assets,
                )
            else:
                spec = mujoco.MjSpec.from_file(
                    str(XML_PATH),
                    include={"robot.xml": selected_robot.xml_path.read_bytes()},
                    assets=robot_assets,
                )
        base_body = next(
            body for body in spec.bodies if body.name == selected_robot.base_body_name
        )
        base_body.pos[:] += selected_robot.base_offset
        table = next(geom for geom in spec.geoms if geom.name == "table")
        table.size[:2] = config.table_half_size
        for geom in list(spec.geoms):
            if geom.name == "table_edge":
                spec.delete(geom)
        spec.stat.extent = max(float(spec.stat.extent), 1.80)

        if config.dynamicvla_cameras_enabled:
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

        # 修改线缆 OOD 属性（仅 legacy 单线缆路径；生成场景在对象规格
        # 构建阶段把缩放折叠进 cable 族的 XML 参数）。
        if not config._uses_object_scene:
            # 长度
            for body in spec.bodies:
                if body.name.startswith("cableB") and body.name != "cableB_first":
                    body.pos[:] *= config.cable_length_scale
            # 长度，密度，摩擦
            for geom in spec.geoms:
                if not geom.name.startswith("cableG"):
                    continue
                geom.fromto[3:] *= config.cable_length_scale
                geom.density *= config.cable_density_scale
                geom.friction[:] *= config.cable_friction_scale
            # 阻尼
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

        # 锥形身体轮廓（鱼/泥鳅）：按弧长缩放每个胶囊半径。
        for object_spec in object_specs:
            if object_spec.radius_profile == "uniform":
                continue
            node_count = object_spec.node_count
            radii = object_spec.radius_at(
                (np.arange(node_count) + 0.5) / node_count
            )
            for geom in spec.geoms:
                if not geom.name.startswith(f"{object_spec.name}G"):
                    continue
                index = int(geom.name[len(object_spec.name) + 1:])
                if 0 <= index < node_count:
                    geom.size[0] = float(radii[index])

        # 纯视觉装饰 geom（无碰撞/无质量）：尾鳍、蛇头、弹簧环片、彩带面、
        # 铜喷头、鞭柄等，让各族外观一眼可辨。
        for object_spec in object_specs:
            CableGraspEnv._add_object_decorations(spec, object_spec)

        # rigid_replay_v1 用的休眠刚化约束：把每根 cableB_i（i>=1）焊到
        # cableB_first。所有场景共用同一编译拓扑；active=False 使非回放
        # 回合的物理与无约束完全一致，回放回合在 reset 中按放置位姿激活。
        cable_body_names = sorted(
            body.name
            for body in spec.bodies
            if body.name.startswith("cableB")
            and body.name != "cableB_first"
        )
        for body_name in cable_body_names:
            weld = spec.add_equality()
            weld.type = mujoco.mjtEq.mjEQ_WELD
            weld.objtype = mujoco.mjtObj.mjOBJ_BODY
            weld.name = f"replay_rigidify_{body_name}"
            weld.name1 = "cableB_first"
            weld.name2 = body_name
            weld.active = False
        return spec.compile(), object_specs

    @staticmethod
    def _object_node_body_name(object_spec: "DeformableSpec", index: int) -> str:
        """composite 节点序号 → 生成 body 名（B_first/B_i/B_last）。"""

        last = object_spec.node_count - 1
        if index <= 0:
            return f"{object_spec.name}B_first"
        if index >= last:
            return f"{object_spec.name}B_last"
        return f"{object_spec.name}B_{index}"

    @staticmethod
    def _add_object_decorations(
        spec: mujoco.MjSpec, object_spec: "DeformableSpec"
    ) -> None:
        """在 composite 节点 body 上挂纯视觉装饰 geom。"""

        for plan in decoration_geoms(object_spec):
            index = int(round(
                plan["node"] * (object_spec.node_count - 1)
            ))
            body_name = CableGraspEnv._object_node_body_name(object_spec, index)
            try:
                body = spec.body(body_name)
            except Exception:
                continue
            geom_kwargs = dict(plan["geom"])
            geom_type_name = geom_kwargs.pop("type")
            geom_kwargs.setdefault("contype", 0)
            geom_kwargs.setdefault("conaffinity", 0)
            geom_kwargs.setdefault("density", 0.0)
            geom_kwargs.setdefault(
                "name", f"{object_spec.name}Deco{index}_{len(body.geoms)}"
            )
            body.add_geom(
                type=getattr(mujoco.mjtGeom, f"mjGEOM_{geom_type_name.upper()}"),
                **geom_kwargs,
            )

    def _object_body_ids(self, object_spec: "DeformableSpec") -> list[int]:
        """按对象 composite 前缀收集节点 body id（保持链序）。"""

        prefix = f"{object_spec.name}B"
        result: list[int] = []
        for body_id in range(1, self.model.nbody):
            name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
            ) or ""
            if name.startswith(prefix):
                result.append(body_id)
        if len(result) != object_spec.node_count:
            raise RuntimeError(
                f"composite {object_spec.name!r} produced {len(result)} "
                f"bodies, expected {object_spec.node_count}"
            )
        return result

    def _cable_bodies(self) -> list[int]:
        result: list[int] = []
        for object_spec in self._object_specs:
            result.extend(self._object_body_ids(object_spec))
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

    def _build_object_runtimes(self) -> list[_ObjectRuntime]:
        """为每个对象 composite 构建运行时状态与扁平索引偏移。"""

        runtimes: list[_ObjectRuntime] = []
        index0 = 0
        for spec in self._object_specs:
            ids = self._object_body_ids(spec)
            id_set = set(ids)
            count = len(ids)
            s = np.linspace(0.0, 1.0, count)
            mass = self.model.body_mass[ids].copy()
            free_joint = next(
                joint_id for joint_id in range(self.model.njnt)
                if (
                    int(self.model.jnt_bodyid[joint_id]) == ids[0]
                    and int(self.model.jnt_type[joint_id])
                    == mujoco.mjtJoint.mjJNT_FREE
                )
            )
            ball_joint_ids = [
                joint_id for joint_id in range(self.model.njnt)
                if (
                    int(self.model.jnt_bodyid[joint_id]) in id_set
                    and int(self.model.jnt_type[joint_id])
                    == mujoco.mjtJoint.mjJNT_BALL
                )
            ]
            geom_ids = np.array([
                geom_id for geom_id in range(self.model.ngeom)
                if (
                    int(self.model.geom_bodyid[geom_id]) in id_set
                    # 只取物理胶囊 geom（Deco* 是挂同 body 的纯视觉装饰）
                    and (
                        mujoco.mj_id2name(
                            self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
                        ) or ""
                    ).startswith(f"{spec.name}G")
                )
            ], dtype=int)
            max_geom_radius = float(
                self.model.geom_size[geom_ids, 0].max()
            )
            if spec.grasp_aperture is not None:
                aperture_limit = float(spec.grasp_aperture)
            else:
                aperture_limit = float(np.clip(
                    self.config.max_grasp_aperture
                    + 2.0 * (max_geom_radius - 0.014),
                    0.020,
                    0.120,
                ))
            runtimes.append(_ObjectRuntime(
                spec=spec,
                ids=ids,
                index0=index0,
                mass=mass,
                s=s,
                geom_ids=geom_ids,
                radius=float(self.model.geom_size[geom_ids, 0].max()),
                free_qadr=int(self.model.jnt_qposadr[free_joint]),
                free_dadr=int(self.model.jnt_dofadr[free_joint]),
                ball_qadr=self.model.jnt_qposadr[ball_joint_ids].copy(),
                lateral_space=math.pi * np.outer(
                    np.array([3.3, 7.7, 13.1, 19.3]), s
                ),
                longitudinal_space=math.pi * np.outer(
                    np.array([5.1, 11.6]), s
                ),
                vertical_space=math.pi * np.outer(
                    np.array([4.6, 10.4]), s
                ),
                aperture_limit=aperture_limit,
            ))
            index0 += count
        return runtimes

    def _layout_plan(
        self,
    ) -> list[tuple[np.ndarray, "LaneDrive | None"]]:
        """每个对象的初始质心位置与车道驱动（由布局决定）。"""

        config = self.config
        layout = config.multi_object_layout
        center = np.array([0.55, 0.0])
        base_angle = math.radians(config.conveyor_direction_deg)
        base_dir = np.array([math.cos(base_angle), math.sin(base_angle)])
        perpendicular = np.array([-base_dir[1], base_dir[0]])
        count = len(self._object_specs)
        plan: list[tuple[np.ndarray, "LaneDrive | None"]] = []
        for index in range(count):
            spec = self._object_specs[index]
            lane_degrees = float(config.conveyor_direction_deg)
            if layout == "conveyor":
                start = center - base_dir * (
                    0.70 + index * config.conveyor_spacing
                )
            elif layout == "parallel":
                offset = (index - (count - 1) / 2.0) * config.conveyor_spacing
                start = center + perpendicular * offset - base_dir * 0.70
            elif layout == "crossing":
                lane_degrees += index * config.crossing_angle_deg
                lane_dir = np.array([
                    math.cos(math.radians(lane_degrees)),
                    math.sin(math.radians(lane_degrees)),
                ])
                start = center - lane_dir * 0.70
            else:
                start = np.asarray(spec.start_com, dtype=float)
            lane = None
            if layout != "single":
                lane = LaneDrive(
                    origin=(float(start[0]), float(start[1])),
                    direction_deg=lane_degrees,
                    speed=float(config.conveyor_speed)
                    * float(config.motion_frequency_scale),
                    start_time=float(config.conveyor_start_delay),
                    travel=float(config.conveyor_travel),
                    hold_shape=config.motion_mode == "rigid",
                )
            plan.append((start, lane))
        return plan


def _build_object_specs(config: EnvConfig) -> list[DeformableSpec]:
    """按配置生成每对象物理规格；默认单线缆沿用 XML 文件中的标称参数。"""

    families = tuple(config.object_families) or (
        (config.object_family,) * config.n_objects
    )
    generated = config._uses_object_scene
    specs: list[DeformableSpec] = []
    for index, family in enumerate(families):
        name = f"{family}{index}" if generated else family
        overrides: dict = {}
        if generated and family == "cable":
            # OOD 缩放折叠进 XML 参数（生成路径不再走 XML 后处理缩放）。
            overrides = {
                "length": 0.80 * config.cable_length_scale,
                "density": 150.0 * config.cable_density_scale,
                "bend": 2e3 * config.cable_stiffness_scale,
                "twist": 1e4 * config.cable_stiffness_scale,
                "damping": 0.025 * config.cable_damping_scale,
                "friction": tuple(
                    config.cable_friction_scale * f
                    for f in (2.0, 0.08, 0.01)
                ),
            }
        if config.cable_discretization == "spacing_020_v1":
            from .cable_discretization import segment_count
            overrides["count"] = segment_count(.8 * config.cable_length_scale) + 1
        specs.append(family_spec(
            family,
            name,
            gait_amplitude_scale=config.gait_amplitude_scale,
            gait_frequency_scale=config.gait_frequency_scale,
            gait_swim_speed=config.gait_swim_speed,
            **overrides,
        ))
    return specs


def _generated_composite_offsets(
    object_specs: list[DeformableSpec],
) -> list[tuple[float, float, float]]:
    """生成场景编译期的 composite 放置点；reset 会立即重新摆位。"""

    offsets = []
    for index, object_spec in enumerate(object_specs):
        offsets.append((
            0.23 + 0.14 * index,
            -0.30 * index,
            object_spec.radius + 0.01,
        ))
    return offsets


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
