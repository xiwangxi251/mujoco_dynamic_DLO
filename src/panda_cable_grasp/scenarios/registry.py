"""Versioned experiment scenarios for dynamic cable grasping.

This module is intentionally independent from MuJoCo and the policy code.  It
defines the experiment protocol only; environment adapters can consume these
configs later without making scenario bookkeeping depend on a simulator.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from enum import Enum
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any


SCENARIO_SCHEMA_VERSION = 1
RIGID_MOTION_START_TIME = .80
BOUNDED_OU_PROFILE = "bounded_ou_rigid_v1"
CABLE_MOTION_VERSION = "converged_v1"


class MotionType(str, Enum):
    """How cable motion is generated during an episode."""

    STATIC = "static"
    RIGID = "rigid"
    SHAPE = "shape"
    COMBINED = "combined"


class FactorLevel(str, Enum):
    """Three-level factor used for amplitude and frequency sweeps."""

    LOW = "low"
    NOMINAL = "nominal"
    HIGH = "high"


class MotionRegularity(str, Enum):
    """Temporal structure of the commanded cable motion."""

    REGULAR = "regular"
    QUASIPERIODIC = "quasiperiodic"
    STOCHASTIC = "stochastic"
    # 单模态行波：空间周期波沿材料坐标传播，时间-空间均严格周期；
    # 接触摩擦下会产生净输送（类蠕动输运）。
    TRAVELING_WAVE = "traveling_wave"
    # 单模态驻波：空间节点/腹点固定的正弦模态随时间同步振荡，
    # 对称结构无净输送，是 regularity 轴上"完全可预测"的端点实现。
    STANDING_WAVE = "standing_wave"
    # 位置伺服正弦驻波：PD 伺服直接把线缆形状驱动到解析正弦目标
    # 曲线，几何上严格周期，是"正弦规律形状运动"的最直接实现。
    SINE_SERVO = "sine_servo"
    TWO_WAVE_PERIOD2 = "internal_bend_two_wave_period2_v1"
    TWO_WAVE_LOCAL_Z = "internal_bend_two_wave_local_z_v1"
    RANDOM_BEND_LOCAL_Z = "internal_bend_random_local_z_v1"
    SINGLE_WAVE_LOCAL_Z = "internal_bend_single_wave_local_z_v1"
    SINGLE_WAVE_ANGLE_LOCAL_Z = "internal_bend_single_wave_angle_local_z_v1"

    @property
    def uses_internal_bend_torque(self) -> bool:
        return self in {
            self.TWO_WAVE_PERIOD2, self.TWO_WAVE_LOCAL_Z, self.RANDOM_BEND_LOCAL_Z,
            self.SINGLE_WAVE_LOCAL_Z, self.SINGLE_WAVE_ANGLE_LOCAL_Z,
        }


INTERNAL_BEND_REGULARITIES = frozenset(
    mode.value for mode in MotionRegularity if mode.uses_internal_bend_torque
)


class ScenarioSplit(str, Enum):
    """Protocol partition; OOD scenes must never be used for model selection."""

    ID = "id"
    DEV = "dev"
    OOD = "ood"


class ScenarioSuite(str, Enum):
    """Named experiment bundles used by runners and paper tables."""

    CORE = "core"
    MOTION_SWEEP = "motion_sweep"
    OOD = "ood"
    PAPER = "paper"
    ALL = "all"


# The nominal strength is the current environment's disturbance_strength=1.5.
AMPLITUDE_STRENGTHS: Mapping[FactorLevel, float] = MappingProxyType({
    FactorLevel.LOW: 0.75,
    FactorLevel.NOMINAL: 1.50,
    FactorLevel.HIGH: 2.25,
})
FREQUENCY_SCALES: Mapping[FactorLevel, float] = MappingProxyType({
    FactorLevel.LOW: 2.0 / 3.0,
    FactorLevel.NOMINAL: 1.0,
    FactorLevel.HIGH: 1.5,
})

# Calibrated over seeds 20260804..20260815 using the mass-weighted mean 3-D
# node speed from t=0.8 s to t=7.4 s.  At the nominal shape settings this gives
# 0.2147 m/s, matching the measured L1/L2 rigid-motion speed (0.2128 m/s).
SHAPE_MOTION_SCALE = 0.4695

# New OOD sweeps sample a single multiplier per episode.  The bounds are
# relative to the corresponding nominal value; for amplitude this means the
# nominal disturbance_strength (1.5) is multiplied by the sampled value.
OOD_LOW_SCALE_RANGE = (0.5, 0.9)
OOD_HIGH_SCALE_RANGE = (1.1, 1.5)


# Nominal values are frozen from panda_cable_grasp.xml.  Scenario configs store
# scale factors relative to these values so an MjSpec adapter can apply them
# directly without duplicating unit conversions.
NOMINAL_CABLE_LENGTH_M = 0.80
NOMINAL_CABLE_RADIUS_M = 0.014
NOMINAL_CABLE_DENSITY_KG_M3 = 150.0
NOMINAL_CABLE_BEND_STIFFNESS = 2_000.0
NOMINAL_CABLE_TWIST_STIFFNESS = 10_000.0
NOMINAL_CABLE_DAMPING = 0.025
NOMINAL_CABLE_SLIDING_FRICTION = 2.0
NOMINAL_CABLE_TORSIONAL_FRICTION = 0.08
NOMINAL_CABLE_ROLLING_FRICTION = 0.01


_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def _enum_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, tuple):
        return [_enum_value(item) for item in value]
    if isinstance(value, list):
        return [_enum_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _enum_value(item) for key, item in value.items()}
    return value


def _is_close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


@dataclass(frozen=True)
class ScenarioConfig:
    """Validated, immutable and JSON-serializable experiment configuration.

    该对象只冻结方法无关的实验协议；``to_env_overrides``把它映射到已经实现的
    MuJoCo运动生成器和MjSpec线缆属性变体。
    """

    name: str
    split: ScenarioSplit
    motion_type: MotionType
    amplitude_level: FactorLevel = FactorLevel.NOMINAL
    frequency_level: FactorLevel = FactorLevel.NOMINAL
    regularity: MotionRegularity = MotionRegularity.QUASIPERIODIC
    motion_profile_version: str = "factorized_v2"
    # rigid_replay_v1 场景专用的轨迹库名；非回放场景必须为 None。
    replay_bank: str | None = None
    cable_motion_version: str | None = None
    rigid_motion_start_time: float = RIGID_MOTION_START_TIME
    replay_controller_version: str = "legacy_pd_v1"
    replay_weld_shape: bool = True
    rigid_drive_version: str = "feedback_v1"
    # static / 简单整体运动 / 复杂整体回放的初始形状库名：reset 时按 seed
    # 取条目、在有效区间采一个中间帧构型作为初始线缆形状。
    initial_shape_bank: str | None = None
    replay_use_snapshot_position: bool = False
    # None preserves the original model/bank placement. Used only by an
    # explicitly selected placement variant such as cable_x075_v1.
    initial_cable_center_x: float | None = None
    initial_placement_version: str = "legacy_v1"
    initial_placement_min_fraction: float = 0.5
    initial_placement_fallback_fraction: float = 0.4
    rigid_motion_speed_range: tuple[float, float] | None = None
    disturbance_strength: float = 1.50
    frequency_scale: float = 1.0
    shape_motion_scale: float = SHAPE_MOTION_SCALE
    # 显式机械臂启动等待（秒）：>0 时覆盖各运动模式原来的启动规则。
    # 默认 0 保留历史场景行为；当前 cable_x075_v1 全部设为 0.82。
    arm_motion_start_delay: float = 0.0

    cable_length_scale: float = 1.0
    cable_discretization: str = "legacy_v1"
    cable_length_ood: bool = False
    cable_material_profile: str = "nominal"
    cable_material_ood: bool = False
    cable_density_scale: float = 1.0
    cable_stiffness_scale: float = 1.0
    cable_damping_scale: float = 1.0
    cable_friction_scale: float = 1.0

    # 操作对象场景。默认与既有单线缆场景完全一致；``object_families``
    # 非空时逐对象指定族（长度须等于 n_objects），否则全体使用
    # ``object_family``。步态缩放只作用于带步态的对象族。
    object_family: str = "cable"
    object_families: tuple[str, ...] = ()
    n_objects: int = 1
    multi_object_layout: str = "single"
    conveyor_spacing: float = 0.55
    conveyor_speed: float = 0.22
    conveyor_direction_deg: float = 90.0
    crossing_angle_deg: float = 90.0
    gait_amplitude_scale: float = 1.0
    gait_frequency_scale: float = 1.0
    gait_swim_speed: float | None = None

    # Optional per-episode OOD ranges.  The concrete scalar fields above hold
    # the midpoint so the config remains directly usable by legacy callers;
    # ``sample_for_episode`` replaces them with a deterministic draw.
    disturbance_strength_range: tuple[float, float] | None = None
    frequency_scale_range: tuple[float, float] | None = None
    cable_length_scale_range: tuple[float, float] | None = None
    cable_material_scale_range: tuple[float, float] | None = None
    ood_factor: str | None = None
    ood_level: str | None = None

    description: str = ""
    tags: tuple[str, ...] = ()
    schema_version: int = SCENARIO_SCHEMA_VERSION

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "split", ScenarioSplit(self.split))
            object.__setattr__(self, "motion_type", MotionType(self.motion_type))
            object.__setattr__(
                self, "amplitude_level", FactorLevel(self.amplitude_level)
            )
            object.__setattr__(
                self, "frequency_level", FactorLevel(self.frequency_level)
            )
            object.__setattr__(
                self, "regularity", MotionRegularity(self.regularity)
            )
        except ValueError as error:
            raise ValueError(f"invalid categorical scenario value: {error}") from error

        if not isinstance(self.name, str) or not _NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                "scenario name must match ^[a-z][a-z0-9_]*$: "
                f"{self.name!r}"
            )
        if not isinstance(self.description, str):
            raise TypeError("description must be a string")
        if self.initial_cable_center_x is not None:
            if not math.isfinite(self.initial_cable_center_x):
                raise ValueError("initial_cable_center_x must be finite")
            if self.n_objects != 1 or self.object_family != "cable":
                raise ValueError("initial_cable_center_x requires a single cable")
        if self.initial_placement_version not in {'legacy_v1', 'sector_fraction_v1', 'sector_fraction_yaw_v2', 'simple_rigid_yaw_v3', 'sector_center_yaw_v1'}:
            raise ValueError('Unsupported initial placement version')
        internal_bend = self.regularity.uses_internal_bend_torque
        bounded_ou = self.motion_profile_version == BOUNDED_OU_PROFILE
        if self.cable_motion_version not in {None, CABLE_MOTION_VERSION}:
            raise ValueError("Unsupported cable motion version")
        if not math.isfinite(self.rigid_motion_start_time) or self.rigid_motion_start_time < 0:
            raise ValueError("rigid_motion_start_time must be finite and non-negative")
        if bounded_ou and (
            self.cable_motion_version != CABLE_MOTION_VERSION
            or self.motion_type is not MotionType.RIGID
            or self.rigid_drive_version != "surface_velocity_v1"
        ):
            raise ValueError("Bounded OU requires the converged rigid-motion protocol")
        if self.initial_placement_version == 'sector_center_yaw_v1' and not internal_bend:
            raise ValueError('Center-in-sector placement requires an internal bending drive')
        two_wave_combined = self.motion_type is MotionType.COMBINED and self.regularity in {
            MotionRegularity.TWO_WAVE_PERIOD2, MotionRegularity.TWO_WAVE_LOCAL_Z,
        }
        if internal_bend and (
                not self.uses_shape_motion or self.n_objects != 1 or self.object_family != 'cable'
                or (self.motion_type is MotionType.COMBINED and not two_wave_combined)
                or self.initial_shape_bank is not None
                or (not two_wave_combined and (
                    self.initial_placement_version != 'sector_center_yaw_v1'
                    or self.initial_placement_min_fraction != .3
                    or self.initial_placement_fallback_fraction != .3))
                or (two_wave_combined and (
                    self.initial_placement_version != 'simple_rigid_yaw_v3'
                    or self.motion_profile_version != 'rigid_level1_single_pass_v2'
                    or self.rigid_drive_version != 'surface_velocity_v1'))):
            raise ValueError('Internal bending requires centered shape placement or periodic L1 surface-motion placement')
        if self.initial_placement_version == 'simple_rigid_yaw_v3' and (
                (self.motion_type is not MotionType.RIGID and not two_wave_combined)
                or self.motion_profile_version != 'rigid_level1_single_pass_v2'
                or self.initial_shape_bank is not None
                or self.n_objects != 1 or self.object_family != 'cable'):
            raise ValueError('Simple rigid yaw requires a single simple-initial L1 cable')
        if self.initial_placement_version in {'sector_fraction_v1', 'sector_fraction_yaw_v2'} and self.motion_type is not MotionType.STATIC and not bounded_ou:
            raise ValueError('Sector placement requires static motion')
        if not 0 < self.initial_placement_fallback_fraction <= self.initial_placement_min_fraction <= 1:
            raise ValueError('Invalid static placement fractions')
        if self.initial_placement_version == 'sector_fraction_yaw_v2' and (
                self.initial_placement_min_fraction != .3 or self.initial_placement_fallback_fraction != .3):
            raise ValueError('Yaw-diverse static placement requires a strict 30% minimum')
        if self.rigid_motion_speed_range is not None:
            bounds = tuple(self.rigid_motion_speed_range)
            if len(bounds) != 2 or not all(math.isfinite(x) for x in bounds) or not 0 < bounds[0] <= bounds[1]:
                raise ValueError('Invalid rigid speed range')
            object.__setattr__(self, 'rigid_motion_speed_range', bounds)
        allowed_profiles = {
            "factorized_v1",
            "factorized_v2",
            "rigid_level1_single_pass_v2",
            "rigid_level2_single_pass_v2",
            "rigid_replay_v1",
            BOUNDED_OU_PROFILE,
        }
        if self.motion_profile_version not in allowed_profiles:
            raise ValueError(
                "unsupported registered motion_profile_version: "
                f"{self.motion_profile_version!r}"
            )
        uses_rigid_trajectory = self.motion_profile_version in {
            "rigid_level1_single_pass_v2",
            "rigid_level2_single_pass_v2",
            "rigid_replay_v1",
            BOUNDED_OU_PROFILE,
        }
        if uses_rigid_trajectory and self.motion_type not in {
            MotionType.RIGID, MotionType.COMBINED,
        }:
            raise ValueError(
                "Level-1/Level-2/replay trajectories require rigid or "
                "combined motion"
            )
        if (
            self.motion_type in {MotionType.RIGID, MotionType.COMBINED}
            and not uses_rigid_trajectory
        ):
            raise ValueError(
                "rigid and combined scenarios must explicitly select "
                "Level-1/Level-2 or the replay profile"
            )
        if self.rigid_drive_version not in {"feedback_v1", "force_tape_v1", "surface_velocity_v1"}:
            raise ValueError("unsupported rigid_drive_version")
        if self.rigid_drive_version == "force_tape_v1" and self.motion_profile_version not in {
            "rigid_level1_single_pass_v2", "rigid_level2_single_pass_v2",
        }:
            raise ValueError("rigid_drive_version requires L1/L2 motion")
        if self.rigid_drive_version == "surface_velocity_v1" and (
            self.motion_profile_version not in {"rigid_level1_single_pass_v2", "rigid_replay_v1", BOUNDED_OU_PROFILE}
            or self.motion_type not in {MotionType.RIGID, MotionType.COMBINED}
            or self.replay_controller_version == "force_tape_v5"
        ):
            raise ValueError("surface_velocity_v1 requires L1 or replay velocity motion without force tape")
        if self.replay_controller_version not in {"legacy_pd_v1", "continuous_ff_v2", "continuous_ff_v3", "continuous_ff_v4", "force_tape_v5"}:
            raise ValueError("unsupported replay_controller_version")
        if self.replay_controller_version != "legacy_pd_v1" and self.motion_profile_version != "rigid_replay_v1":
            raise ValueError("replay_controller_version requires the replay profile")
        if not self.replay_weld_shape and (
            self.motion_profile_version != "rigid_replay_v1"
            or self.rigid_drive_version != "surface_velocity_v1"
        ):
            raise ValueError("unwelded replay requires surface velocity replay")
        if self.motion_profile_version == "rigid_replay_v1":
            if self.replay_bank is None or not _NAME_PATTERN.fullmatch(
                self.replay_bank
            ):
                raise ValueError(
                    "rigid_replay_v1 scenarios require a lowercase "
                    "replay_bank name"
                )
        elif self.replay_bank is not None:
            raise ValueError(
                "replay_bank is only valid with the rigid_replay_v1 profile"
            )
        if self.initial_shape_bank is not None:
            if not _NAME_PATTERN.fullmatch(self.initial_shape_bank):
                raise ValueError(
                    "initial_shape_bank must be a lowercase identifier"
                )
            if self.motion_profile_version == "rigid_replay_v1":
                if self.initial_shape_bank != self.replay_bank:
                    raise ValueError(
                        "initial_shape_bank with rigid_replay_v1 must equal "
                        "replay_bank so the frozen shape snapshot and the "
                        "replayed motion share one source episode"
                    )
            elif self.motion_type is not MotionType.STATIC and not (
                self.motion_type is MotionType.RIGID
                and self.motion_profile_version in {"rigid_level1_single_pass_v2", BOUNDED_OU_PROFILE}
            ):
                raise ValueError(
                    "initial_shape_bank requires static, simple rigid motion "
                    "or rigid_replay_v1"
                )
        if not isinstance(self.replay_use_snapshot_position, bool):
            raise TypeError("replay_use_snapshot_position must be bool")
        if self.replay_use_snapshot_position and (
            self.motion_profile_version != "rigid_replay_v1" or self.initial_shape_bank is None
        ):
            raise ValueError("replay_use_snapshot_position requires replay and initial_shape_bank")
        if not isinstance(self.cable_material_profile, str) or not _NAME_PATTERN.fullmatch(
            self.cable_material_profile
        ):
            raise ValueError("cable_material_profile must be a lowercase identifier")
        if isinstance(self.tags, str):
            raise TypeError("tags must be an iterable of strings, not one string")
        tags = tuple(self.tags)
        if any(not isinstance(tag, str) or not _NAME_PATTERN.fullmatch(tag) for tag in tags):
            raise ValueError("every tag must be a lowercase identifier")
        if len(tags) != len(set(tags)):
            raise ValueError("scenario tags must be unique")
        object.__setattr__(self, "tags", tags)

        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != SCENARIO_SCHEMA_VERSION
        ):
            raise ValueError(
                f"schema_version must be {SCENARIO_SCHEMA_VERSION}, "
                f"got {self.schema_version!r}"
            )
        for flag_name in ("cable_length_ood", "cable_material_ood"):
            if not isinstance(getattr(self, flag_name), bool):
                raise TypeError(f"{flag_name} must be bool")

        numeric_fields = (
            "disturbance_strength",
            "frequency_scale",
            "shape_motion_scale",
            "cable_length_scale",
            "cable_density_scale",
            "cable_stiffness_scale",
            "cable_damping_scale",
            "cable_friction_scale",
        )
        for field_name in numeric_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool):
                raise TypeError(f"{field_name} must be numeric, not bool")
            try:
                value = float(value)
            except (TypeError, ValueError) as error:
                raise TypeError(f"{field_name} must be numeric") from error
            if not math.isfinite(value):
                raise ValueError(f"{field_name} must be finite")
            object.__setattr__(self, field_name, value)

        range_fields = (
            "disturbance_strength_range",
            "frequency_scale_range",
            "cable_length_scale_range",
            "cable_material_scale_range",
        )
        for field_name in range_fields:
            value = getattr(self, field_name)
            if value is None:
                continue
            if isinstance(value, (str, bytes)):
                raise TypeError(f"{field_name} must be a pair of numeric bounds")
            try:
                bounds = tuple(value)
            except TypeError as error:
                raise TypeError(
                    f"{field_name} must be a pair of numeric bounds"
                ) from error
            if len(bounds) != 2:
                raise ValueError(f"{field_name} must contain exactly two bounds")
            try:
                bounds = (float(bounds[0]), float(bounds[1]))
            except (TypeError, ValueError) as error:
                raise TypeError(f"{field_name} bounds must be numeric") from error
            if (
                not all(math.isfinite(bound) and bound > 0.0 for bound in bounds)
                or bounds[0] > bounds[1]
            ):
                raise ValueError(
                    f"{field_name} must be finite, positive and ordered"
                )
            object.__setattr__(self, field_name, bounds)

        for field_name in ("ood_factor", "ood_level"):
            value = getattr(self, field_name)
            if value is not None and (
                not isinstance(value, str) or not _NAME_PATTERN.fullmatch(value)
            ):
                raise ValueError(f"{field_name} must be a lowercase identifier")

        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` when fields do not form a coherent scenario."""
        if self.disturbance_strength < 0.0 or self.frequency_scale < 0.0:
            raise ValueError("motion strength and frequency scale must be non-negative")
        if self.motion_type is MotionType.STATIC:
            if not _is_close(self.disturbance_strength, 0.0):
                raise ValueError("static scenarios require disturbance_strength=0")
            if not _is_close(self.frequency_scale, 0.0):
                raise ValueError("static scenarios require frequency_scale=0")
            if self.amplitude_level is not FactorLevel.NOMINAL:
                raise ValueError("static scenarios use nominal amplitude by convention")
            if self.frequency_level is not FactorLevel.NOMINAL:
                raise ValueError("static scenarios use nominal frequency by convention")
            if self.regularity is not MotionRegularity.REGULAR:
                raise ValueError("static scenarios use regular regularity by convention")
        else:
            expected_strength = AMPLITUDE_STRENGTHS[self.amplitude_level]
            expected_frequency = FREQUENCY_SCALES[self.frequency_level]
            if (
                self.disturbance_strength_range is None
                and not _is_close(self.disturbance_strength, expected_strength)
            ):
                raise ValueError(
                    "disturbance_strength does not match amplitude_level: "
                    f"expected {expected_strength}, got {self.disturbance_strength}"
                )
            if (
                self.frequency_scale_range is None
                and not _is_close(self.frequency_scale, expected_frequency)
            ):
                raise ValueError(
                    "frequency_scale does not match frequency_level: "
                    f"expected {expected_frequency}, got {self.frequency_scale}"
                )

        positive_fields = (
            "shape_motion_scale",
            "cable_length_scale",
            "cable_density_scale",
            "cable_stiffness_scale",
            "cable_damping_scale",
            "cable_friction_scale",
        )
        for field_name in positive_fields:
            if getattr(self, field_name) <= 0.0:
                raise ValueError(f"{field_name} must be positive")

        for field_name, value_name in (
            ("disturbance_strength_range", "disturbance_strength"),
            ("frequency_scale_range", "frequency_scale"),
            ("cable_length_scale_range", "cable_length_scale"),
        ):
            bounds = getattr(self, field_name)
            if bounds is not None and not (bounds[0] <= getattr(self, value_name) <= bounds[1]):
                raise ValueError(
                    f"{value_name} midpoint must lie inside {field_name}"
                )
            if bounds is not None and self.split is not ScenarioSplit.OOD:
                raise ValueError(f"{field_name} is only valid in the OOD split")

        material_range = self.cable_material_scale_range
        if material_range is not None:
            if self.split is not ScenarioSplit.OOD:
                raise ValueError("cable_material_scale_range is only valid in OOD")
            material_values = (
                self.cable_density_scale,
                self.cable_stiffness_scale,
                self.cable_damping_scale,
                self.cable_friction_scale,
            )
            if not all(
                material_range[0] <= value <= material_range[1]
                for value in material_values
            ) or not all(_is_close(value, material_values[0]) for value in material_values[1:]):
                raise ValueError(
                    "material range requires one shared midpoint for all material scales"
                )

        if self.ood_factor is not None or self.ood_level is not None:
            if self.split is not ScenarioSplit.OOD:
                raise ValueError("ood_factor/ood_level are only valid in OOD")
            if self.ood_factor not in {"amplitude", "frequency", "length", "material"}:
                raise ValueError(f"unsupported ood_factor: {self.ood_factor!r}")
            if self.ood_level not in {"low", "high"}:
                raise ValueError(f"unsupported ood_level: {self.ood_level!r}")

        if self.cable_discretization not in {"legacy_v1", "spacing_020_v1"}:
            raise ValueError("unsupported cable discretization")
        length_is_nominal = _is_close(self.cable_length_scale, 1.0)
        if self.cable_length_ood == length_is_nominal:
            expected = "non-nominal" if self.cable_length_ood else "nominal"
            raise ValueError(
                f"cable_length_ood={self.cable_length_ood} requires {expected} length"
            )

        nominal_material_values = (
            (self.cable_density_scale, 1.0),
            (self.cable_stiffness_scale, 1.0),
            (self.cable_damping_scale, 1.0),
            (self.cable_friction_scale, 1.0),
        )
        material_is_nominal = (
            self.cable_material_profile == "nominal"
            and all(_is_close(value, nominal) for value, nominal in nominal_material_values)
        )
        if material_range is not None:
            material_is_nominal = False
        if self.cable_material_ood == material_is_nominal:
            expected = "non-nominal" if self.cable_material_ood else "nominal"
            raise ValueError(
                f"cable_material_ood={self.cable_material_ood} requires {expected} material"
            )
        if (self.cable_length_ood or self.cable_material_ood) and self.split is not ScenarioSplit.OOD:
            raise ValueError("cable length/material OOD is only valid in the OOD split")

        # 操作对象场景校验（与 EnvConfig.__post_init__ 的约束一致）
        from ..env.objects import OBJECT_FAMILIES
        if self.object_family not in OBJECT_FAMILIES:
            raise ValueError(
                f"unsupported object_family: {self.object_family!r}"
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
        if isinstance(self.object_families, str):
            raise TypeError("object_families must be an iterable of strings")
        object_families = tuple(self.object_families)
        if object_families:
            if len(object_families) != self.n_objects:
                raise ValueError(
                    "object_families must be empty or contain n_objects entries"
                )
            unknown = [
                family for family in object_families
                if family not in OBJECT_FAMILIES
            ]
            if unknown:
                raise ValueError(f"unknown object_families: {unknown!r}")
        object.__setattr__(self, "object_families", object_families)
        for name in (
            "conveyor_spacing", "conveyor_speed", "conveyor_direction_deg",
            "crossing_angle_deg", "gait_amplitude_scale",
            "gait_frequency_scale",
        ):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if self.conveyor_spacing <= 0.0:
            raise ValueError("conveyor_spacing must be positive")
        if self.conveyor_speed < 0.0:
            raise ValueError("conveyor_speed must be non-negative")
        if self.gait_amplitude_scale <= 0.0 or self.gait_frequency_scale <= 0.0:
            raise ValueError("gait amplitude/frequency scales must be positive")
        if self.gait_swim_speed is not None and (
            not isinstance(self.gait_swim_speed, (int, float))
            or isinstance(self.gait_swim_speed, bool)
            or not math.isfinite(float(self.gait_swim_speed))
        ):
            raise ValueError("gait_swim_speed must be a finite number or None")

    @property
    def uses_rigid_motion(self) -> bool:
        return self.motion_type in (MotionType.RIGID, MotionType.COMBINED)

    @property
    def uses_shape_motion(self) -> bool:
        return self.motion_type in (MotionType.SHAPE, MotionType.COMBINED)

    def _field_dict(self) -> dict[str, Any]:
        return {
            item.name: _enum_value(getattr(self, item.name))
            for item in fields(self)
        }

    def _identity_payload(self) -> dict[str, Any]:
        payload = self._field_dict()
        # Prose and search tags can evolve without changing the actual scenario.
        payload.pop("description")
        payload.pop("tags")
        # A sampled episode has different concrete scalar values, but it is
        # still the same registered scenario/paired seed.  Keep the declared
        # range in the identity and omit the sampled realization.
        for range_name, value_name in (
            ("disturbance_strength_range", "disturbance_strength"),
            ("frequency_scale_range", "frequency_scale"),
            ("cable_length_scale_range", "cable_length_scale"),
        ):
            if payload.get(range_name) is not None:
                payload.pop(value_name, None)
        if payload.get("cable_material_scale_range") is not None:
            for value_name in (
                "cable_density_scale",
                "cable_stiffness_scale",
                "cable_damping_scale",
                "cable_friction_scale",
            ):
                payload.pop(value_name, None)
        # 对象场景字段在默认值时从身份中剔除，保证既有场景的
        # scenario_id/scenario_hash 不因新增字段而改变。
        object_defaults = {
            "cable_discretization": "legacy_v1",
            "object_family": "cable",
            "object_families": [],
            "n_objects": 1,
            "multi_object_layout": "single",
            "conveyor_spacing": 0.55,
            "conveyor_speed": 0.22,
            "conveyor_direction_deg": 90.0,
            "crossing_angle_deg": 90.0,
            "gait_amplitude_scale": 1.0,
            "gait_frequency_scale": 1.0,
            "gait_swim_speed": None,
            "replay_bank": None,
            "cable_motion_version": None,
            "rigid_motion_start_time": RIGID_MOTION_START_TIME,
            "replay_controller_version": "legacy_pd_v1",
            "replay_weld_shape": True,
            "rigid_drive_version": "feedback_v1",
            "initial_shape_bank": None,
            "replay_use_snapshot_position": False,
            "initial_cable_center_x": None,
            "initial_placement_version": "legacy_v1",
            "initial_placement_min_fraction": 0.5,
            "initial_placement_fallback_fraction": 0.4,
            "rigid_motion_speed_range": None,
            "arm_motion_start_delay": 0.0,
        }
        for field_name, default_value in object_defaults.items():
            if payload.get(field_name) == default_value:
                payload.pop(field_name, None)
        return payload

    @property
    def scenario_hash(self) -> str:
        canonical = json.dumps(
            self._identity_payload(),
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @property
    def scenario_id(self) -> str:
        return f"scenario-v{self.schema_version}-{self.scenario_hash[:16]}"

    def asdict(self, *, include_identity: bool = True) -> dict[str, Any]:
        """Return a plain JSON-friendly dict (enums/tuples become strings/lists)."""
        result = self._field_dict()
        if include_identity:
            result["scenario_id"] = self.scenario_id
            result["scenario_hash"] = self.scenario_hash
        return result

    def canonical_json(self, *, include_identity: bool = True) -> str:
        return json.dumps(
            self.asdict(include_identity=include_identity),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    def to_env_overrides(self) -> dict[str, Any]:
        """返回可直接传给当前 ``EnvConfig`` 的行为字段。"""
        return {
            "disturbance_strength": self.disturbance_strength,
            "motion_mode": self.motion_type.value,
            "motion_profile_version": self.motion_profile_version,
            "replay_bank": self.replay_bank,
            "cable_motion_version": self.cable_motion_version,
            "rigid_motion_start_time": self.rigid_motion_start_time,
            **({"rigid_rotation_scale": 0.0,
                "rigid_velocity_gain": 224.0 if self.rigid_motion_speed_range else 32.0,
                "rigid_shape_stiffness": 2200.0, "rigid_shape_damping": 90.0,
                "rigid_shape_max_acceleration": 65.0,
                "table_half_size": (1.20, 1.65)} if self.cable_motion_version else {}),
            "replay_controller_version": self.replay_controller_version,
            "replay_weld_shape": self.replay_weld_shape,
            "rigid_drive_version": self.rigid_drive_version,
            "initial_shape_bank": self.initial_shape_bank,
            "replay_use_snapshot_position": self.replay_use_snapshot_position,
            "initial_cable_center_x": self.initial_cable_center_x,
            "initial_placement_version": self.initial_placement_version,
            "initial_placement_min_fraction": self.initial_placement_min_fraction,
            "initial_placement_fallback_fraction": self.initial_placement_fallback_fraction,
            "rigid_motion_speed_range": self.rigid_motion_speed_range,
            "rigid_motion_nominal_speed": 0.25,
            "motion_regularity": self.regularity.value,
            "motion_frequency_scale": self.frequency_scale,
            "shape_motion_scale": self.shape_motion_scale,
            "cable_length_scale": self.cable_length_scale,
            "cable_discretization": self.cable_discretization,
            "cable_density_scale": self.cable_density_scale,
            "cable_stiffness_scale": self.cable_stiffness_scale,
            "cable_damping_scale": self.cable_damping_scale,
            "cable_friction_scale": self.cable_friction_scale,
            "object_family": self.object_family,
            "object_families": self.object_families,
            "n_objects": self.n_objects,
            "multi_object_layout": self.multi_object_layout,
            "conveyor_spacing": self.conveyor_spacing,
            "conveyor_speed": self.conveyor_speed,
            "conveyor_direction_deg": self.conveyor_direction_deg,
            "crossing_angle_deg": self.crossing_angle_deg,
            "gait_amplitude_scale": self.gait_amplitude_scale,
            "gait_frequency_scale": self.gait_frequency_scale,
            "gait_swim_speed": self.gait_swim_speed,
            "arm_motion_start_delay": self.arm_motion_start_delay,
        }

    def sample_for_episode(self, seed: int) -> "ScenarioConfig":
        """Return a deterministic realization of any declared OOD ranges.

        The draw is keyed by the registered scenario identity, seed and field
        name, so paired methods receive exactly the same physical parameters
        even when they run in different worker processes.
        """

        updates: dict[str, Any] = {}

        def draw(bounds: tuple[float, float], field_name: str) -> float:
            token = f"{self.scenario_id}:{int(seed)}:{field_name}".encode("ascii")
            digest = hashlib.sha256(token).digest()
            unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
            return bounds[0] + (bounds[1] - bounds[0]) * unit

        if self.disturbance_strength_range is not None:
            updates["disturbance_strength"] = draw(
                self.disturbance_strength_range, "disturbance_strength"
            )
        if self.frequency_scale_range is not None:
            updates["frequency_scale"] = draw(
                self.frequency_scale_range, "frequency_scale"
            )
        if self.cable_length_scale_range is not None:
            updates["cable_length_scale"] = draw(
                self.cable_length_scale_range, "cable_length_scale"
            )
        if self.cable_material_scale_range is not None:
            material_scale = draw(
                self.cable_material_scale_range, "cable_material_scale"
            )
            updates.update({
                "cable_density_scale": material_scale,
                "cable_stiffness_scale": material_scale,
                "cable_damping_scale": material_scale,
                "cable_friction_scale": material_scale,
            })
        return self if not updates else replace(self, **updates)

    @classmethod
    def from_dict(cls, source: Mapping[str, Any]) -> "ScenarioConfig":
        """Restore a config and verify optional serialized identity fields."""
        payload = dict(source)
        expected_id = payload.pop("scenario_id", None)
        expected_hash = payload.pop("scenario_hash", None)
        if "tags" in payload:
            payload["tags"] = tuple(payload["tags"])
        scenario = cls(**payload)
        if expected_id is not None and expected_id != scenario.scenario_id:
            raise ValueError(
                f"scenario_id mismatch: expected {expected_id}, got {scenario.scenario_id}"
            )
        if expected_hash is not None and expected_hash != scenario.scenario_hash:
            raise ValueError("scenario_hash mismatch")
        return scenario


class ScenarioRegistry(Mapping[str, ScenarioConfig]):
    """Immutable name-to-config mapping with deterministic split queries."""

    def __init__(self, scenarios: tuple[ScenarioConfig, ...] | list[ScenarioConfig]):
        by_name: dict[str, ScenarioConfig] = {}
        by_id: dict[str, str] = {}
        for scenario in scenarios:
            if not isinstance(scenario, ScenarioConfig):
                raise TypeError("ScenarioRegistry accepts ScenarioConfig values only")
            if scenario.name in by_name:
                raise ValueError(f"duplicate scenario name: {scenario.name}")
            if scenario.scenario_id in by_id:
                raise ValueError(
                    "duplicate scenario identity: "
                    f"{scenario.name} and {by_id[scenario.scenario_id]}"
                )
            by_name[scenario.name] = scenario
            by_id[scenario.scenario_id] = scenario.name
        self._by_name = MappingProxyType(by_name)

    def __getitem__(self, name: str) -> ScenarioConfig:
        try:
            return self._by_name[name]
        except KeyError as error:
            choices = ", ".join(sorted(self._by_name))
            raise KeyError(f"unknown scenario {name!r}; choices: {choices}") from error

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._by_name))

    def __len__(self) -> int:
        return len(self._by_name)

    def list(self, split: ScenarioSplit | str | None = None) -> tuple[ScenarioConfig, ...]:
        selected_split = None if split is None else ScenarioSplit(split)
        return tuple(
            self._by_name[name]
            for name in sorted(self._by_name)
            if selected_split is None or self._by_name[name].split is selected_split
        )

    def names(self, split: ScenarioSplit | str | None = None) -> tuple[str, ...]:
        return tuple(scenario.name for scenario in self.list(split))

    def asdict(self, split: ScenarioSplit | str | None = None) -> list[dict[str, Any]]:
        return [scenario.asdict() for scenario in self.list(split)]


def _scenario(
    name: str,
    split: ScenarioSplit,
    motion_type: MotionType,
    *,
    amplitude: FactorLevel = FactorLevel.NOMINAL,
    frequency: FactorLevel = FactorLevel.NOMINAL,
    regularity: MotionRegularity = MotionRegularity.QUASIPERIODIC,
    description: str = "",
    tags: tuple[str, ...] = (),
    **overrides: Any,
) -> ScenarioConfig:
    if motion_type is MotionType.STATIC:
        strength = 0.0
        frequency_scale = 0.0
    else:
        strength = AMPLITUDE_STRENGTHS[amplitude]
        frequency_scale = FREQUENCY_SCALES[frequency]
    disturbance_range = overrides.get("disturbance_strength_range")
    frequency_range = overrides.get("frequency_scale_range")
    length_range = overrides.get("cable_length_scale_range")
    material_range = overrides.get("cable_material_scale_range")
    if disturbance_range is not None:
        strength = sum(disturbance_range) / 2.0
    if frequency_range is not None:
        frequency_scale = sum(frequency_range) / 2.0
    if length_range is not None:
        overrides["cable_length_scale"] = sum(length_range) / 2.0
    if material_range is not None:
        material_midpoint = sum(material_range) / 2.0
        overrides.update({
            "cable_density_scale": material_midpoint,
            "cable_stiffness_scale": material_midpoint,
            "cable_damping_scale": material_midpoint,
            "cable_friction_scale": material_midpoint,
        })
    return ScenarioConfig(
        name=name,
        split=split,
        motion_type=motion_type,
        amplitude_level=amplitude,
        frequency_level=frequency,
        regularity=regularity,
        disturbance_strength=strength,
        frequency_scale=frequency_scale,
        description=description,
        tags=tags,
        **overrides,
    )


def _registered_scenarios() -> list[ScenarioConfig]:
    scenarios = [
        _scenario(
            "id_static",
            ScenarioSplit.ID,
            MotionType.STATIC,
            regularity=MotionRegularity.REGULAR,
            description="No commanded cable motion.",
            tags=("motion_axis",),
        )
    ]

    for level in FactorLevel:
        shape_name = (
            "id_shape_nominal_current"
            if level is FactorLevel.NOMINAL
            else f"id_shape_{level.value}"
        )
        scenarios.append(_scenario(
            shape_name,
            ScenarioSplit.ID,
            MotionType.SHAPE,
            amplitude=level,
            frequency=level,
            description=(
                "Mean-removed quasiperiodic shape motion at "
                f"{level.value} difficulty."
            ),
            tags=("main_grid", "shape"),
        ))

    # L1/L2 are formal ID factors.  Every rigid component is explicit in the
    # scenario name; no registered scenario can fall back to the removed
    # bounded quasiperiodic whole-object trajectory.
    for trajectory, profile in (
        ("l1", "rigid_level1_single_pass_v2"),
        ("l2", "rigid_level2_single_pass_v2"),
    ):
        for motion_type in (MotionType.RIGID, MotionType.COMBINED):
            for level in FactorLevel:
                scenarios.append(_scenario(
                    f"id_{motion_type.value}_{trajectory}_{level.value}",
                    ScenarioSplit.ID,
                    motion_type,
                    amplitude=level,
                    frequency=level,
                    motion_profile_version=profile,
                    description=(
                        f"{motion_type.value} ID scene with one-way "
                        f"{trajectory.upper()} translation and finite rotation "
                        f"at {level.value} speed."
                    ),
                    tags=("main_grid", f"rigid_{trajectory}"),
                ))

    # 轨迹回放式随机整体运动对照：线缆保持初始形状，COM 与 yaw 跟随轨迹库
    # 中某个材料节点的平面轨迹。库由对应源场景的无机器人自由演化录制，
    # 因此配对 seed 下回放刚体的目标点运动学与形变场景逐点一致。
    for source, bank in (
        ("shape", "replay_src_shape_nominal_v1"),
        ("combined", "replay_src_combined_l1_v1"),
    ):
        scenarios.append(_scenario(
            f"id_rigid_replay_{source}_nominal",
            ScenarioSplit.ID,
            MotionType.RIGID,
            amplitude=FactorLevel.NOMINAL,
            frequency=FactorLevel.NOMINAL,
            motion_profile_version="rigid_replay_v1",
            replay_bank=bank,
            description=(
                f"Shape-frozen cable replaying a mid-cable material point "
                f"trajectory recorded from the {source} scene; random "
                f"global motion matched to deformation intensity."
            ),
            tags=("main_grid", "rigid_replay"),
        ))

    # 复杂初始形状静态场景：线缆按形变源轨迹库中配对 seed 的某个中间帧
    # 构型初始化，之后无驱动；与 id_shape_nominal_current 同 seed 配对。
    scenarios.append(_scenario(
        "id_static_midshape_v1",
        ScenarioSplit.ID,
        MotionType.STATIC,
        regularity=MotionRegularity.REGULAR,
        initial_shape_bank="replay_src_shape_nominal_v1",
        description=(
            "Static scene whose initial cable shape is a mid-episode "
            "snapshot sampled from the shape-deformation bank; seed-paired "
            "with id_shape_nominal_current."
        ),
        tags=("motion_axis", "initial_shape"),
    ))

    # 25Hz learned-policy protocol variant: same midshape-initialisation
    # semantics, bank recorded at control_dt=0.04 (frame_skip=20) so policy
    # CLIs that pin the 25Hz cadence stay protocol-consistent.
    scenarios.append(_scenario(
        "id_static_midshape_25hz_v1",
        ScenarioSplit.ID,
        MotionType.STATIC,
        regularity=MotionRegularity.REGULAR,
        initial_shape_bank="replay_src_shape_nominal_25hz_v1",
        description=(
            "25Hz-control variant of id_static_midshape_v1 for "
            "learned-policy CLIs pinned at frame_skip=20; seed-paired "
            "with id_shape_nominal_current."
        ),
        tags=("motion_axis", "initial_shape"),
    ))

    # 25Hz learned-policy protocol variant: same replay semantics, bank
    # recorded at control_dt=0.04 (frame_skip=20) so policy CLIs that pin
    # the 25Hz cadence stay protocol-consistent.
    scenarios.append(_scenario(
        "id_rigid_replay_shape_nominal_25hz",
        ScenarioSplit.ID,
        MotionType.RIGID,
        amplitude=FactorLevel.NOMINAL,
        frequency=FactorLevel.NOMINAL,
        motion_profile_version="rigid_replay_v1",
        replay_bank="replay_src_shape_nominal_25hz_v1",
        description=(
            "Shape-frozen cable replaying a mid-cable material point "
            "trajectory recorded from the shape scene at 25Hz control "
            "(frame_skip=20); seed-paired with the learned-policy eval "
            "seed bases."
        ),
        tags=("rigid_replay", "policy_eval"),
    ))

    # 复杂构型回放：冻结形状取自配对条目中间帧快照（与 id_static_midshape_v1
    # 同种子同帧），刚体运动仍从 t=0 起沿配对条目完整回放。
    for suffix, bank in (
        ("v1", "replay_src_shape_nominal_v1"),
        ("25hz", "replay_src_shape_nominal_25hz_v1"),
    ):
        scenarios.append(_scenario(
            f"id_rigid_replay_midshape_{suffix}",
            ScenarioSplit.ID,
            MotionType.RIGID,
            amplitude=FactorLevel.NOMINAL,
            frequency=FactorLevel.NOMINAL,
            motion_profile_version="rigid_replay_v1",
            replay_bank=bank,
            initial_shape_bank=bank,
            description=(
                "Midshape-frozen cable replaying the paired shape-source "
                "entry from t=0; initial configuration is the same "
                "mid-episode snapshot used by id_static_midshape_v1."
            ),
            tags=("rigid_replay", "initial_shape"),
        ))

    scenarios.extend([
        _scenario(
            "dev_shape_amplitude_low", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            description="Low-amplitude shape-only development scene.",
            tags=("amplitude_sweep",),
        ),
        _scenario(
            "dev_shape_amplitude_high", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.HIGH,
            description="High-amplitude shape-only development scene.",
            tags=("amplitude_sweep",),
        ),
        _scenario(
            "dev_shape_frequency_low", ScenarioSplit.DEV, MotionType.SHAPE,
            frequency=FactorLevel.LOW,
            description="Low-frequency shape-only development scene.",
            tags=("frequency_sweep",),
        ),
        _scenario(
            "dev_shape_frequency_high", ScenarioSplit.DEV, MotionType.SHAPE,
            frequency=FactorLevel.HIGH,
            description="High-frequency shape-only development scene.",
            tags=("frequency_sweep",),
        ),
        _scenario(
            "dev_shape_regular", ScenarioSplit.DEV, MotionType.SHAPE,
            regularity=MotionRegularity.REGULAR,
            description="Regular shape-only development scene.",
            tags=("regularity_sweep",),
        ),
        _scenario(
            "dev_shape_standing_wave", ScenarioSplit.DEV, MotionType.SHAPE,
            regularity=MotionRegularity.STANDING_WAVE,
            description=(
                "Single-mode standing-wave shape motion; strictly "
                "periodic with fixed nodes/antinodes and no net "
                "transport."
            ),
            tags=("regularity_sweep",),
        ),
        _scenario(
            "dev_shape_sine", ScenarioSplit.DEV, MotionType.SHAPE,
            regularity=MotionRegularity.SINE_SERVO,
            arm_motion_start_delay=1.5,
            description=(
                "Position-servoed standing sine wave; the cable geometry "
                "itself tracks an analytic sinusoidal curve oscillating "
                "with a strict 1.4 s period. The arm is released 1.5 s "
                "after episode start so the cable is already mid-swing."
            ),
            tags=("regularity_sweep",),
        ),
        _scenario(
            "dev_shape_traveling_wave", ScenarioSplit.DEV, MotionType.SHAPE,
            regularity=MotionRegularity.TRAVELING_WAVE,
            description=(
                "Single-mode traveling-wave shape motion; strictly "
                "periodic wave propagating along the material "
                "coordinate (produces net transport under friction)."
            ),
            tags=("regularity_sweep",),
        ),
    ])

    # ---- 可变形态操作对象与多对象 DEV 场景 ----
    # 生物对象由文献中的运动学模型驱动（carangiform/anguilliform/
    # serpenoid/peristaltic 行波模板 + PD 伺服）；多对象场景用车道
    # 进度伺服实现传送带/平行车道/交叉车道。
    scenarios.extend([
        _scenario(
            "dev_fish_swim", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="fish",
            gait_swim_speed=0.0,
            gait_frequency_scale=1.0,
            gait_amplitude_scale=1.4,
            description=(
                "Carangiform fish: posterior-dominant traveling wave "
                "with out-of-water tail flop, mostly in place."
            ),
            tags=("object_family", "gait"),
        ),
        _scenario(
            "dev_loach_wriggle", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="loach",
            description=(
                "Anguilliform loach: whole-body traveling wave, "
                "mostly in-place wriggle."
            ),
            tags=("object_family", "gait"),
        ),
        _scenario(
            "dev_snake_serpent", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="snake",
            gait_swim_speed=0.0,
            description=(
                "Serpenoid snake: Hirose tangent-angle wave, "
                "in-place serpentine motion."
            ),
            tags=("object_family", "gait"),
        ),
        _scenario(
            "dev_worm_crawl", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="worm",
            description="Peristaltic worm: axial contraction wave.",
            tags=("object_family", "gait"),
        ),
        # ---- 非生物可变形态对象 ----
        _scenario(
            "dev_spring_pulse", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="spring",
            gait_swim_speed=0.0,
            description=(
                "Slinky spring: axial compression pulse with visible "
                "coil rings."
            ),
            tags=("object_family", "gait", "non_biological"),
        ),
        _scenario(
            "dev_ribbon_wave", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="ribbon",
            gait_swim_speed=0.0,
            description=(
                "Gymnastics ribbon: light flat strip with large waving "
                "motion including vertical flick."
            ),
            tags=("object_family", "gait", "non_biological"),
        ),
        _scenario(
            "dev_hose_swing", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="hose",
            gait_swim_speed=0.0,
            description=(
                "Garden hose: heavy stiff tube with slow serpentine "
                "swing and brass nozzle."
            ),
            tags=("object_family", "gait", "non_biological"),
        ),
        _scenario(
            "dev_whip_lash", ScenarioSplit.DEV, MotionType.SHAPE,
            amplitude=FactorLevel.LOW,
            object_family="whip",
            gait_swim_speed=0.0,
            description=(
                "Tapered whip: amplitude grows toward the tip "
                "(crack-the-whip) with a stiff handle."
            ),
            tags=("object_family", "gait", "non_biological"),
        ),
        _scenario(
            "dev_multi_conveyor3", ScenarioSplit.DEV, MotionType.COMBINED,
            amplitude=FactorLevel.LOW,
            motion_profile_version="rigid_level1_single_pass_v2",
            n_objects=3, multi_object_layout="conveyor",
            object_families=("cable", "cable", "cable"),
            description=(
                "Three shape-deforming cables queued on one conveyor lane."
            ),
            tags=("multi_object", "conveyor"),
        ),
        _scenario(
            "dev_multi_conveyor3_rigid", ScenarioSplit.DEV, MotionType.RIGID,
            amplitude=FactorLevel.LOW,
            motion_profile_version="rigid_level1_single_pass_v2",
            n_objects=3, multi_object_layout="conveyor",
            object_families=("cable", "cable", "cable"),
            description=(
                "Three cables transported rigidly on a conveyor."
            ),
            tags=("multi_object", "conveyor"),
        ),
        _scenario(
            "dev_multi_crossing2", ScenarioSplit.DEV, MotionType.COMBINED,
            amplitude=FactorLevel.LOW,
            motion_profile_version="rigid_level1_single_pass_v2",
            n_objects=2, multi_object_layout="crossing",
            object_families=("cable", "cable"),
            crossing_angle_deg=90.0,
            description=(
                "Two cables on perpendicular lanes crossing at table center."
            ),
            tags=("multi_object", "crossing"),
        ),
        _scenario(
            "dev_multi_parallel3", ScenarioSplit.DEV, MotionType.COMBINED,
            amplitude=FactorLevel.LOW,
            motion_profile_version="rigid_level1_single_pass_v2",
            n_objects=3, multi_object_layout="parallel",
            object_families=("cable", "cable", "cable"),
            description=(
                "Three cables on parallel lanes moving together."
            ),
            tags=("multi_object", "parallel"),
        ),
        _scenario(
            "dev_multi_menagerie3", ScenarioSplit.DEV, MotionType.COMBINED,
            amplitude=FactorLevel.LOW,
            motion_profile_version="rigid_level1_single_pass_v2",
            n_objects=3, multi_object_layout="conveyor",
            object_families=("cable", "fish", "snake"),
            description=(
                "Conveyor carrying a cable, a struggling fish and a snake."
            ),
            tags=("multi_object", "conveyor", "object_family"),
        ),
        _scenario(
            "dev_multi_menagerie4", ScenarioSplit.DEV, MotionType.COMBINED,
            amplitude=FactorLevel.LOW,
            motion_profile_version="rigid_level1_single_pass_v2",
            n_objects=4, multi_object_layout="conveyor",
            object_families=("spring", "fish", "ribbon", "snake"),
            conveyor_spacing=0.55,
            description=(
                "Conveyor mixing biological and non-biological objects: "
                "spring, fish, ribbon, snake."
            ),
            tags=("multi_object", "conveyor", "object_family", "non_biological"),
        ),
    ])

    # OOD is intentionally L1-only for this experiment.  Each factor has a
    # low/high interval and is sampled independently for every episode.
    trajectory = "l1"
    profile = "rigid_level1_single_pass_v2"
    common = dict(
        split=ScenarioSplit.OOD,
        motion_type=MotionType.COMBINED,
        motion_profile_version=profile,
    )
    nominal_strength = AMPLITUDE_STRENGTHS[FactorLevel.NOMINAL]
    for level, scale_range in (
        ("high", OOD_HIGH_SCALE_RANGE),
        ("low", OOD_LOW_SCALE_RANGE),
    ):
        amplitude_range = tuple(nominal_strength * value for value in scale_range)
        scenarios.append(_scenario(
            f"ood_combined_{trajectory}_amplitude_{level}",
            amplitude=FactorLevel.HIGH if level == "high" else FactorLevel.LOW,
            disturbance_strength_range=amplitude_range,
            ood_factor="amplitude",
            ood_level=level,
            description=(
                f"L1 combined OOD shape-motion amplitude sampled at "
                f"{scale_range[0]:.1f}-{scale_range[1]:.1f}x nominal."
            ),
            tags=("amplitude_ood", "rigid_l1"),
            **common,
        ))
        scenarios.append(_scenario(
            f"ood_combined_{trajectory}_frequency_{level}",
            frequency=FactorLevel.HIGH if level == "high" else FactorLevel.LOW,
            frequency_scale_range=scale_range,
            ood_factor="frequency",
            ood_level=level,
            description=(
                f"L1 combined OOD frequency sampled at "
                f"{scale_range[0]:.1f}-{scale_range[1]:.1f}x nominal."
            ),
            tags=("frequency_ood", "rigid_l1"),
            **common,
        ))
        scenarios.append(_scenario(
            f"ood_combined_{trajectory}_length_{level}",
            cable_length_ood=True,
            cable_length_scale_range=scale_range,
            ood_factor="length",
            ood_level=level,
            description=(
                f"L1 combined OOD cable length sampled at "
                f"{scale_range[0]:.1f}-{scale_range[1]:.1f}x nominal."
            ),
            tags=("length_ood", "rigid_l1"),
            **common,
        ))
        scenarios.append(_scenario(
            f"ood_combined_{trajectory}_material_{level}",
            cable_material_profile=f"range_{level}",
            cable_material_ood=True,
            cable_material_scale_range=scale_range,
            ood_factor="material",
            ood_level=level,
            description=(
                f"L1 combined OOD material scales jointly sampled at "
                f"{scale_range[0]:.1f}-{scale_range[1]:.1f}x nominal."
            ),
            tags=("material_ood", "rigid_l1"),
            **common,
        ))
    # Separate placement family: explicit names, never selected by the
    # original PPO six-scene list. Keep original scene identities intact.
    by_name = {scenario.name: scenario for scenario in scenarios}
    complex_simple = replace(
        by_name["id_rigid_l1_nominal"],
        name="id_rigid_l1_midshape_v1",
        initial_shape_bank="replay_src_shape_nominal_v1",
        description=(
            "Complex initial snapshot shape with the same simple translation "
            "and rotation rules as id_rigid_l1_nominal; no shape-change driver."
        ),
        tags=by_name["id_rigid_l1_nominal"].tags + ("initial_shape",),
    )
    scenarios.append(complex_simple)
    by_name[complex_simple.name] = complex_simple
    # Keep the former seventh scene registered with its original identity.
    placements = list(zip(CABLE_X075_SOURCE_NAMES, CABLE_X075_SCENARIO_NAMES))
    placements.append(("id_rigid_replay_midshape_v1", CABLE_X075_REPLAY_SCENARIO_NAMES[-1]))
    for source_name, variant_name in placements:
        source = by_name[source_name]
        scenarios.append(replace(
            source,
            name=variant_name,
            split=ScenarioSplit.DEV,
            initial_cable_center_x=0.75,
            arm_motion_start_delay=(
                0.82 if variant_name in CABLE_X075_SCENARIO_NAMES else source.arm_motion_start_delay
            ),
            replay_use_snapshot_position=source_name == "id_rigid_replay_midshape_v1",
            description=(
                "Complex snapshot shape and placement paired with dev_static_midshape_v1_x075_v1; "
                "rigid motion replays the same source entry from t=0, with X placement basis 0.75 m."
                if source_name == "id_rigid_replay_midshape_v1"
                else f"{source_name} with initial X placement basis 0.75 m."
            ),
            tags=source.tags + ("cable_x075_v1", "placement_variant"),
        ))
    # Force playback is an explicit new family. Saved names in cable_x075_v1
    # continue to resolve to the original feedback / legacy replay definitions.
    by_name = {scenario.name: scenario for scenario in scenarios}
    for old_name, force_name in zip(CABLE_X075_SCENARIO_NAMES, CABLE_X075_FORCE_SCENARIO_NAMES):
        source = by_name[old_name]
        scenarios.append(replace(
            source,
            name=force_name,
            rigid_drive_version=(
                "force_tape_v1" if source.motion_profile_version == "rigid_level1_single_pass_v2"
                else source.rigid_drive_version
            ),
            replay_controller_version=(
                "force_tape_v5" if source.motion_profile_version == "rigid_replay_v1"
                else source.replay_controller_version
            ),
            description=f"{source.description} Explicit uninterrupted whole-motion force playback family.",
            tags=tuple(tag for tag in source.tags if tag != "cable_x075_v1") + ("cable_x075_force_v1",),
        ))
    for old_name, surface_name in zip(CABLE_X075_SCENARIO_NAMES, CABLE_X075_SURFACE_SCENARIO_NAMES):
        source = by_name[old_name]
        dynamic = source.motion_type in {MotionType.RIGID, MotionType.COMBINED}
        scenarios.append(replace(
            source, name=surface_name,
            rigid_drive_version="surface_velocity_v1" if dynamic else source.rigid_drive_version,
            replay_controller_version="continuous_ff_v2" if source.motion_profile_version == "rigid_replay_v1" else source.replay_controller_version,
            description=f"{source.description} Experimental continuous table-supported velocity feedback.",
            tags=tuple(tag for tag in source.tags if tag != "cable_x075_v1") + ("cable_x075_surface_v1",),
        ))
    by_name = {scenario.name: scenario for scenario in scenarios}
    for surface_name, new_name in zip(CABLE_X075_SURFACE_SCENARIO_NAMES, CABLE_X075_SECTOR_SPEED_SCENARIO_NAMES):
        source = by_name[surface_name]
        simple_rigid = source.motion_profile_version == 'rigid_level1_single_pass_v2'
        scenarios.append(replace(source, name=new_name,
            initial_placement_version='sector_fraction_v1' if source.motion_type is MotionType.STATIC else 'legacy_v1',
            rigid_motion_speed_range=SECTOR_SPEED_NOMINAL_RANGES[source.name] if simple_rigid else None,
            tags=source.tags + ('cable_x075_sector_speed_v1',),
            description=f'{source.description} Static sector placement and continuous whole-motion speed range.'))
    by_name = {scenario.name: scenario for scenario in scenarios}
    for old_name, new_name in zip(CABLE_X075_SECTOR_SPEED_SCENARIO_NAMES, CABLE_X075_SECTOR_SPEED_V2_SCENARIO_NAMES):
        source = by_name[old_name]
        static = source.motion_type is MotionType.STATIC
        scenarios.append(replace(source, name=new_name,
            initial_placement_version='sector_fraction_yaw_v2' if static else source.initial_placement_version,
            initial_placement_min_fraction=.3 if static else source.initial_placement_min_fraction,
            initial_placement_fallback_fraction=.3 if static else source.initial_placement_fallback_fraction,
            tags=source.tags + ('cable_x075_sector_speed_v2',),
            description=(f'{source.description} Static initial placement v2: strict30% coverage, uniform full-circle yaw.'
                if static else f'{source.description} Unchanged dynamic member of the static placement v2 family.')))
    by_name = {scenario.name: scenario for scenario in scenarios}
    source = by_name[CABLE_X075_SECTOR_SPEED_V2_SCENARIO_NAMES[1]]
    scenarios.append(replace(
        source, name=CABLE_X075_SECTOR_SPEED_V3_SCENARIO_NAMES[1],
        initial_placement_version='simple_rigid_yaw_v3',
        tags=source.tags + ('cable_x075_sector_speed_v3', 'initial_yaw'),
        description=f'{source.description} Same simple curve with seed-paired uniform initial yaw in [-180,180) degrees.',
    ))
    by_name = {scenario.name: scenario for scenario in scenarios}
    for source_name, name in zip(CABLE_X075_SECTOR_SPEED_V3_SCENARIO_NAMES,
                                 CABLE_X075_FIXED080_COLLISION_SCENARIO_NAMES):
        source = by_name[source_name]
        scenarios.append(replace(
            source, name=name, cable_length_scale=1.0,
            cable_length_scale_range=None, cable_discretization="spacing_020_v1",
            initial_shape_bank="replay_src_shape_fixed080_collision_v1" if source.initial_shape_bank else None,
            replay_bank="replay_src_shape_fixed080_collision_v1" if source.replay_bank else None,
            tags=source.tags + ("cable_x075_fixed080_collision_v1",),
            description="Fixed original 0.8m/40 segments; v3 motion and simple yaw; structural near-neighbor collision exclusions.",
        ))
    two_wave = ScenarioConfig(
        name="cable_two_wave_period2_v1",
        split=ScenarioSplit.DEV,
        motion_type=MotionType.SHAPE,
        regularity=MotionRegularity.TWO_WAVE_PERIOD2,
        initial_placement_version="sector_center_yaw_v1",
        initial_placement_min_fraction=.3,
        initial_placement_fallback_fraction=.3,
        arm_motion_start_delay=.82,
        description="Period-2, 100% internal bending drive with centered sector-B placement.",
    )
    scenarios.extend((two_wave, replace(
        two_wave,
        name="cable_two_wave_period2_combined_v1",
        motion_type=MotionType.COMBINED,
        motion_profile_version="rigid_level1_single_pass_v2",
        rigid_drive_version="surface_velocity_v1",
        rigid_motion_speed_range=SECTOR_SPEED_NOMINAL_RANGES["dev_combined_l1_nominal_x075_surface_v1"],
        initial_cable_center_x=.75,
        initial_placement_version="simple_rigid_yaw_v3",
        initial_placement_min_fraction=.5,
        initial_placement_fallback_fraction=.4,
        description="The period-2 internal bending drive with a left-side L1 start and table-supported translation and rotation.",
    )))
    by_name = {scene.name: scene for scene in scenarios}
    for (name, mode, label), source in zip(CABLE_MOTION_SCENES, CABLE_MOTION_SOURCE_NAMES, strict=True):
        overrides = dict(cable_discretization="spacing_020_v1",
                         cable_motion_version=CABLE_MOTION_VERSION, arm_motion_start_delay=.82)
        if mode in {"S2a", "S4"}:
            overrides.update(rigid_motion_start_time=0., rigid_motion_speed_range=CABLE_MOTION_L1_SPEED_RANGE)
        if mode == "S2b":
            overrides.update(
                motion_profile_version=BOUNDED_OU_PROFILE, rigid_motion_start_time=0.,
                initial_shape_bank=by_name[CABLE_MOTION_SOURCE_NAMES[0]].initial_shape_bank,
                initial_placement_version="sector_fraction_yaw_v2",
                initial_placement_min_fraction=.3, initial_placement_fallback_fraction=.3,
                replay_bank=None, replay_controller_version="legacy_pd_v1",
                replay_use_snapshot_position=False, rigid_drive_version="surface_velocity_v1",
            )
        elif mode == "S3a":
            overrides["regularity"] = MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z
        elif mode in {"S3b", "S4"}:
            overrides["regularity"] = MotionRegularity.TWO_WAVE_LOCAL_Z
        scenes_base = by_name[source]
        scenarios.append(replace(scenes_base, name=name, description=label,
                                 tags=scenes_base.tags + (CABLE_MOTION_FAMILY,), **overrides))
    # Keep the original random-bend scene addressable for saved runs.
    scenarios.append(replace(
        two_wave,
        name='cable_random_deformation_v1',
        description='纯形变 · 随机',
        regularity=MotionRegularity.RANDOM_BEND_LOCAL_Z,
        cable_discretization='spacing_020_v1',
        tags=two_wave.tags + (CABLE_MOTION_FAMILY,),
    ))
    return scenarios


DEFAULT_SCENARIO_NAME = "id_shape_nominal_current"
LEGACY_PPO_SIX_SOURCE_NAMES = (
    "id_static", "id_rigid_l1_nominal", "id_shape_nominal_current",
    "id_combined_l1_nominal", "id_static_midshape_v1", "id_rigid_replay_shape_nominal",
)
CABLE_X075_SOURCE_NAMES = LEGACY_PPO_SIX_SOURCE_NAMES + ("id_rigid_l1_midshape_v1",)
CABLE_X075_SCENARIO_NAMES = tuple(
    "dev_" + name.removeprefix("id_") + "_x075_v1"
    for name in CABLE_X075_SOURCE_NAMES
)
# Saved runs using the former seven-scene list must keep their own curriculum.
CABLE_X075_REPLAY_SCENARIO_NAMES = CABLE_X075_SCENARIO_NAMES[:6] + (
    "dev_rigid_replay_midshape_v1_x075_v1",
)
CABLE_X075_FORCE_SCENARIO_NAMES = tuple(
    name.removesuffix("_x075_v1") + "_x075_force_v1"
    for name in CABLE_X075_SCENARIO_NAMES
)
CABLE_X075_SURFACE_SCENARIO_NAMES = tuple(
    name.removesuffix("_x075_v1") + "_x075_surface_v1"
    for name in CABLE_X075_SCENARIO_NAMES
)
CABLE_X075_SECTOR_SPEED_SCENARIO_NAMES = tuple(
    name.removesuffix('_x075_surface_v1') + '_x075_sector_speed_v1'
    for name in CABLE_X075_SURFACE_SCENARIO_NAMES
)
CABLE_X075_SECTOR_SPEED_V2_SCENARIO_NAMES = tuple(
    name.removesuffix('_sector_speed_v1') + '_sector_speed_v2'
    for name in CABLE_X075_SECTOR_SPEED_SCENARIO_NAMES
)
# Reuse the six unchanged v2 identities; only simple-initial whole motion changes.
CABLE_X075_SECTOR_SPEED_V3_SCENARIO_NAMES = tuple(
    name.removesuffix('_sector_speed_v2') + '_sector_speed_v3' if index == 1 else name
    for index, name in enumerate(CABLE_X075_SECTOR_SPEED_V2_SCENARIO_NAMES)
)
# Two-seed ready-arm endpoint calibration, 0.82–3.42 s; actual COM targets 0.108–0.289 m/s.
SECTOR_SPEED_NOMINAL_RANGES = {
    'dev_rigid_l1_nominal_x075_surface_v1': (0.1453872818951525, 0.3281325717121518),
    'dev_rigid_l1_midshape_v1_x075_surface_v1': (0.15781214589501508, 0.3432631931877228),
    'dev_combined_l1_nominal_x075_surface_v1': (0.13409083703911281, 0.32252254139323017),
}
CABLE_X075_FIXED080_COLLISION_SCENARIO_NAMES = tuple(
    name.rsplit("_sector_speed_", 1)[0] + "_fixed080_collision_v1"
    for name in CABLE_X075_SECTOR_SPEED_V3_SCENARIO_NAMES
)
CABLE_X075_TWO_WAVE_PERIOD2_SCENARIO_NAMES = tuple(
    {
        'dev_shape_nominal_current_x075_fixed080_collision_v1': 'cable_two_wave_period2_v1',
        'dev_combined_l1_nominal_x075_fixed080_collision_v1': 'cable_two_wave_period2_combined_v1',
    }.get(name, name)
    for name in CABLE_X075_FIXED080_COLLISION_SCENARIO_NAMES
)
CABLE_MOTION_FAMILY = 'cable_motion_v1'
CABLE_MOTION_L1_SPEED_RANGE = (.19, .36)
CABLE_MOTION_EPISODE_SECONDS = 6.3
CABLE_MOTION_FAMILY_LABEL = '线缆运动场景族'
CABLE_MOTION_SCENES = (
    ('cable_static_v1', 'S1', '静态'),
    ('cable_directed_motion_v1', 'S2a', '整体运动 · 匀速直线'),
    ('cable_random_motion_v1', 'S2b', '整体运动 · 随机'),
    ('cable_periodic_deformation_v1', 'S3a', '纯形变 · 周期'),
    ('cable_two_wave_deformation_v1', 'S3b', '纯形变 · 双波'),
    ('cable_combined_motion_v1', 'S4', '整体运动＋形变'),
)
CABLE_MOTION_SOURCE_NAMES = (
    'dev_static_midshape_v1_x075_fixed080_collision_v1',
    'dev_rigid_l1_midshape_v1_x075_fixed080_collision_v1',
    'dev_rigid_replay_midshape_v1_x075_v1',
    'cable_two_wave_period2_v1',
    'cable_two_wave_period2_v1',
    'cable_two_wave_period2_combined_v1',
)
SCENARIO_FAMILIES = {
    CABLE_MOTION_FAMILY: tuple(name for name, _, _ in CABLE_MOTION_SCENES),
    "cable_x075_v1": CABLE_X075_SCENARIO_NAMES,
    "cable_x075_force_v1": CABLE_X075_FORCE_SCENARIO_NAMES,
    "cable_x075_surface_v1": CABLE_X075_SURFACE_SCENARIO_NAMES,
    "cable_x075_sector_speed_v1": CABLE_X075_SECTOR_SPEED_SCENARIO_NAMES,
    "cable_x075_sector_speed_v2": CABLE_X075_SECTOR_SPEED_V2_SCENARIO_NAMES,
    "cable_x075_sector_speed_v3": CABLE_X075_SECTOR_SPEED_V3_SCENARIO_NAMES,
    "cable_x075_fixed080_collision_v1": CABLE_X075_FIXED080_COLLISION_SCENARIO_NAMES,
    "cable_x075_two_wave_period2_v1": CABLE_X075_TWO_WAVE_PERIOD2_SCENARIO_NAMES,
}
# Daily entry points. Keep the complete historical map above for saved configs
# and existing tools; do not remove v2 members reused by the active v3 family.
ACTIVE_SCENARIO_FAMILIES = {
    name: scenes for name, scenes in SCENARIO_FAMILIES.items()
    if name in {CABLE_MOTION_FAMILY, 'cable_x075_v1', 'cable_x075_sector_speed_v3', 'cable_x075_fixed080_collision_v1', 'cable_x075_two_wave_period2_v1', 'cable_x075_length_half_one_v1'}
}
HISTORICAL_SCENARIO_FAMILIES = {
    name: scenes for name, scenes in SCENARIO_FAMILIES.items()
    if name not in ACTIVE_SCENARIO_FAMILIES
}
SCENARIO_REGISTRY = ScenarioRegistry(_registered_scenarios())
SCENARIOS = SCENARIO_REGISTRY
DEFAULT_SCENARIO = SCENARIO_REGISTRY[DEFAULT_SCENARIO_NAME]

CORE_SCENARIO_NAMES = (
    "id_static",
    "id_shape_nominal_current",
    "id_rigid_l1_nominal",
    "id_rigid_l2_nominal",
    "id_combined_l1_nominal",
    "id_combined_l2_nominal",
)
SCENARIO_SUITE_NAMES = tuple(suite.value for suite in ScenarioSuite)


def get_scenario(name: str) -> ScenarioConfig:
    """Look up a registered scenario by its stable human-readable name."""
    return SCENARIO_REGISTRY[name]


def list_scenarios(
    split: ScenarioSplit | str | None = None,
) -> tuple[ScenarioConfig, ...]:
    """List all scenarios, or only one deterministic protocol split."""
    return SCENARIO_REGISTRY.list(split)


def list_scenario_names(split: ScenarioSplit | str | None = None) -> tuple[str, ...]:
    return SCENARIO_REGISTRY.names(split)


def parse_scenario_suite(suite: ScenarioSuite | str) -> ScenarioSuite:
    """Parse a suite name; ``paper/all`` is accepted as a convenience alias."""
    if isinstance(suite, ScenarioSuite):
        return suite
    if not isinstance(suite, str):
        raise TypeError("scenario suite must be a string or ScenarioSuite")
    normalized = suite.strip().lower().replace("-", "_")
    if normalized == "paper/all":
        normalized = ScenarioSuite.PAPER.value
    try:
        return ScenarioSuite(normalized)
    except ValueError as error:
        raise ValueError(
            f"unknown scenario suite {suite!r}; choices: "
            + ", ".join(SCENARIO_SUITE_NAMES)
        ) from error


def list_suite_scenarios(
    suite: ScenarioSuite | str,
    registry: ScenarioRegistry = SCENARIO_REGISTRY,
) -> tuple[ScenarioConfig, ...]:
    """Return a deterministic named experiment suite.

    ``core``, ``motion_sweep`` and ``ood`` are disjoint. ``paper`` and ``all``
    both return the full registry now that L1/L2 are explicit ID factors.
    """
    selected = parse_scenario_suite(suite)
    core_names = set(CORE_SCENARIO_NAMES)
    if selected is ScenarioSuite.CORE:
        names = core_names
    elif selected is ScenarioSuite.MOTION_SWEEP:
        names = {
            scenario.name
            for scenario in registry.list()
            if scenario.split is not ScenarioSplit.OOD
            and scenario.name not in core_names
        }
    elif selected is ScenarioSuite.OOD:
        names = set(registry.names(ScenarioSplit.OOD))
    elif selected is ScenarioSuite.PAPER:
        names = set(registry)
    else:
        names = set(registry)
    missing = names - set(registry)
    if missing:
        raise ValueError(
            "scenario registry is missing suite members: " + ", ".join(sorted(missing))
        )
    return tuple(registry[name] for name in sorted(names))


def list_suite_names(
    suite: ScenarioSuite | str,
    registry: ScenarioRegistry = SCENARIO_REGISTRY,
) -> tuple[str, ...]:
    return tuple(scenario.name for scenario in list_suite_scenarios(suite, registry))


def validate_registry(registry: ScenarioRegistry = SCENARIO_REGISTRY) -> None:
    """Validate required factor and OOD coverage for the experiment protocol."""
    scenarios = registry.list()
    required_checks = {
        "motion types": ({item.motion_type for item in scenarios}, set(MotionType)),
        "amplitude levels": (
            {item.amplitude_level for item in scenarios if item.motion_type is not MotionType.STATIC},
            set(FactorLevel),
        ),
        "frequency levels": (
            {item.frequency_level for item in scenarios if item.motion_type is not MotionType.STATIC},
            set(FactorLevel),
        ),
        # Stochastic regularity was part of the previous OOD suite.  The
        # current protocol samples continuous amplitudes/frequencies instead;
        # regular and quasiperiodic remain the registered regularities.
        "regularities": (
            {item.regularity for item in scenarios},
            {MotionRegularity.REGULAR, MotionRegularity.QUASIPERIODIC},
        ),
        "splits": ({item.split for item in scenarios}, set(ScenarioSplit)),
    }
    for label, (actual, expected) in required_checks.items():
        missing = expected - actual
        if missing:
            raise ValueError(f"registry is missing {label}: {sorted(item.value for item in missing)}")
    if not any(item.cable_length_ood for item in scenarios):
        raise ValueError("registry has no explicit cable length OOD scenario")
    if not any(item.cable_material_ood for item in scenarios):
        raise ValueError("registry has no explicit cable material OOD scenario")
    if any(
        item.regularity is MotionRegularity.STOCHASTIC
        and item.split is not ScenarioSplit.OOD
        for item in scenarios
    ):
        raise ValueError("stochastic regularity must remain unseen outside OOD")

    default = registry[DEFAULT_SCENARIO_NAME]
    if default.motion_type is not MotionType.SHAPE:
        raise ValueError("default scenario must preserve the current shape motion")
    if not _is_close(default.disturbance_strength, 1.5):
        raise ValueError("default scenario must preserve disturbance_strength=1.5")

    core = set(list_suite_names(ScenarioSuite.CORE, registry))
    sweep = set(list_suite_names(ScenarioSuite.MOTION_SWEEP, registry))
    ood = set(list_suite_names(ScenarioSuite.OOD, registry))
    if core != set(CORE_SCENARIO_NAMES):
        raise ValueError("core suite does not match CORE_SCENARIO_NAMES")
    suites = (core, sweep, ood)
    if any(left & right for index, left in enumerate(suites) for right in suites[index + 1:]):
        raise ValueError("core, motion_sweep and OOD suites must be disjoint")
    if core | sweep | ood != set(registry):
        raise ValueError("named suites do not cover the complete registry")
    if set(list_suite_names(ScenarioSuite.PAPER, registry)) != core | sweep | ood:
        raise ValueError("paper suite must cover all formal scenarios")
    if set(list_suite_names(ScenarioSuite.ALL, registry)) != set(registry):
        raise ValueError("all suite must cover the complete registry")


def _self_test() -> None:
    validate_registry()
    encoded = json.dumps(DEFAULT_SCENARIO.asdict(), allow_nan=False, sort_keys=True)
    restored = ScenarioConfig.from_dict(json.loads(encoded))
    if restored != DEFAULT_SCENARIO:
        raise AssertionError("ScenarioConfig JSON round trip changed the config")
    if restored.scenario_hash != DEFAULT_SCENARIO.scenario_hash:
        raise AssertionError("scenario hash is not stable across JSON round trip")
    for split in ScenarioSplit:
        if not list_scenarios(split):
            raise AssertionError(f"empty scenario split: {split.value}")
    for suite in ScenarioSuite:
        if not list_suite_scenarios(suite):
            raise AssertionError(f"empty scenario suite: {suite.value}")


validate_registry()


__all__ = [
    "AMPLITUDE_STRENGTHS",
    "CORE_SCENARIO_NAMES",
    "CABLE_X075_SOURCE_NAMES",
    "CABLE_X075_SCENARIO_NAMES",
    "CABLE_X075_FORCE_SCENARIO_NAMES",
    "CABLE_X075_SURFACE_SCENARIO_NAMES",
    "CABLE_X075_REPLAY_SCENARIO_NAMES",
    "CABLE_X075_TWO_WAVE_PERIOD2_SCENARIO_NAMES",
    "CABLE_MOTION_FAMILY",
    "CABLE_MOTION_FAMILY_LABEL",
    "CABLE_MOTION_SCENES",
    "CABLE_MOTION_EPISODE_SECONDS",
    "CABLE_MOTION_L1_SPEED_RANGE",
    "LEGACY_PPO_SIX_SOURCE_NAMES",
    "SCENARIO_FAMILIES",
    "ACTIVE_SCENARIO_FAMILIES",
    "HISTORICAL_SCENARIO_FAMILIES",
    "DEFAULT_SCENARIO",
    "DEFAULT_SCENARIO_NAME",
    "FREQUENCY_SCALES",
    "FactorLevel",
    "MotionRegularity",
    "MotionType",
    "SCENARIOS",
    "SCENARIO_REGISTRY",
    "SCENARIO_SCHEMA_VERSION",
    "SCENARIO_SUITE_NAMES",
    "SHAPE_MOTION_SCALE",
    "OOD_HIGH_SCALE_RANGE",
    "OOD_LOW_SCALE_RANGE",
    "ScenarioConfig",
    "ScenarioRegistry",
    "ScenarioSplit",
    "ScenarioSuite",
    "get_scenario",
    "list_scenario_names",
    "list_scenarios",
    "list_suite_names",
    "list_suite_scenarios",
    "parse_scenario_suite",
    "validate_registry",
]


if __name__ == "__main__":
    _self_test()
    print(
        f"scenario_registry_ok total={len(SCENARIO_REGISTRY)} "
        + " ".join(
            f"{split.value}={len(list_scenarios(split))}"
            for split in ScenarioSplit
        )
        + f" default={DEFAULT_SCENARIO_NAME} id={DEFAULT_SCENARIO.scenario_id}",
        flush=True,
    )
