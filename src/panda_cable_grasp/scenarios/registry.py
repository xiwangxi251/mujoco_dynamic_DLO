"""Registry for the six validated cable motion scenarios."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from enum import Enum
import hashlib
import json
import math
import numpy as np
from typing import Any


CABLE_MOTION_VERSION = "converged_v1"
CABLE_MOTION_FAMILY = "cable_motion_v1"
CABLE_MOTION_FAMILY_LABEL = "线缆运动场景族"
CABLE_MOTION_EPISODE_SECONDS = 6.3
CABLE_MOTION_L1_SPEED_RANGE = (.19, .36)
RIGID_MOTION_START_TIME = .80
DIRECTED_PROFILE = "rigid_level1_single_pass_v2"
BOUNDED_OU_PROFILE = "bounded_ou_rigid_v1"
SHAPE_BANK_NAME = "replay_src_shape_fixed080_collision_v1"


class MotionType(str, Enum):
    STATIC = "static"
    RIGID = "rigid"
    SHAPE = "shape"
    COMBINED = "combined"


class MotionRegularity(str, Enum):
    NONE = "none"
    SINGLE_WAVE_ANGLE_LOCAL_Z = "internal_bend_single_wave_angle_local_z_v1"
    TWO_WAVE_LOCAL_Z = "internal_bend_two_wave_local_z_v1"

    @property
    def uses_internal_bend_torque(self) -> bool:
        return self != MotionRegularity.NONE


INTERNAL_BEND_REGULARITIES = frozenset({
    MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z, MotionRegularity.TWO_WAVE_LOCAL_Z,
})


class ScenarioSplit(str, Enum):
    ID = "id"
    OOD = "ood"


class ScenarioSuite(str, Enum):
    CORE = "core"
    OOD = "ood"
    PAPER = "paper"
    ALL = "all"


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    motion_type: MotionType
    split: ScenarioSplit = ScenarioSplit.ID
    regularity: MotionRegularity = MotionRegularity.NONE
    motion_profile_version: str = CABLE_MOTION_VERSION
    rigid_motion_speed_range: tuple[float, float] | None = None
    initial_shape_bank: str | None = None
    arm_motion_start_delay: float = .80
    cable_length_scale: float = 1.
    cable_stiffness_scale: float = 1.
    cable_damping_scale: float = 1.
    two_wave_torque_nm: float = .0187
    two_wave_frequencies_hz: tuple[float, float] = (.25, .375)
    length_scale_range: tuple[float, float] | None = None
    stiffness_scale_range: tuple[float, float] | None = None
    damping_scale_range: tuple[float, float] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        for name, enum in (("motion_type", MotionType), ("split", ScenarioSplit),
                           ("regularity", MotionRegularity)):
            object.__setattr__(self, name, enum(getattr(self, name)))
        for field in ("rigid_motion_speed_range", "length_scale_range", "stiffness_scale_range",
                      "damping_scale_range", "two_wave_frequencies_hz"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, tuple(value))
        self.validate()

    def validate(self) -> None:
        if self.motion_profile_version not in {CABLE_MOTION_VERSION, DIRECTED_PROFILE, BOUNDED_OU_PROFILE}:
            raise ValueError("Unknown cable motion profile")
        if self.uses_shape_motion != self.regularity.uses_internal_bend_torque:
            raise ValueError("Shape motion requires an internal bend drive")
        for field in ("cable_length_scale", "cable_stiffness_scale", "cable_damping_scale",
                      "two_wave_torque_nm"):
            value = getattr(self, field)
            if not math.isfinite(value) or value <= 0.:
                raise ValueError(f"{field} must be finite and positive")
        for field in ("length_scale_range", "stiffness_scale_range", "damping_scale_range"):
            bounds = getattr(self, field)
            if bounds is not None and (len(bounds) != 2 or
                    not all(math.isfinite(v) and v > 0 for v in bounds) or bounds[0] > bounds[1]):
                raise ValueError(f"{field} must be an ordered positive interval")
        if len(self.two_wave_frequencies_hz) != 2 or not all(
                math.isfinite(v) and v > 0 for v in self.two_wave_frequencies_hz):
            raise ValueError("two_wave_frequencies_hz requires two positive frequencies")
        if not math.isfinite(self.arm_motion_start_delay) or self.arm_motion_start_delay < 0.:
            raise ValueError("Arm motion start delay must be finite and non-negative")

    @property
    def requires_per_episode_model(self) -> bool:
        """Whether sampled physical parameters require recompilation."""
        return any(bounds is not None and bounds[0] != bounds[1] for bounds in (
            self.length_scale_range, self.stiffness_scale_range, self.damping_scale_range))

    @property
    def uses_rigid_motion(self) -> bool:
        return self.motion_type in {MotionType.RIGID, MotionType.COMBINED}

    @property
    def uses_shape_motion(self) -> bool:
        return self.motion_type in {MotionType.SHAPE, MotionType.COMBINED}

    @property
    def rigid_motion_start_time(self) -> float:
        return 0. if self.uses_rigid_motion else RIGID_MOTION_START_TIME

    @property
    def scenario_hash(self) -> str:
        return hashlib.sha256(self.canonical_json(include_identity=False).encode("utf-8")).hexdigest()

    @property
    def scenario_id(self) -> str:
        return f"{self.name}:{self.scenario_hash[:12]}"

    def asdict(self, *, include_identity: bool = True) -> dict[str, Any]:
        values = asdict(self)
        if include_identity:
            values.update(scenario_id=self.scenario_id, scenario_hash=self.scenario_hash)
        return values

    def canonical_json(self, *, include_identity: bool = True) -> str:
        return json.dumps(self.asdict(include_identity=include_identity), sort_keys=True, allow_nan=False)

    def to_env_overrides(self) -> dict[str, Any]:
        return {
            "motion_mode": self.motion_type.value,
            "motion_regularity": self.regularity,
            "motion_profile_version": self.motion_profile_version,
            "rigid_motion_speed_range": self.rigid_motion_speed_range,
            "rigid_motion_start_time": self.rigid_motion_start_time,
            "rigid_motion_nominal_speed": .25,
            "rigid_velocity_gain": 224. if self.rigid_motion_speed_range else 32.,
            "rigid_shape_stiffness": 2200.,
            "rigid_shape_damping": 90.,
            "rigid_shape_max_acceleration": 65.,
            "table_half_size": (1.20, 1.65),
            "initial_shape_bank": self.initial_shape_bank,
            "arm_motion_start_delay": self.arm_motion_start_delay,
            "cable_length_scale": self.cable_length_scale,
            "cable_stiffness_scale": self.cable_stiffness_scale,
            "cable_damping_scale": self.cable_damping_scale,
            "two_wave_torque_nm": self.two_wave_torque_nm,
            "two_wave_frequencies_hz": self.two_wave_frequencies_hz,
        }

    def sample_for_episode(self, seed: int) -> ScenarioConfig:
        """Reproduce the accepted calibration's per-episode parameter draws."""
        if self.split != ScenarioSplit.OOD or self.length_scale_range is None:
            return self
        rng = np.random.default_rng(int(seed) ^ 0x73A41)
        length = float(rng.uniform(*self.length_scale_range))
        stiffness = float(rng.uniform(*self.stiffness_scale_range))
        damping = (float(rng.uniform(*self.damping_scale_range))
                   if self.damping_scale_range is not None else 1.)
        return replace(self, cable_length_scale=length,
                       cable_stiffness_scale=stiffness, cable_damping_scale=damping)

    @classmethod
    def from_dict(cls, source: Mapping[str, Any]) -> ScenarioConfig:
        values = dict(source)
        identity = values.pop("scenario_id", None)
        digest = values.pop("scenario_hash", None)
        scenario = cls(**values)
        if identity not in {None, scenario.scenario_id} or digest not in {None, scenario.scenario_hash}:
            raise ValueError("Scenario identity does not match its configuration")
        return scenario


CABLE_MOTION_SCENES = (
    ("cable_static_v1", "S1", "静态"),
    ("cable_directed_motion_v1", "S2a", "整体运动 · 匀速直线"),
    ("cable_random_motion_v1", "S2b", "整体运动 · 随机"),
    ("cable_periodic_deformation_v1", "S3a", "纯形变 · 周期"),
    ("cable_two_wave_deformation_v1", "S3b", "纯形变 · 双波"),
    ("cable_combined_motion_v1", "S4", "整体运动＋形变"),
)
CORE_SCENARIO_NAMES = tuple(name for name, _, _ in CABLE_MOTION_SCENES)
SCENARIO_FAMILIES = {CABLE_MOTION_FAMILY: CORE_SCENARIO_NAMES}
ACTIVE_SCENARIO_FAMILIES = SCENARIO_FAMILIES
SCENARIO_SUITE_NAMES = tuple(suite.value for suite in ScenarioSuite)

_core_configs = (
    dict(motion_type=MotionType.STATIC, initial_shape_bank=SHAPE_BANK_NAME),
    dict(motion_type=MotionType.RIGID, motion_profile_version=DIRECTED_PROFILE,
         rigid_motion_speed_range=CABLE_MOTION_L1_SPEED_RANGE, initial_shape_bank=SHAPE_BANK_NAME),
    dict(motion_type=MotionType.RIGID, motion_profile_version=BOUNDED_OU_PROFILE,
         initial_shape_bank=SHAPE_BANK_NAME),
    dict(motion_type=MotionType.SHAPE, regularity=MotionRegularity.SINGLE_WAVE_ANGLE_LOCAL_Z),
    dict(motion_type=MotionType.SHAPE, regularity=MotionRegularity.TWO_WAVE_LOCAL_Z),
    dict(motion_type=MotionType.COMBINED, regularity=MotionRegularity.TWO_WAVE_LOCAL_Z,
         motion_profile_version=DIRECTED_PROFILE, rigid_motion_speed_range=CABLE_MOTION_L1_SPEED_RANGE),
)
SCENARIO_REGISTRY = {
    name: ScenarioConfig(name=name, description=label, **config)
    for (name, _, label), config in zip(CABLE_MOTION_SCENES, _core_configs, strict=True)
}
# Frozen S4 calibration, with speed scaling applied to the L1 interval.
_S4_OOD = {
    "ood_s4_length_low": ((.55, .85), (1., 1.), None, 1., .0187, (.25, .375)),
    "ood_s4_length_high": ((1.15, 1.50), (1., 1.), None, 1., .0187, (.25, .375)),
    "ood_s4_stiffness_low": ((1., 1.), (.20, .50), (.50, .50), 1., .015, (.25, .375)),
    "ood_s4_stiffness_high": ((1., 1.), (18., 25.), (1., 1.), 1., .0187, (.25, .375)),
    "ood_s4_speed_low": ((1., 1.), (1., 1.), None, .70, .0124, (.25, .375)),
    "ood_s4_speed_high": ((1., 1.), (1., 1.), None, 1.35, .025, (.35, .525)),
}
for _name, (_length, _stiffness, _damping, _speed, _torque, _frequencies) in _S4_OOD.items():
    SCENARIO_REGISTRY[_name] = replace(
        SCENARIO_REGISTRY["cable_combined_motion_v1"], name=_name,
        split=ScenarioSplit.OOD, length_scale_range=_length,
        stiffness_scale_range=_stiffness, damping_scale_range=_damping,
        rigid_motion_speed_range=tuple(value * _speed for value in CABLE_MOTION_L1_SPEED_RANGE),
        two_wave_torque_nm=_torque, two_wave_frequencies_hz=_frequencies,
    )
SCENARIOS = SCENARIO_REGISTRY
DEFAULT_SCENARIO_NAME = "cable_two_wave_deformation_v1"
DEFAULT_SCENARIO = SCENARIO_REGISTRY[DEFAULT_SCENARIO_NAME]


def get_scenario(name: str) -> ScenarioConfig:
    return SCENARIO_REGISTRY[name]


def list_scenarios(split: ScenarioSplit | str | None = None) -> tuple[ScenarioConfig, ...]:
    selected = None if split is None else ScenarioSplit(split)
    return tuple(s for s in SCENARIO_REGISTRY.values() if selected is None or s.split == selected)


def list_scenario_names(split: ScenarioSplit | str | None = None) -> tuple[str, ...]:
    return tuple(s.name for s in list_scenarios(split))


def list_suite_scenarios(suite: ScenarioSuite | str) -> tuple[ScenarioConfig, ...]:
    selected = ScenarioSuite(suite)
    if selected == ScenarioSuite.CORE:
        return list_scenarios(ScenarioSplit.ID)
    if selected == ScenarioSuite.OOD:
        return list_scenarios(ScenarioSplit.OOD)
    return list_scenarios()


def list_suite_names(suite: ScenarioSuite | str) -> tuple[str, ...]:
    return tuple(s.name for s in list_suite_scenarios(suite))
