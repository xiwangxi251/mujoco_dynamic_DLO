"""Shared construction of the 25 Hz benchmark environments."""

from pathlib import Path

from .control import DEFAULT_CONTROLLER_PROFILE
from .environment import EnvConfig
from ..scenarios.registry import CABLE_MOTION_EPISODE_SECONDS, ScenarioConfig


def build_env_config(
    scenario: ScenarioConfig | None = None,
    *,
    seed: int,
    robot: str = "nero",
    episode_seconds: float = CABLE_MOTION_EPISODE_SECONDS,
    record_cameras: bool = False,
    initial_shape_bank_dir: Path | str | None = None,
    initial_shape_seed_fallback: str = "resample",
    **overrides,
) -> EnvConfig:
    """Build the same physical scene for all strategies."""
    sampled = scenario.sample_for_episode(seed) if scenario is not None else None
    scene = {} if sampled is None else sampled.to_env_overrides() | {
        "scenario_name": scenario.name,
        "scenario_id": scenario.scenario_id,
        "scenario_split": scenario.split.value,
    }
    config = {
        "robot": robot,
        "seed": seed,
        "episode_seconds": episode_seconds,
        "arm_motion_start_delay": 0.80,
        "controller_profile": DEFAULT_CONTROLLER_PROFILE,
        "dynamicvla_cameras_enabled": record_cameras,
        "initial_shape_bank_dir": str(initial_shape_bank_dir) if initial_shape_bank_dir else None,
        "initial_shape_seed_fallback": initial_shape_seed_fallback,
    }
    result = EnvConfig(**(config | scene | overrides))
    if scenario is not None and scenario.split.value == "ood" and (
            result.cable_density_scale != 1. or result.cable_friction_scale != 1.):
        raise ValueError("Calibrated OOD scenarios require nominal density and friction")
    return result
