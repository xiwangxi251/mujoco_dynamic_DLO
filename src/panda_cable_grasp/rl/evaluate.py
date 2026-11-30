"""评估已训练PPO策略：支持批量headless统计和MuJoCo实时GUI。"""

from __future__ import annotations
from ..env.control_pipeline import env_pipeline_kwargs

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import inspect
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed

from ..env.environment import (
    PANDA_XML_PATH,
    ROBOT_SPECS,
    XML_PATH,
    resolve_menagerie_panda_dir,
)
from ..evaluation.failure_taxonomy import (
    TASK_OUTCOME_TYPES,
    break_causal_class,
    classify_task_outcome,
    confirmed_break_times,
    scene_fingerprint,
)
from ..evaluation.defaults import DEFAULT_EVALUATION_SEED
from ..env.recovery import RECOVERY_FIELDS, recovery_fields
from ..evaluation.control_recovery import RecoveryReportWriter, annotate_recovery, write_recovery_page
from ..scenarios.registry import list_scenario_names
from ..evaluation.protocol import episode_outcome
from ..paths import output_path
from .environment import (
    RLConfig,
    RLCableGraspEnv,
    action_interface_version,
    make_rl_env,
)
from .train import RL_L1_SCENARIOS


FAILURE_TYPES = (
    "success",
    "never_pinch",
    "pinch_not_secured",
    "active_open_after_secured",
    "physical_slip_after_secured",
    "open_during_contact_loss_after_secured",
    "secured_but_no_strict_success",
)

WORKSPACE_EPISODE_FIELDS = (
    "requested_seed", "workspace_reset_attempts", "workspace_reset_rejections",
    "workspace_prefix_seconds", "workspace_inside_fraction", "workspace_initial_goal_xyz",
    "workspace_start_protocol", "workspace_goal_ever_inside", "workspace_goal_first_entry_seconds",
    "first_grasp_correct", "first_grasp_index",
)

EPISODE_FIELDS = (
    "episode",
    *RECOVERY_FIELDS,
    "seed",
    "actual_episode_seed",
    *WORKSPACE_EPISODE_FIELDS,
    "scenario_name",
    "scenario_id",
    "scenario_split",
    "motion_profile_version",
    "cable_length_scale",
    "cable_stiffness_scale",
    "cable_damping_scale",
    "cable_density_scale",
    "cable_friction_scale",
    "two_wave_torque_nm",
    "two_wave_frequencies_hz",
    "rigid_motion_nominal_speed",
    "compiled_model",
    "scene_fingerprint",
    "success",
    "failure_type",
    "policy_internal_success",
    "policy_failure_type",
    "task_success",
    "task_failure_type",
    "terminated",
    "truncated",
    "episode_return",
    "steps",
    "sim_time_seconds",
    "wall_time_seconds",
    "initial_cable_dx_m",
    "initial_cable_dy_m",
    "disturbance_phase",
    "disturbance_spatial_phase",
    "target_body_id",
    "rl_grasped_body_id",
    "grasped_body_id",
    "ever_pinch",
    "ever_secured",
    "ever_bilateral_candidate",
    "ever_confirmed_grasp",
    "first_pinch_time_s",
    "alignment_score_at_first_pinch",
    "ever_aligned_pinch",
    "first_secured_time_s",
    "active_open_after_secured",
    "first_active_open_time_s",
    "first_active_open_command_time_s",
    "active_open_command_steps_after_secured",
    "active_open_break_count_after_secured",
    "physical_slip_after_secured",
    "first_physical_slip_time_s",
    "physical_slip_break_count_after_secured",
    "open_during_contact_loss_after_secured",
    "first_open_during_contact_loss_time_s",
    "open_during_contact_loss_break_count_after_secured",
    "last_grasp_break_reason",
    "last_grasp_break_causal_class",
    "active_open_after_confirmed_count",
    "physical_slip_after_confirmed_count",
    "open_during_contact_loss_after_confirmed_count",
    "first_active_open_after_confirmed_time_s",
    "first_physical_slip_after_confirmed_time_s",
    "first_open_during_contact_loss_after_confirmed_time_s",
    "ik_singularity_guard_count",
    "ik_singularity_target_clip_count",
    "ik_singularity_sigma_min_final",
    "ik_singularity_condition_final",
    "ik_joint_margin_ratio_final",
    "target_distance_final_m",
    "target_distance_min_m",
    "finger_aperture_final_m",
    "grasp_lift_delta_final_m",
    "grasp_body_height_final_m",
    "height_band_hold_final_s",
    "overheight_severity_final",
    "overheight_step_penalty_total",
    "grasp_lift_delta_peak_m",
    "pinch_session_lift_peak_m",
    "lift_attempt",
    "loaded_lift",
    "post_pinch_world_z_action_mean",
    "failed_unloaded_pinch_count",
    "unloaded_pinch_penalty_total",
    "strict_success_hold_final_s",
    "strict_success_hold_peak_s",
    "lifted_fraction_final",
    "lifted_fraction_peak",
    "max_z_final_m",
    "max_z_peak_m",
    "action_rms",
    "action_rate_rms",
    "action_saturation_fraction",
    "table_finger_collision_filter_count",
    "table_finger_collision_filter_alpha_final",
    "table_finger_actual_min_distance_m",
    "table_finger_predicted_min_distance_m",
    "policy_inference_mean_ms",
    "policy_inference_p95_ms",
    "goal_node_index", "goal_material_u", "goal_node_tolerance",
    "actual_grasp_node_index", "actual_grasp_node_indices", "first_grasp_node_indices",
    "target_grasp_scoring_version", "goal_node_error", "goal_match",
    "goal_success", "any_node_success", "wrong_target_grasp_count",
)
RL_INTERFACE_VERSION = "baseline_v4"


def checkpoint_interface_version(checkpoint: Path) -> str | None:
    checkpoint = Path(checkpoint).resolve()
    for directory in (checkpoint.parent, *checkpoint.parents):
        config_path = directory / "training_config.json"
        if not config_path.is_file():
            continue
        with config_path.open("r", encoding="utf-8") as source:
            return str(json.load(source).get("rl_interface_version", "")) or None
    return None


def checkpoint_action_mode(checkpoint: Path) -> str:
    """Read the action mode saved beside a checkpoint; old runs are task-space."""
    checkpoint = Path(checkpoint).resolve()
    for directory in (checkpoint.parent, *checkpoint.parents):
        config_path = directory / "training_config.json"
        if not config_path.is_file():
            continue
        with config_path.open("r", encoding="utf-8") as source:
            return str(json.load(source).get("action_mode", "task_space"))
    return "task_space"


def evaluation_rl_config(args) -> RLConfig:
    """Restore goal-task parameters from the checkpoint's own manifest."""
    from dataclasses import fields
    from .resume_config import restored_action_values, restored_ik_acceleration_values
    saved = {}
    checkpoint = Path(args.model).resolve()
    for directory in (checkpoint.parent, *checkpoint.parents):
        config_path = directory / "training_config.json"
        if config_path.is_file():
            saved = json.loads(config_path.read_text(encoding="utf-8")).get("rl_config", {})
            break
    allowed = {field.name for field in fields(RLConfig)}
    values = {key: value for key, value in saved.items() if key in allowed}
    snapshot = getattr(args, '_control_pipeline_snapshot', None)
    if snapshot:
        values = {**snapshot['rl'], **values}
    if getattr(args, '_control_pipeline_explicit', False):
        from ..env.control_pipeline import pipeline_defaults
        values.update(pipeline_defaults(args.control_pipeline)['rl'])
    values = restored_ik_acceleration_values(restored_action_values(values))
    override = getattr(args, 'ik_acceleration_constraints', None)
    if override is not None:
        values['ik_acceleration_constraints_enabled'] = override
    for name in ('ik_acceleration_constraint_mode', 'ik_acceleration_soft_weight'):
        if getattr(args, name, None) is not None:
            values[name] = getattr(args, name)
    if saved:
        return RLConfig(**values)
    if getattr(args, "target_node_index", None) is not None:
        raise ValueError("--target-node-index requires a target-node checkpoint")
    return RLConfig(singularity_avoidance_enabled=not args.disable_singularity_avoidance, **values)


def configure_target_evaluation(env, args, model=None):
    if env.goal is not None:
        env.goal.fixed_index = getattr(args, "target_node_index", None)
    saved = getattr(args, 'saved_evaluation_config', {})
    if model is not None:
        from .penalty_ramp import resolve_schedule, apply_progress
        schedule = resolve_schedule(model, env.rl_config, int(saved.get('workers', 1)), saved)
        apply_progress(env, model, schedule)
    if (env.goal is None and saved.get('ordinary_family_curriculum')
            and getattr(args, 'saved_stage_evaluation', False)):
        names = getattr(model, 'ordinary_evaluation_scenarios', None)
        if names is None:
            raise ValueError('Ordinary curriculum checkpoint lacks saved phase')
        difficulty = float(model.ordinary_evaluation_difficulty)
        env.set_training_scenarios(tuple(names))
        env.set_motion_difficulty(difficulty)
        args.resolved_evaluation_stage = dict(phase=int(model.ordinary_evaluation_phase),
                                             scenarios=names, motion_difficulty=difficulty,
                                             source='checkpoint')
    if env.goal is not None and env.rl_config.target_reward_profile != "session_target_e7_v1" and getattr(args, 'saved_stage_evaluation', False):
        if saved.get('workspace_curriculum'):
            from .target_defaults import saved_curriculum_stage
            from .workspace import workspace_stages
            stage, source = saved_curriculum_stage(args.model, saved, model)
            names = tuple(saved['training_scenario_names'])
            stages = saved.get('workspace_stages') or workspace_stages(names)
            if not 0 <= stage < len(stages):
                raise ValueError('Invalid saved curriculum stage')
            env.set_training_scenario_distribution(names, stages[stage][1])
            env.set_motion_difficulty(stages[stage][2])
            args.resolved_evaluation_stage = dict(stage=stage, source=source,
                weights=stages[stage][1], motion_difficulty=stages[stage][2])
        elif saved.get('eval_scenario_names'):
            env.set_training_scenario_distribution(tuple(saved['eval_scenario_names']),
                saved.get('eval_scenario_weights'))


def wrap_future_evaluation(env, args, model):
    from .future_geometry import FutureGeometryObservation, resolve_future_mode
    enabled = resolve_future_mode(getattr(args, 'future_geometry', None),
                                  getattr(args, 'saved_evaluation_config', {}), model)
    args.future_geometry = enabled
    if enabled:
        return FutureGeometryObservation(env)
    return env


def resolve_scenario_names(
    scenario: str | None,
    distribution: str,
) -> tuple[str, ...] | None:
    """Resolve the selected core scenarios."""

    if scenario is not None:
        return (scenario,)
    if distribution == "l1":
        return tuple(RL_L1_SCENARIOS)
    if distribution == "id":
        return tuple(list_scenario_names("id"))
    raise ValueError(f"unsupported test distribution: {distribution!r}")


def _finite_or_none(value: object) -> float | int | str | None:
    """Return a CSV/JSON-friendly scalar, leaving missing metrics blank."""
    if value is None:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return str(value)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, object]:
    resolved = path.expanduser().resolve()
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size if resolved.is_file() else None,
    }


def _distribution_version(distribution: str) -> str | None:
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def _git_metadata(project_root: Path) -> dict[str, object]:
    def git(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *arguments],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

    try:
        commit = git("rev-parse", "HEAD")
        status = git("status", "--porcelain")
    except OSError:
        return {"commit": None, "dirty": None}
    return {
        "commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _resolve_model_file(path: Path) -> Path:
    expanded = path.expanduser()
    if expanded.is_file():
        return expanded
    zip_candidate = Path(f"{expanded}.zip")
    return zip_candidate if zip_candidate.is_file() else expanded


def _json_arguments(args: argparse.Namespace) -> dict[str, object]:
    return {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _compiled_model_sha256(model: object) -> str:
    """Hash the fully compiled MuJoCo model without retaining a no-video artifact."""

    import mujoco

    with tempfile.TemporaryDirectory(prefix="cable_eval_model_") as directory:
        path = Path(directory) / "model.mjb"
        mujoco.mj_saveModel(model, str(path), None)
        digest = _sha256(path)
    if digest is None:
        raise RuntimeError("failed to hash compiled MuJoCo model")
    return digest


@dataclass
class EpisodeDiagnostics:
    """Accumulate method-independent outcome and action diagnostics for one episode."""

    ever_pinch: bool = False
    ever_secured: bool = False
    first_pinch_time: float | None = None
    alignment_score_at_first_pinch: float | None = None
    first_secured_time: float | None = None
    first_active_open_time: float | None = None
    first_active_open_command_time: float | None = None
    active_open_command_steps: int = 0
    active_open_break_count: int = 0
    first_physical_slip_time: float | None = None
    physical_slip_break_count: int = 0
    first_open_during_contact_loss_time: float | None = None
    open_during_contact_loss_break_count: int = 0
    last_grasp_break_reason: str | None = None
    last_grasp_break_causal_class: str | None = None
    min_target_distance: float = math.inf
    peak_grasp_lift_delta: float = 0.0
    peak_strict_success_hold: float = 0.0
    peak_lifted_fraction: float = 0.0
    peak_max_z: float = -math.inf
    action_square_sum: float = 0.0
    action_count: int = 0
    action_rate_square_sum: float = 0.0
    action_rate_count: int = 0
    saturated_action_elements: int = 0
    action_elements: int = 0
    previous_action: np.ndarray | None = None
    inference_seconds: list[float] = field(default_factory=list)
    ever_physical_slip_event: bool = False
    _last_break_key: tuple[float | None, str | None] | None = None

    def observe_info(
        self,
        info: dict,
        sim_time: float,
        env: RLCableGraspEnv,
    ) -> None:
        pinch_now = bool(info.get("pinch_confirmed", False))
        ever_pinch_now = pinch_now or bool(info.get("ever_pinched", False))
        if ever_pinch_now and not self.ever_pinch:
            self.first_pinch_time = sim_time
            self.alignment_score_at_first_pinch = _finite_or_none(
                info.get("alignment_score")
            )
        self.ever_pinch = self.ever_pinch or ever_pinch_now

        secured_now = bool(info.get("secured_grasp", False))
        ever_secured_now = secured_now or bool(info.get("ever_grasped", False))
        if ever_secured_now and not self.ever_secured:
            self.first_secured_time = sim_time
        self.ever_secured = self.ever_secured or ever_secured_now

        target_distance = _finite_or_none(info.get("target_distance"))
        if isinstance(target_distance, (int, float)):
            self.min_target_distance = min(self.min_target_distance, float(target_distance))
        self.peak_grasp_lift_delta = max(
            self.peak_grasp_lift_delta,
            float(_finite_or_none(info.get("grasp_lift_delta")) or 0.0),
        )
        self.peak_strict_success_hold = max(
            self.peak_strict_success_hold,
            float(_finite_or_none(info.get("strict_success_hold")) or 0.0),
        )
        self.peak_lifted_fraction = max(
            self.peak_lifted_fraction,
            float(_finite_or_none(info.get("lifted_fraction")) or 0.0),
        )
        max_z = _finite_or_none(info.get("max_z"))
        if isinstance(max_z, (int, float)):
            self.peak_max_z = max(self.peak_max_z, float(max_z))

        self.active_open_break_count = int(
            info.get("active_open_after_secured_count", self.active_open_break_count)
        )
        self.physical_slip_break_count = int(
            info.get(
                "physical_slip_after_secured_count",
                self.physical_slip_break_count,
            )
        )
        self.open_during_contact_loss_break_count = int(
            info.get(
                "open_during_contact_loss_after_secured_count",
                self.open_during_contact_loss_break_count,
            )
        )
        self.ever_physical_slip_event = bool(
            self.ever_physical_slip_event
            or info.get("physical_slip_after_secured_event", False)
        )

        event = getattr(env.base_env, "last_grasp_break", None)
        if event is None:
            return
        break_time = _finite_or_none(event.get("time"))
        reason_value = event.get("reason")
        reason = None if reason_value is None else str(reason_value)
        key = (
            float(break_time) if isinstance(break_time, (int, float)) else None,
            reason,
        )
        if key == self._last_break_key:
            return
        self._last_break_key = key
        self.last_grasp_break_reason = reason
        causal_class = break_causal_class(event)
        self.last_grasp_break_causal_class = causal_class
        session_event = bool(
            info.get("active_open_after_secured_event", False)
            or info.get("physical_slip_after_secured_event", False)
            or info.get("open_during_contact_loss_after_secured_event", False)
        )
        if not session_event:
            return
        event_time = key[0] if key[0] is not None else sim_time
        if causal_class == "active_open":
            if self.first_active_open_time is None:
                self.first_active_open_time = event_time
        elif causal_class == "physical_slip":
            if self.first_physical_slip_time is None:
                self.first_physical_slip_time = event_time
        elif causal_class == "open_during_contact_loss":
            if self.first_open_during_contact_loss_time is None:
                self.first_open_during_contact_loss_time = event_time

    def observe_action(
        self,
        action: np.ndarray,
        sim_time: float,
        inference_seconds: float,
    ) -> None:
        action = np.asarray(action, dtype=np.float64)
        self.action_square_sum += float(np.sum(np.square(action)))
        self.action_count += int(action.size)
        self.saturated_action_elements += int(np.count_nonzero(np.abs(action) >= 0.99))
        self.action_elements += int(action.size)
        if self.previous_action is not None:
            difference = action - self.previous_action
            self.action_rate_square_sum += float(np.sum(np.square(difference)))
            self.action_rate_count += int(difference.size)
        self.previous_action = action.copy()
        self.inference_seconds.append(float(inference_seconds))

        if self.ever_secured and float(action[4]) >= 0.5:
            self.active_open_command_steps += 1
            if self.first_active_open_command_time is None:
                self.first_active_open_command_time = sim_time

    @property
    def active_open_after_secured(self) -> bool:
        return self.first_active_open_time is not None

    @property
    def physical_slip_after_secured(self) -> bool:
        return self.first_physical_slip_time is not None

    @property
    def open_during_contact_loss_after_secured(self) -> bool:
        return self.first_open_during_contact_loss_time is not None


def classify_failure(success: bool, diagnostics: EpisodeDiagnostics) -> str:
    """Assign one mutually exclusive outcome using the earliest post-secured cause."""
    if success:
        return "success"
    if not diagnostics.ever_pinch:
        return "never_pinch"
    if not diagnostics.ever_secured:
        return "pinch_not_secured"

    candidates = {
        "active_open_after_secured": diagnostics.first_active_open_time,
        "physical_slip_after_secured": diagnostics.first_physical_slip_time,
        "open_during_contact_loss_after_secured": (
            diagnostics.first_open_during_contact_loss_time
        ),
    }
    observed = {name: time for name, time in candidates.items() if time is not None}
    if observed:
        return min(observed, key=lambda name: (float(observed[name]), name))
    if diagnostics.ever_secured:
        return "secured_but_no_strict_success"
    raise RuntimeError("inconsistent failure diagnostics")


def _manifest(
    args: argparse.Namespace,
    model: PPO,
    env: RLCableGraspEnv,
    output_dir: Path,
) -> dict[str, object]:
    project_root = Path(__file__).resolve().parents[1]
    rl_source = inspect.getsourcefile(type(env.unwrapped))
    base_source = inspect.getsourcefile(type(env.base_env))
    taxonomy_source = Path(__file__).resolve().parents[1] / "failure_taxonomy.py"
    action_seconds = float(
        env.model.opt.timestep * max(1, env.base_env.config.frame_skip)
    )
    return {
        "schema_version": 2,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(output_dir.resolve()),
        "command": [sys.executable, *sys.argv],
        "arguments": _json_arguments(args),
        "scenario_selection": {
            "scenario": args.scenario,
            "distribution": args.distribution,
            "registered_scenario_names": (
                list(args.scenario_names)
                if args.scenario_names is not None
                else None
            ),
        },
        "workspace_conditioning": (None if env._workspace is None else {
            "mask": env._workspace.manifest(),
            "start_protocol": env._workspace_start_protocol,
            "entry_seconds": (0. if env._workspace_start_protocol != "physical_entry_v1" else env._workspace_entry_seconds),
            "reset_attempts": env._workspace_reset_attempts,
            "evaluation_population": ("all requested episodes; goals sampled before motion, never-entered goals remain in denominator"
                if env._workspace_start_protocol != "physical_entry_v1"
                else "episodes with an eligible workspace goal; not an unconditional benchmark"),
        }),
        "episode_seed_rule": {
            "first_seed": args.seed,
            "count": args.episodes,
            "formula": "seed + episode_index (zero based)",
        },
        "evaluator_source": _file_record(Path(__file__)),
        "failure_taxonomy_source": _file_record(taxonomy_source),
        "checkpoint": _file_record(args.model),
        "environment": {
            "evaluation_protocol": (args.evaluation_protocol if getattr(args, 'saved_stage_evaluation', False)
                                    else 'custom' if getattr(args, 'evaluation_protocol', None) == 'saved-stage' else 'six-scenes'),
            "evaluation_stage": getattr(args, 'resolved_evaluation_stage', None),
            "penalty_ramp": getattr(env, '_penalty_ramp_progress', None),
            "public_success_version": env.base_env.config.public_success_version,
            "public_success_criteria": (
                "target cable highest node z > 0.14 m and at least 18% of its nodes z > 0.055 m continuously for success_hold_seconds; no grasp, contact, aperture, or TCP-distance gate"
                if env.base_env.config.public_success_version == "cable_lift_height_fraction_v1"
                else "confirmed physical grasp and existing lift/distance qualification held continuously"
            ),
            "grasp_aperture_qualification_enabled": False,
            "target_termination_version": "public_success_or_original_timeout_v1",
            "rl_interface_version": action_interface_version(args.action_mode, env.rl_config),
            "observation_interface_version": ('state99_future3s_1419_v1' if getattr(args, 'future_geometry', False)
                                               else "target_node_state_v1" if env.goal else "baseline_state_v1"),
            "future_geometry": (getattr(model, 'future_geometry_protocol', None)
                                or getattr(args, 'saved_evaluation_config', {}).get('future_geometry')),
            "task_definition": (
                "continuous physical lift/hold AND requested material node tolerance"
                if env.goal else "any-node physical lift/hold"
            ),
            "action_mode": args.action_mode,
            "robot": env.base_env.robot,
            "robot_execution_layout": env.base_env.robot_execution_layout(),
            "source_xml": _file_record(XML_PATH),
            "panda_xml": _file_record(PANDA_XML_PATH),
            "robot_xml": _file_record(env.base_env.robot_spec.xml_path),
            "menagerie_panda_assets": (
                str(resolve_menagerie_panda_dir())
                if env.base_env.robot == "panda" else None
            ),
            "compiled_model_sha256": _compiled_model_sha256(env.model),
            "base_environment_source": (
                _file_record(Path(base_source)) if base_source else None
            ),
            "rl_environment_source": _file_record(Path(rl_source)) if rl_source else None,
            "observation_wrapper_source": (_file_record(Path(inspect.getsourcefile(type(env))))
                                            if getattr(args, 'future_geometry', False) else None),
            "env_config": asdict(env.base_env.config),
            "rl_config": asdict(env.rl_config),
            "action_seconds": action_seconds,
            "observation_names": list(env.OBSERVATION_NAMES),
            "action_names": list(env.ACTION_NAMES),
            "observation_space": str(env.observation_space),
            "action_space": str(env.action_space),
        },
        "policy": {
            "algorithm": type(model).__name__,
            "policy_class": type(model.policy).__name__,
            "deterministic": not args.stochastic,
            "saved_num_timesteps": int(model.num_timesteps),
            "sampling_seed": args.seed,
        },
        "recording": {
            "enabled": not args.no_video,
            "fps": args.video_fps if not args.no_video else None,
            "width": (
                env.base_env.config.dynamicvla_camera_width
                if not args.no_video else None
            ),
            "height": (
                env.base_env.config.dynamicvla_camera_height
                if not args.no_video else None
            ),
            "camera_rig": "dynamicvla_opposite_and_wrist",
            "opst_camera": {
                "name": env.base_env.config.dynamicvla_opst_camera_name,
                "pos_in_base": env.base_env.config.dynamicvla_opst_camera_pos,
                "quat_wxyz_in_base": (
                    env.base_env.config.dynamicvla_opst_camera_quat
                ),
                "fovy": env.base_env.config.dynamicvla_camera_fovy,
            },
            "wrist_camera": {
                "name": env.base_env.config.dynamicvla_wrist_camera_name,
                "pos_in_hand": env.base_env.config.dynamicvla_wrist_camera_pos,
                "quat_wxyz_in_hand": (
                    env.base_env.config.dynamicvla_wrist_camera_quat
                ),
                "fovy": env.base_env.config.dynamicvla_camera_fovy,
            },
        },
        "policy_outcome_types": list(FAILURE_TYPES),
        "task_outcome_types": list(TASK_OUTCOME_TYPES),
        "versions": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": _distribution_version("numpy"),
            "stable_baselines3": _distribution_version("stable-baselines3"),
            "gymnasium": _distribution_version("gymnasium"),
            "mujoco": _distribution_version("mujoco"),
            "torch": _distribution_version("torch"),
            "opencv_python": _distribution_version("opencv-python"),
        },
        "control_pipeline_config": env.unwrapped.execution_configuration()["control_pipeline_config"],
        "git": _git_metadata(project_root),
    }


def print_episode(episode: int, episode_return: float, steps: int, info: dict) -> None:
    print(
        f"episode={episode} success={bool(info['success'])} return={episode_return:.3f} "
        f"steps={steps} sim_time={steps * 0.02:.3f}s "
        f"target_distance={info['target_distance']:.3f}m "
        f"grasped_body={info['grasped_body_id']} "
        f"pinch={info['pinch_confirmed']} secured={info['secured_grasp']} "
        f"ever_secured={info['ever_grasped']} "
        f"aperture={1000.0 * info['finger_aperture']:.1f}mm "
        f"lift_delta={1000.0 * info['grasp_lift_delta']:.1f}mm "
        f"grasp_height={info.get('grasp_body_height_above_table', 0.0):.3f}m "
        f"strict_hold={info['strict_success_hold']:.2f}s "
        f"lifted_fraction={info['lifted_fraction']:.2f} max_z={info['max_z']:.3f}m "
        f"sing_guard={info.get('ik_singularity_guard_count', 0)} "
        f"sing_clip={info.get('ik_singularity_target_clip_count', 0)} "
        f"table_finger_filter={info.get('table_finger_collision_filter_count', 0)}",
        flush=True,
    )


def _episode_row(
    *,
    episode: int,
    episode_seed: int,
    success: bool,
    failure_type: str,
    policy_internal_success: bool,
    policy_failure_type: str,
    task_success: bool,
    task_failure_type: str,
    terminated: bool,
    truncated: bool,
    episode_return: float,
    steps: int,
    sim_time: float,
    wall_time: float,
    initial_info: dict,
    final_info: dict,
    diagnostics: EpisodeDiagnostics,
    break_events: list[dict],
) -> dict[str, object]:
    actual_episode_seed = initial_info.get("episode_seed")
    conditioned_seed = ("workspace_mask" in initial_info
                        and initial_info.get("requested_seed") == episode_seed
                        and initial_info.get("actual_seed") == actual_episode_seed)
    if actual_episode_seed != episode_seed and not conditioned_seed:
        raise RuntimeError(
            "episode seed mismatch: "
            f"requested={episode_seed}, actual={actual_episode_seed}"
        )
    inference_ms = 1000.0 * np.asarray(diagnostics.inference_seconds, dtype=np.float64)
    action_rms = (
        math.sqrt(diagnostics.action_square_sum / diagnostics.action_count)
        if diagnostics.action_count
        else None
    )
    action_rate_rms = (
        math.sqrt(
            diagnostics.action_rate_square_sum / diagnostics.action_rate_count
        )
        if diagnostics.action_rate_count
        else None
    )
    confirmed_times = confirmed_break_times(break_events)
    return {
        "episode": episode,
        **recovery_fields(final_info),
        "seed": episode_seed,
        "actual_episode_seed": actual_episode_seed,
        **{key: final_info.get(key) for key in WORKSPACE_EPISODE_FIELDS},
        "scenario_name": initial_info.get("scenario_name"),
        "scenario_id": initial_info.get("scenario_id"),
        "scenario_split": initial_info.get("scenario_split"),
        "motion_profile_version": initial_info.get("motion_profile_version"),
        **{key: initial_info.get(key) for key in (
            "cable_length_scale", "cable_stiffness_scale", "cable_damping_scale",
            "cable_density_scale", "cable_friction_scale", "two_wave_torque_nm",
            "two_wave_frequencies_hz", "rigid_motion_nominal_speed")},
        "scene_fingerprint": scene_fingerprint(initial_info),
        "success": success,
        "failure_type": failure_type,
        "policy_internal_success": policy_internal_success,
        "policy_failure_type": policy_failure_type,
        "task_success": task_success,
        **{key: final_info.get(key) for key in (
            "goal_node_index", "goal_material_u", "goal_node_tolerance",
            "actual_grasp_node_index", "actual_grasp_node_indices", "first_grasp_node_indices",
            "target_grasp_scoring_version", "goal_node_error", "goal_match",
            "goal_success", "any_node_success", "wrong_target_grasp_count",
        )},
        "task_failure_type": task_failure_type,
        "terminated": terminated,
        "truncated": truncated,
        "episode_return": float(episode_return),
        "steps": steps,
        "sim_time_seconds": sim_time,
        "wall_time_seconds": wall_time,
        "initial_cable_dx_m": _finite_or_none(initial_info.get("initial_cable_dx")),
        "initial_cable_dy_m": _finite_or_none(initial_info.get("initial_cable_dy")),
        "disturbance_phase": _finite_or_none(initial_info.get("disturbance_phase")),
        "disturbance_spatial_phase": _finite_or_none(
            initial_info.get("disturbance_spatial_phase")
        ),
        "target_body_id": _finite_or_none(initial_info.get("target_body_id")),
        "rl_grasped_body_id": _finite_or_none(final_info.get("rl_grasped_body_id")),
        "grasped_body_id": _finite_or_none(final_info.get("grasped_body_id")),
        "ever_pinch": diagnostics.ever_pinch,
        "ever_secured": diagnostics.ever_secured,
        "ever_bilateral_candidate": bool(
            final_info.get("ever_bilateral_candidate", False)
        ),
        "ever_confirmed_grasp": bool(
            final_info.get("ever_confirmed_grasp", False)
        ),
        "first_pinch_time_s": diagnostics.first_pinch_time,
        "alignment_score_at_first_pinch": (
            diagnostics.alignment_score_at_first_pinch
        ),
        "ever_aligned_pinch": bool(
            final_info.get("ever_aligned_pinch", False)
        ),
        "first_secured_time_s": diagnostics.first_secured_time,
        "active_open_after_secured": diagnostics.active_open_after_secured,
        "first_active_open_time_s": diagnostics.first_active_open_time,
        "first_active_open_command_time_s": (
            diagnostics.first_active_open_command_time
        ),
        "active_open_command_steps_after_secured": diagnostics.active_open_command_steps,
        "active_open_break_count_after_secured": diagnostics.active_open_break_count,
        "physical_slip_after_secured": diagnostics.physical_slip_after_secured,
        "first_physical_slip_time_s": diagnostics.first_physical_slip_time,
        "physical_slip_break_count_after_secured": diagnostics.physical_slip_break_count,
        "open_during_contact_loss_after_secured": (
            diagnostics.open_during_contact_loss_after_secured
        ),
        "first_open_during_contact_loss_time_s": (
            diagnostics.first_open_during_contact_loss_time
        ),
        "open_during_contact_loss_break_count_after_secured": (
            diagnostics.open_during_contact_loss_break_count
        ),
        "last_grasp_break_reason": diagnostics.last_grasp_break_reason,
        "last_grasp_break_causal_class": diagnostics.last_grasp_break_causal_class,
        "active_open_after_confirmed_count": int(
            final_info.get("active_open_after_confirmed_count", 0)
        ),
        "physical_slip_after_confirmed_count": int(
            final_info.get("physical_slip_after_confirmed_count", 0)
        ),
        "open_during_contact_loss_after_confirmed_count": int(
            final_info.get("open_during_contact_loss_after_confirmed_count", 0)
        ),
        "first_active_open_after_confirmed_time_s": confirmed_times.get(
            "active_open"
        ),
        "first_physical_slip_after_confirmed_time_s": confirmed_times.get(
            "physical_slip"
        ),
        "first_open_during_contact_loss_after_confirmed_time_s": (
            confirmed_times.get("open_during_contact_loss")
        ),
        "ik_singularity_guard_count": int(
            final_info.get("ik_singularity_guard_count", 0)
        ),
        "ik_singularity_target_clip_count": int(
            final_info.get("ik_singularity_target_clip_count", 0)
        ),
        "ik_singularity_sigma_min_final": _finite_or_none(
            final_info.get("ik_singularity_sigma_min")
        ),
        "ik_singularity_condition_final": _finite_or_none(
            final_info.get("ik_singularity_condition")
        ),
        "ik_joint_margin_ratio_final": _finite_or_none(
            final_info.get("ik_joint_margin_ratio")
        ),
        "target_distance_final_m": _finite_or_none(final_info.get("target_distance")),
        "target_distance_min_m": _finite_or_none(diagnostics.min_target_distance),
        "finger_aperture_final_m": _finite_or_none(final_info.get("finger_aperture")),
        "grasp_lift_delta_final_m": _finite_or_none(
            final_info.get("grasp_lift_delta")
        ),
        "grasp_body_height_final_m": _finite_or_none(
            final_info.get("grasp_body_height_above_table")
        ),
        "height_band_hold_final_s": _finite_or_none(
            final_info.get("height_band_hold")
        ),
        "overheight_severity_final": _finite_or_none(
            final_info.get("overheight_severity")
        ),
        "overheight_step_penalty_total": _finite_or_none(
            final_info.get("overheight_step_penalty_total")
        ),
        "grasp_lift_delta_peak_m": diagnostics.peak_grasp_lift_delta,
        "pinch_session_lift_peak_m": _finite_or_none(
            final_info.get("pinch_session_lift_peak")
        ),
        "lift_attempt": bool(final_info.get("lift_attempt", False)),
        "loaded_lift": bool(final_info.get("loaded_lift", False)),
        "post_pinch_world_z_action_mean": _finite_or_none(
            final_info.get("post_pinch_world_z_action_mean")
        ),
        "failed_unloaded_pinch_count": int(
            final_info.get("failed_unloaded_pinch_count", 0)
        ),
        "unloaded_pinch_penalty_total": _finite_or_none(
            final_info.get("unloaded_pinch_penalty_total")
        ),
        "strict_success_hold_final_s": _finite_or_none(
            final_info.get("strict_success_hold")
        ),
        "strict_success_hold_peak_s": diagnostics.peak_strict_success_hold,
        "lifted_fraction_final": _finite_or_none(final_info.get("lifted_fraction")),
        "lifted_fraction_peak": diagnostics.peak_lifted_fraction,
        "max_z_final_m": _finite_or_none(final_info.get("max_z")),
        "max_z_peak_m": _finite_or_none(diagnostics.peak_max_z),
        "action_rms": action_rms,
        "action_rate_rms": action_rate_rms,
        "action_saturation_fraction": (
            diagnostics.saturated_action_elements / diagnostics.action_elements
            if diagnostics.action_elements
            else None
        ),
        "table_finger_collision_filter_count": int(
            final_info.get("table_finger_collision_filter_count", 0)
        ),
        "table_finger_collision_filter_alpha_final": _finite_or_none(
            final_info.get("table_finger_collision_filter_alpha")
        ),
        "table_finger_actual_min_distance_m": _finite_or_none(
            final_info.get("table_finger_actual_min_distance")
        ),
        "table_finger_predicted_min_distance_m": _finite_or_none(
            final_info.get("table_finger_predicted_min_distance")
        ),
        "policy_inference_mean_ms": (
            float(np.mean(inference_ms)) if inference_ms.size else None
        ),
        "policy_inference_p95_ms": (
            float(np.percentile(inference_ms, 95.0)) if inference_ms.size else None
        ),
    }


def run_headless(args: argparse.Namespace, model: PPO) -> None:
    outcomes = Counter({outcome: 0 for outcome in FAILURE_TYPES})
    task_outcomes = Counter({outcome: 0 for outcome in TASK_OUTCOME_TYPES})
    returns: list[float] = []
    lengths: list[int] = []
    success_mismatches = 0
    episodes_with_physical_slip = 0
    successful_episodes_with_physical_slip = 0
    task_success_without_confirmed_grasp = 0
    from ..env.factory import build_env_config
    from ..scenarios.registry import get_scenario
    variable_scenarios = [get_scenario(name) for name in args.scenario_names
                          if get_scenario(name).requires_per_episode_model]

    def make_episode_env(seed, scenario=None):
        env = make_rl_env(
            action_mode=args.action_mode,
            robot=getattr(args, "robot", "panda"),
            seed=seed,
            episode_seconds=args.episode_seconds,
            scenario_names=args.scenario_names if scenario is None else None,
            env_config=(None if scenario is None else build_env_config(
                scenario, seed=seed, robot=getattr(args, "robot", "panda"),
                episode_seconds=args.episode_seconds, record_cameras=True,
                initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None))),
            dynamicvla_cameras_enabled=True,
            frame_skip=getattr(args, "frame_skip", None),
            rl_config=evaluation_rl_config(args),
            controller_profile=getattr(args, "controller_profile", "enhanced7_continuous_v1"),
            **env_pipeline_kwargs(args),
            table_execution_guard_enabled=getattr(args, "table_execution_guard", False),
            table_finger_collision_filter_enabled=not args.disable_table_finger_collision_filter,
            target_workspace=getattr(args, "target_workspace", None),
            workspace_mask_key=getattr(args, "workspace_mask_key", "interior"),
            workspace_entry_seconds=getattr(args, "workspace_entry_seconds", 8.),
            workspace_start_protocol=getattr(args, "workspace_start_protocol", "policy_from_initial_v2"),
            workspace_reset_attempts=getattr(args, "workspace_reset_attempts", 50),
            workspace_reset_seed_pool=getattr(args, 'workspace_reset_seed_pool', None),
            initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None),
            initial_shape_seed_fallback=getattr(args, "initial_shape_seed_fallback", "resample"),
        )
        configure_target_evaluation(env, args, model)
        if hasattr(model.observation_space, "spaces"):
            from .pointcloud import DLOPointCloudObservation, PointCloudObservationConfig
            saved = getattr(args, "saved_evaluation_config", {})
            settings = saved.get("pointcloud") or {}
            env = DLOPointCloudObservation(env, PointCloudObservationConfig(**settings))
        return wrap_future_evaluation(env, args, model)

    first_scenario = get_scenario(args.scenario_names[args.seed % len(args.scenario_names)]) if variable_scenarios else None
    env = make_episode_env(args.seed, first_scenario)


    run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_seed{args.seed}"
    output_dir = args.video_dir / run_name
    suffix = 1
    while output_dir.exists():
        output_dir = args.video_dir / f"{run_name}_{suffix:02d}"
        suffix += 1
    output_dir.mkdir(parents=True)
    csv_path = output_dir / "episodes.csv"
    manifest_path = output_dir / "run_manifest.json"
    manifest = _manifest(args, model, env, output_dir)
    _write_json(manifest_path, manifest)

    state_spec = None
    state_size = None
    mjb_path: Path | None = None
    completed_episodes = 0
    recovery_report = RecoveryReportWriter(output_dir)
    recovery_recordings = []
    print(
        f"headless_{'results' if args.no_video else 'recordings'}={output_dir.resolve()}",
        flush=True,
    )

    try:
        if not args.no_video:
            import cv2
            import mujoco

            mjb_path = output_dir / "model.mjb"
            mujoco.mj_saveModel(env.model, str(mjb_path), None)
            state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
            state_size = mujoco.mj_stateSize(env.model, state_spec)
        with csv_path.open("w", encoding="utf-8", newline="") as csv_stream:
            csv_writer = csv.DictWriter(csv_stream, fieldnames=EPISODE_FIELDS)
            csv_writer.writeheader()
            csv_stream.flush()

            for episode in range(1, args.episodes + 1):
                episode_seed = args.seed + episode - 1
                if variable_scenarios and episode > 1:
                    env.close()
                    scenario = get_scenario(args.scenario_names[episode_seed % len(args.scenario_names)])
                    env = make_episode_env(episode_seed, scenario)
                    if not args.no_video:
                        mjb_path = output_dir / f"episode_{episode:03d}_model.mjb"
                        mujoco.mj_saveModel(env.model, str(mjb_path), None)
                        state_size = mujoco.mj_stateSize(env.model, state_spec)
                observation, info = env.reset(seed=episode_seed)
                initial_info = dict(info)
                diagnostics = EpisodeDiagnostics()
                diagnostics.observe_info(info, float(env.data.time), env)
                episode_return = 0.0
                steps = 0
                episode_wall_start = time.perf_counter()
                terminated = False
                truncated = False

                opst_video_path = output_dir / f"episode_{episode:03d}_opst.mp4"
                wrist_video_path = output_dir / f"episode_{episode:03d}_wrist.mp4"
                states_path = output_dir / f"episode_{episode:03d}_states.npz"
                recorded_states: list[np.ndarray] = []
                frame_times: list[float] = []
                recorded_actions: list[np.ndarray] = []
                recorded_rewards: list[float] = []
                action_times: list[float] = []
                next_frame_time = 0.0
                opst_writer = None
                wrist_writer = None

                if not args.no_video:
                    video_size = (
                        env.base_env.config.dynamicvla_camera_width,
                        env.base_env.config.dynamicvla_camera_height,
                    )
                    opst_writer = cv2.VideoWriter(
                        str(opst_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        args.video_fps, video_size,
                    )
                    wrist_writer = cv2.VideoWriter(
                        str(wrist_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                        args.video_fps, video_size,
                    )
                    if not opst_writer.isOpened() or not wrist_writer.isOpened():
                        opst_writer.release()
                        wrist_writer.release()
                        raise RuntimeError(
                            "无法创建 DynamicVLA opposite/wrist 视频文件"
                        )

                def write_frame() -> None:
                    if args.no_video:
                        return
                    assert state_size is not None
                    assert state_spec is not None
                    assert opst_writer is not None
                    assert wrist_writer is not None
                    state = np.empty(state_size, dtype=np.float64)
                    mujoco.mj_getState(env.model, env.data, state, state_spec)
                    recorded_states.append(state)
                    frame_times.append(float(env.data.time))
                    frames = {name: annotate_recovery(frame, info, float(env.data.time))
                              for name, frame in env.base_env.dynamicvla_camera_rgb().items()}
                    opst_writer.write(cv2.cvtColor(
                        frames["opst_cam"], cv2.COLOR_RGB2BGR
                    ))
                    wrist_writer.write(cv2.cvtColor(
                        frames["wrist_cam"], cv2.COLOR_RGB2BGR
                    ))

                if not args.no_video:
                    write_frame()
                    next_frame_time += 1.0 / args.video_fps

                try:
                    while True:
                        predict_start = time.perf_counter()
                        if env.base_env.policy_ready:
                            action, _ = model.predict(
                                observation, deterministic=not args.stochastic
                            )
                        else:
                            action = np.zeros(env.action_space.shape, dtype=np.float32)
                        inference_seconds = time.perf_counter() - predict_start
                        action = np.asarray(action, dtype=np.float32).copy()
                        diagnostics.observe_action(
                            action,
                            float(env.data.time),
                            inference_seconds,
                        )
                        observation, reward, terminated, truncated, info = env.step(action)
                        diagnostics.observe_info(info, float(env.data.time), env)
                        if not args.no_video:
                            recorded_actions.append(action)
                            recorded_rewards.append(float(reward))
                            action_times.append(float(env.data.time))
                        episode_return += float(reward)
                        steps += 1
                        if (
                            not args.no_video
                            and env.data.time + 1e-9 >= next_frame_time
                        ):
                            write_frame()
                            next_frame_time += 1.0 / args.video_fps
                        if terminated or truncated:
                            break
                    if (
                        not args.no_video
                        and (not frame_times or env.data.time - frame_times[-1] > 1e-9)
                    ):
                        write_frame()
                finally:
                    if opst_writer is not None:
                        opst_writer.release()
                    if wrist_writer is not None:
                        wrist_writer.release()

                info = episode_outcome(info, terminated, truncated)
                task_success = info["success"]
                policy_internal_success = bool(info.get("strict_success", False))
                policy_failure_type = classify_failure(
                    policy_internal_success, diagnostics
                )
                task_failure_type = classify_task_outcome(
                    task_success=task_success,
                    ever_bilateral_candidate=bool(
                        info.get("ever_bilateral_candidate", False)
                    ),
                    ever_confirmed_grasp=bool(
                        info.get("ever_confirmed_grasp", False)
                    ),
                    break_events=env.base_env.grasp_break_history,
                )
                outcomes[policy_failure_type] += 1
                task_outcomes[task_failure_type] += 1
                success_mismatches += int(policy_internal_success != task_success)
                episodes_with_physical_slip += int(
                    diagnostics.ever_physical_slip_event
                )
                successful_episodes_with_physical_slip += int(
                    policy_internal_success and diagnostics.ever_physical_slip_event
                )
                task_success_without_confirmed_grasp += int(
                    task_success
                    and not bool(info.get("ever_confirmed_grasp", False))
                )
                returns.append(episode_return)
                lengths.append(steps)
                completed_episodes += 1

                row = _episode_row(
                    episode=episode,
                    episode_seed=episode_seed,
                    success=task_success,
                    failure_type=task_failure_type,
                    policy_internal_success=policy_internal_success,
                    policy_failure_type=policy_failure_type,
                    task_success=task_success,
                    task_failure_type=task_failure_type,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    episode_return=episode_return,
                    steps=steps,
                    sim_time=float(env.data.time),
                    wall_time=time.perf_counter() - episode_wall_start,
                    initial_info=initial_info,
                    final_info=info,
                    diagnostics=diagnostics,
                    break_events=env.base_env.grasp_break_history,
                )
                row["compiled_model"] = mjb_path.name if mjb_path is not None else None
                manifest.setdefault("episode_physics", []).append({
                    key: row.get(key) for key in (
                        "seed", "scenario_id", "cable_length_scale", "cable_stiffness_scale",
                        "cable_damping_scale", "cable_density_scale", "cable_friction_scale",
                        "two_wave_torque_nm", "two_wave_frequencies_hz",
                        "rigid_motion_nominal_speed", "compiled_model")
                })
                _write_json(manifest_path, manifest)
                csv_writer.writerow(row)
                csv_stream.flush()
                recovery_report.observe(info, task_success)
                if not args.no_video:
                    recovery_recordings.append(dict(episode=episode,
                        scenario_name=info.get('scenario_name'), success=task_success,
                        global_video=opst_video_path.name, wrist_video=wrist_video_path.name,
                        frame_times_s=frame_times.copy(), video_fps=args.video_fps,
                        **recovery_fields(info)))

                if not args.no_video:
                    assert state_spec is not None
                    assert mjb_path is not None
                    result = "success" if task_success else "truncated"
                    action_array = (
                        np.stack(recorded_actions)
                        if recorded_actions
                        else np.empty((0, env.action_space.shape[0]), dtype=np.float32)
                    )
                    np.savez_compressed(
                        states_path,
                        states=np.stack(recorded_states),
                        state_spec=np.int64(int(state_spec)),
                        frame_times=np.asarray(frame_times, dtype=np.float64),
                        fps=np.float64(args.video_fps),
                        width=np.int64(env.base_env.config.dynamicvla_camera_width),
                        height=np.int64(env.base_env.config.dynamicvla_camera_height),
                        opst_video_file=np.asarray(opst_video_path.name),
                        wrist_video_file=np.asarray(wrist_video_path.name),
                        opst_camera_name=np.asarray(
                            env.base_env.config.dynamicvla_opst_camera_name
                        ),
                        wrist_camera_name=np.asarray(
                            env.base_env.config.dynamicvla_wrist_camera_name
                        ),
                        camera_fovy=np.float64(
                            env.base_env.config.dynamicvla_camera_fovy
                        ),
                        opst_camera_pos_in_base=np.asarray(
                            env.base_env.config.dynamicvla_opst_camera_pos
                        ),
                        opst_camera_quat_in_base=np.asarray(
                            env.base_env.config.dynamicvla_opst_camera_quat
                        ),
                        wrist_camera_pos_in_hand=np.asarray(
                            env.base_env.config.dynamicvla_wrist_camera_pos
                        ),
                        wrist_camera_quat_in_hand=np.asarray(
                            env.base_env.config.dynamicvla_wrist_camera_quat
                        ),
                        model_file=np.asarray(mjb_path.name),
                        source_xml=np.asarray(str(XML_PATH.resolve())),
                        policy_file=np.asarray(str(args.model.resolve())),
                        mujoco_version=np.asarray(mujoco.__version__),
                        episode=np.int64(episode),
                        seed=np.int64(initial_info.get("episode_seed", episode_seed)),
                        requested_seed=np.int64(episode_seed),
                        result=np.asarray(result),
                        episode_return=np.float64(episode_return),
                        actions=action_array,
                        rewards=np.asarray(recorded_rewards, dtype=np.float64),
                        action_times=np.asarray(action_times, dtype=np.float64),
                        stochastic=np.bool_(args.stochastic),
                        control_recovery_events_json=np.asarray(info['control_recovery_events_json']),
                    )

                print_episode(episode, episode_return, steps, info)
                print(
                    f"  policy_outcome={policy_failure_type} "
                    f"task_outcome={task_failure_type}",
                    flush=True,
                )
                if not args.no_video:
                    print(f"  opst_video={opst_video_path.resolve()}", flush=True)
                    print(f"  wrist_video={wrist_video_path.resolve()}", flush=True)
                    print(f"  states={states_path.resolve()}", flush=True)

        policy_successes = outcomes["success"]
        task_successes = task_outcomes["success"]
        failure_counts = {
            outcome: outcomes[outcome]
            for outcome in FAILURE_TYPES
            if outcome != "success"
        }
        total_failures = args.episodes - policy_successes
        physical_slip_failures = outcomes["physical_slip_after_secured"]
        ambiguous_contact_loss_failures = outcomes[
            "open_during_contact_loss_after_secured"
        ]
        physical_slip_failure_fraction = (
            physical_slip_failures / total_failures
            if total_failures > 0
            else None
        )
        contact_loss_related_failure_fraction = (
            (physical_slip_failures + ambiguous_contact_loss_failures)
            / total_failures
            if total_failures > 0
            else None
        )
        task_failure_counts = {
            outcome: task_outcomes[outcome]
            for outcome in TASK_OUTCOME_TYPES
            if outcome != "success"
        }
        task_failures = args.episodes - task_successes
        task_physical_slip_failures = task_outcomes[
            "physical_slip_after_confirmed_grasp"
        ]
        task_ambiguous_contact_loss_failures = task_outcomes[
            "open_during_contact_loss_after_confirmed_grasp"
        ]
        task_contact_loss_fraction = (
            (
                task_physical_slip_failures
                + task_ambiguous_contact_loss_failures
            ) / task_failures
            if task_failures > 0
            else None
        )
        task_physical_slip_fraction = (
            task_physical_slip_failures / task_failures
            if task_failures > 0
            else None
        )
        summary = {
            "episodes": args.episodes,
            "control_recovery": recovery_report.summary.result(),
            "policy_successes": policy_successes,
            "policy_success_rate": policy_successes / args.episodes,
            "successes": task_successes,
            "success_rate": task_successes / args.episodes,
            "task_successes": task_successes,
            "task_success_rate": task_successes / args.episodes,
            "task_policy_success_mismatches": success_mismatches,
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "mean_steps": float(np.mean(lengths)),
            "policy_outcome_counts": dict(outcomes),
            "policy_failure_counts": failure_counts,
            "task_outcome_counts": dict(task_outcomes),
            "task_failure_counts": task_failure_counts,
            "policy_physical_slip_failures": physical_slip_failures,
            "task_physical_slip_failures": task_physical_slip_failures,
            "policy_failures": total_failures,
            "task_failures": task_failures,
            "episodes_with_secured_physical_slip": episodes_with_physical_slip,
            "successful_episodes_with_secured_physical_slip": (
                successful_episodes_with_physical_slip
            ),
            "task_success_without_confirmed_grasp": (
                task_success_without_confirmed_grasp
            ),
            "physical_slip_fraction_of_policy_failures": (
                physical_slip_failure_fraction
            ),
            "contact_loss_related_fraction_of_policy_failures": (
                contact_loss_related_failure_fraction
            ),
            "contact_loss_related_fraction_of_task_failures": (
                task_contact_loss_fraction
            ),
            "physical_slip_fraction_of_task_failures": (
                task_physical_slip_fraction
            ),
            "physical_slip_dominates_policy_failures": (
                bool(physical_slip_failure_fraction > 0.5)
                if physical_slip_failure_fraction is not None
                else None
            ),
            "physical_slip_dominates_task_failures": (
                bool(task_physical_slip_fraction > 0.5)
                if task_physical_slip_fraction is not None
                else None
            ),
            "contact_loss_related_dominates_policy_failures": (
                bool(contact_loss_related_failure_fraction > 0.5)
                if contact_loss_related_failure_fraction is not None
                else None
            ),
            "contact_loss_related_dominates_task_failures": (
                bool(task_contact_loss_fraction > 0.5)
                if task_contact_loss_fraction is not None
                else None
            ),
        }
        manifest["status"] = "completed"
        if env.goal is not None:
            with csv_path.open(newline="", encoding="utf-8") as source:
                goal_rows = list(csv.DictReader(source))
            summary["goal_success_rate"] = task_successes / args.episodes
            summary["any_node_success_rate"] = sum(
                row["any_node_success"].lower() == "true" for row in goal_rows
            ) / args.episodes
            summary["wrong_target_grasp_episode_rate"] = sum(
                int(row["wrong_target_grasp_count"] or 0) > 0 for row in goal_rows
            ) / args.episodes
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["summary"] = summary
        if recovery_recordings:
            write_recovery_page(output_dir, recovery_recordings)
        _write_json(manifest_path, manifest)

        print(
            f"episodes={args.episodes} policy_successes={policy_successes} "
            f"policy_success_rate={policy_successes / args.episodes:.1%} "
            f"task_successes={task_successes} "
            f"task_success_rate={task_successes / args.episodes:.1%} "
            f"mean_return={np.mean(returns):.3f} mean_steps={np.mean(lengths):.1f}",
            flush=True,
        )
        print(
            "policy_failure_counts="
            + ",".join(f"{name}:{count}" for name, count in failure_counts.items()),
            flush=True,
        )
        print(
            "contact_loss_related_fraction_of_policy_failures="
            + (
                "n/a"
                if contact_loss_related_failure_fraction is None
                else f"{contact_loss_related_failure_fraction:.1%}"
            ),
            flush=True,
        )
        print(f"episodes_csv={csv_path.resolve()}", flush=True)
        print(f"run_manifest={manifest_path.resolve()}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["completed_episodes"] = completed_episodes
        manifest["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        _write_json(manifest_path, manifest)
        raise
    finally:
        recovery_report.close()
        env.close()


def run_viewer(args: argparse.Namespace, model: PPO, *, variable_scenario=None) -> bool:
    from mujoco import viewer
    from ..env.factory import build_env_config
    from ..scenarios.registry import get_scenario

    if variable_scenario is None and any(
        get_scenario(name).requires_per_episode_model for name in args.scenario_names
    ):
        # A passive viewer is bound to its compiled model. Reopen it per episode,
        # while keeping the already-loaded policy alive across the entire run.
        import copy
        for offset in range(args.episodes):
            episode_args = copy.copy(args)
            episode_args.seed = args.seed + offset
            episode_args.episodes = 1
            scenario = get_scenario(args.scenario_names[episode_args.seed % len(args.scenario_names)])
            if not run_viewer(episode_args, model, variable_scenario=scenario):
                return False
        return True

    env = make_rl_env(
        action_mode=args.action_mode,
        robot=getattr(args, "robot", "panda"),
        seed=args.seed,
        episode_seconds=args.episode_seconds,
        scenario_names=args.scenario_names if variable_scenario is None else None,
        env_config=(None if variable_scenario is None else build_env_config(
            variable_scenario, seed=args.seed, robot=getattr(args, "robot", "panda"),
            episode_seconds=args.episode_seconds, record_cameras=True,
            initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None))),
        dynamicvla_cameras_enabled=True,
        frame_skip=getattr(args, "frame_skip", None),
        rl_config=evaluation_rl_config(args),
        controller_profile=getattr(args, "controller_profile", "enhanced7_continuous_v1"),
        **env_pipeline_kwargs(args),
        table_execution_guard_enabled=getattr(args, "table_execution_guard", False),
        table_finger_collision_filter_enabled=not args.disable_table_finger_collision_filter,
        target_workspace=getattr(args, "target_workspace", None),
        workspace_mask_key=getattr(args, "workspace_mask_key", "interior"),
        workspace_entry_seconds=getattr(args, "workspace_entry_seconds", 8.),
        workspace_start_protocol=getattr(args, "workspace_start_protocol", "policy_from_initial_v2"),
        workspace_reset_attempts=getattr(args, "workspace_reset_attempts", 50),
        workspace_reset_seed_pool=getattr(args, 'workspace_reset_seed_pool', None),
        initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None),
        initial_shape_seed_fallback=getattr(args, "initial_shape_seed_fallback", "resample"),
    )
    try:
        configure_target_evaluation(env, args, model)
        if hasattr(model.observation_space, "spaces"):
            from .pointcloud import DLOPointCloudObservation, PointCloudObservationConfig
            settings = getattr(args, "saved_evaluation_config", {}).get("pointcloud") or {}
            env = DLOPointCloudObservation(env, PointCloudObservationConfig(**settings))
        env = wrap_future_evaluation(env, args, model)

        observation, info = env.reset(seed=args.seed)
        episode = 1
        episode_return = 0.0
        steps = 0
        completed = 0
        wall_anchor = time.perf_counter()
        sim_anchor = float(env.data.time)
        reset_at: float | None = None

        print("RL viewer: Space由MuJoCo查看器暂停；关闭窗口结束测试", flush=True)
        with viewer.launch_passive(
            env.model, env.data, show_left_ui=False, show_right_ui=False
        ) as handle:
            handle.cam.lookat[:] = [0.55, 0.0, 0.30]
            handle.cam.distance = 1.65
            handle.cam.azimuth = 135
            handle.cam.elevation = -25
            handle.sync()

            while handle.is_running():
                frame_start = time.perf_counter()
                now = frame_start

                if reset_at is not None and now >= reset_at:
                    completed += 1
                    if completed >= args.episodes:
                        if variable_scenario is not None:
                            break
                        reset_at = None
                    else:
                        episode += 1
                        observation, info = env.reset(seed=args.seed + episode - 1)
                        episode_return = 0.0
                        steps = 0
                        wall_anchor = now
                        sim_anchor = float(env.data.time)
                        reset_at = None

                if reset_at is None and completed < args.episodes:
                    target_sim_time = sim_anchor + args.speed * (now - wall_anchor)
                    advances = 0
                    while env.data.time < target_sim_time and advances < 8:
                        if env.base_env.policy_ready:
                            action, _ = model.predict(
                                observation, deterministic=not args.stochastic
                            )
                        else:
                            action = np.zeros(env.action_space.shape, dtype=np.float32)
                        observation, reward, terminated, truncated, info = env.step(action)
                        episode_return += reward
                        steps += 1
                        advances += 1
                        if terminated or truncated:
                            print_episode(episode, episode_return, steps, info)
                            reset_at = now + 1.0
                            break
                    if advances >= 8:
                        wall_anchor = now
                        sim_anchor = float(env.data.time)

                handle.sync()
                remaining = 1.0 / 60.0 - (time.perf_counter() - frame_start)
                if remaining > 0.0:
                    time.sleep(remaining)
    finally:
        env.close()
    return completed >= args.episodes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "PPO checkpoint diagnostics; use panda-cable-benchmark for formal "
            "cross-policy success-rate evaluation"
        )
    )
    from .workspace import add_workspace_arguments, WORKSPACE_SCENE_FAMILIES, ACTIVE_SCENARIO_FAMILIES, scene_family_argument
    add_workspace_arguments(parser)
    parser.add_argument("--workspace-scene-family", type=scene_family_argument, metavar="{" + ",".join(ACTIVE_SCENARIO_FAMILIES) + "}", help="Active scene family")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument('--future-geometry', action=argparse.BooleanOptionalAction, default=None,
                        help='Default: inherit checkpoint future-observation protocol; ordinary checkpoints remain current-only')
    parser.add_argument('--evaluation-protocol', choices=('saved-stage', 'six-scenes'),
        default='saved-stage', help='target-node default: saved workspace/course; six-scenes is a separate full-scene test')
    parser.add_argument("--target-node-index", type=int, default=None,
                        help="force a material node in a target-node checkpoint evaluation")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=DEFAULT_EVALUATION_SEED)
    parser.add_argument("--episode-seconds", type=float, default=6.3)
    parser.add_argument(
        "--robot", choices=tuple(sorted(ROBOT_SPECS)), default="panda",
        help="robot model used by the MuJoCo environment",
    )
    from ..env.control import add_controller_arguments
    add_controller_arguments(parser)
    parser.add_argument(
        "--action-mode",
        choices=("task_space", "task_space_vertical_down", "joint_target"),
        default=None,
        help=(
            "action interface; omitted means infer it from the checkpoint "
            "training manifest"
        ),
    )
    parser.add_argument(
        "--disable-singularity-avoidance",
        action="store_true",
        help=(
            "disable the soft task-space IK singularity/joint-limit guard "
            "without changing episode termination"
        ),
    )
    parser.add_argument('--ik-acceleration-constraints', action=argparse.BooleanOptionalAction, default=None,
                        help='override saved acceleration-aware enhanced7 PPO IK; missing settings default off; '
                             'requires a checkpoint with joint acceleration limits enabled')
    parser.add_argument('--ik-acceleration-constraint-mode', choices=('soft', 'hard'), default=None,
                        help='override saved IK acceleration mode; historical missing modes are hard')
    parser.add_argument('--ik-acceleration-soft-weight', type=float, default=None,
                        help='override the soft IK normalized acceleration-excess penalty weight')
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=None,
        help="override the number of MuJoCo substeps per control step",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--scenario",
        choices=list_scenario_names(),
        help="evaluate one frozen registered scenario",
    )
    selection.add_argument(
        "--distribution",
        choices=("l1", "id"),
        default="l1",
        help=(
            "registered core scenario distribution"
        ),
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--allow-incompatible-interface",
        action="store_true",
        help=(
            "explicitly load a checkpoint without a baseline_v4 training manifest; "
            "its actions may be semantically incompatible"
        ),
    )
    parser.add_argument("--video-dir", type=Path, default=output_path("rl", "eval"),
                        help="headless结果根目录；每次测试建立独立子目录")
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="headless批量评估时跳过双相机MP4和state录制，仅写CSV和manifest",
    )
    parser.add_argument("--video-fps", type=float, default=25.0)
    from .target_defaults import add_table_finger_filter_arguments
    add_table_finger_filter_arguments(parser)
    parser.set_defaults(robot=None, controller_profile=None, table_execution_guard=None)
    args = parser.parse_args()
    from .target_defaults import configure_saved_evaluation_defaults
    try:
        configure_saved_evaluation_defaults(args, sys.argv[1:])
    except ValueError as error:
        parser.error(str(error))
    args.speed = float(np.clip(args.speed, 0.25, 8.0))
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.video_fps <= 0.0:
        parser.error("--video-fps must be greater than zero")
    if args.scenario is not None:
        # A named scenario is the complete selection; do not leave the default
        # distribution in the manifest where it could be mistaken for sampling.
        args.distribution = None
    if args.workspace_scene_family:
        if args.scenario is not None:
            parser.error("Workspace scene family cannot be combined with a single scenario")
        args.distribution = None
        args.scenario_names = list(WORKSPACE_SCENE_FAMILIES[args.workspace_scene_family])
    else:
        args.scenario_names = resolve_scenario_names(
            args.scenario, args.distribution or "l1",
        )
    if args.saved_stage_evaluation:
        saved = args.saved_evaluation_config
        names = (saved.get('training_scenario_names') if saved.get('workspace_curriculum')
                 else saved.get('eval_scenario_names'))
        if names:
            args.scenario_names = list(names)
            args.distribution = None
    return args


def main() -> None:
    arguments = parse_args()
    arguments.model = _resolve_model_file(arguments.model)
    if arguments.action_mode is None:
        arguments.action_mode = checkpoint_action_mode(arguments.model)
    interface_version = checkpoint_interface_version(arguments.model)
    if (
        interface_version != action_interface_version(arguments.action_mode, evaluation_rl_config(arguments))
        and not arguments.allow_incompatible_interface
    ):
        raise SystemExit(
            "checkpoint action interface does not match the requested action mode; "
            "use the checkpoint's saved action mode or pass "
            "--allow-incompatible-interface only for deliberate diagnostics"
        )
    set_random_seed(arguments.seed)
    # Only the learned parameters are needed for evaluation.  SB3 also stores
    # training schedules as cloudpickled Python functions; executing a schedule
    # saved by another Python minor version can crash CPython before it can
    # raise a normal deserialization error.  Replacing those training-only
    # objects keeps Linux/Windows checkpoints portable without changing policy
    # weights or deterministic predictions.
    policy = PPO.load(
        arguments.model,
        device=arguments.device,
        custom_objects={
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": 0.2,
        },
    )
    from .future_geometry import resolve_future_mode
    try:
        arguments.future_geometry = resolve_future_mode(arguments.future_geometry,
            arguments.saved_evaluation_config, policy)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    expected_size = 1419 if arguments.future_geometry else 109 if evaluation_rl_config(arguments).target_node_task else 99
    if getattr(policy.observation_space, "shape", None) is not None and policy.observation_space.shape != (expected_size,):
        raise SystemExit("checkpoint observation shape disagrees with its saved target-task configuration")
    if arguments.headless:
        run_headless(arguments, policy)
    else:
        run_viewer(arguments, policy)


if __name__ == "__main__":
    main()
