"""验证实验场景产生的实际整体运动与形状变化。

该脚本不运行抓取策略，而是让机器人保持 ready 状态，仅采样线缆运动。输出既包含
环境施加的分解力场，也包含质心路径、刚体旋转和刚体配准后的形状残差。后者用于
确认 ``rigid`` / ``shape`` / ``combined`` 不只是配置名称不同。
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from ..runtime import configure_mujoco_runtime

configure_mujoco_runtime()

import numpy as np
import mujoco

from ..env.environment import (
    CableGraspEnv,
    EnvConfig,
    PANDA_XML_PATH,
    ROBOT_SPECS,
    XML_PATH,
    resolve_menagerie_panda_dir,
)
from ..scenarios.registry import (
    ACTIVE_SCENARIO_FAMILIES,
    CABLE_MOTION_EPISODE_SECONDS,
    INTERNAL_BEND_REGULARITIES,
    SCENARIO_SUITE_NAMES,
    ScenarioConfig,
    get_scenario,
    list_suite_scenarios,
)
from ..paths import PROJECT_ROOT, output_path
from .defaults import DEFAULT_EVALUATION_SEED
from .recording import create_unique_run_dir
from ..env.control_pipeline import CONTROL_PIPELINES, DEFAULT_CONTROL_PIPELINE, apply_env_pipeline
from ..env.sector_placement import STATIC_SECTOR


ROOT = PROJECT_ROOT
DIAGNOSTIC_OUTPUT_ROOT = output_path("diagnostics", "motion")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def env_config_for_scenario(
    scenario: ScenarioConfig,
    *,
    seed: int,
    episode_seconds: float,
    robot: str = "panda",
) -> EnvConfig:
    """把方法无关的场景协议转换成底层环境配置。"""

    return EnvConfig(
        robot=robot,
        seed=seed,
        episode_seconds=episode_seconds,
        scenario_name=scenario.name,
        scenario_id=scenario.scenario_id,
        scenario_split=scenario.split.value,
        **scenario.to_env_overrides(),
    )


def _proper_rotation(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    """返回使 reference 最小二乘对齐 current 的二维纯旋转。"""

    covariance = reference.T @ current
    left, _, right_t = np.linalg.svd(covariance)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right_t
    return rotation


def _kinematics(
    reference: np.ndarray,
    current: np.ndarray,
    mass: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """返回质心、平面刚体转角、配准后形状 RMS（单位 m）。"""

    reference_xy = reference[:, :2]
    current_xy = current[:, :2]
    reference_com = np.average(reference_xy, axis=0, weights=mass)
    current_com = np.average(current_xy, axis=0, weights=mass)
    reference_centered = reference_xy - reference_com
    current_centered = current_xy - current_com
    weighted_reference = reference_centered * np.sqrt(mass[:, None])
    weighted_current = current_centered * np.sqrt(mass[:, None])
    rotation = _proper_rotation(weighted_reference, weighted_current)
    aligned_reference = reference_centered @ rotation
    residual = current_centered - aligned_reference
    shape_rms = math.sqrt(
        float(np.average(np.sum(residual * residual, axis=1), weights=mass))
    )
    angle = math.atan2(float(rotation[0, 1]), float(rotation[0, 0]))
    return current_com, angle, shape_rms


def _rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else 0.


def _autocorrelation_time(values: np.ndarray, time: np.ndarray) -> float | None:
    """First 1/e crossing of the mean-centered vector autocorrelation."""
    if len(values) < 4:
        return None
    centered = (values - values.mean(axis=0)).reshape(len(values), -1)
    energy = float(np.mean(np.sum(centered**2, axis=1)))
    if energy < 1e-12:
        return None
    threshold = math.exp(-1.)
    previous = 1.
    dt = float(np.median(np.diff(time)))
    for lag in range(1, len(values) // 2 + 1):
        correlation = float(np.mean(np.sum(centered[:-lag] * centered[lag:], axis=1)) / energy)
        if correlation <= threshold:
            return dt * (lag - 1 + (previous - threshold) / (previous - correlation))
        previous = correlation
    return None


@dataclass
class MotionTracker:
    reference: np.ndarray
    mass: np.ndarray
    table_min: np.ndarray | None = None
    table_max: np.ndarray | None = None
    table_top_z: float = 0.

    def __post_init__(self) -> None:
        self.reference = np.asarray(self.reference, dtype=float).copy()
        self.mass = np.asarray(self.mass, dtype=float).copy()
        self.times = [0.]
        self.positions = [self.reference]
        self.forces = [(0., 0., 0., 0., 0.)]

    def record(self, time: float, positions: np.ndarray, info: dict[str, Any]) -> None:
        self.times.append(float(time))
        self.positions.append(np.asarray(positions).copy())
        self.forces.append(tuple(float(info.get(key, 0.)) for key in (
            "shape_acceleration_rms", "rigid_translation_acceleration_rms",
            "rigid_rotation_acceleration_rms", "rigid_shape_hold_acceleration_rms",
            "internal_bend_torque_rms_nm",
        )))

    def summary(self, start_seconds: float = 0.) -> dict[str, Any]:
        times = np.asarray(self.times)
        positions = np.asarray(self.positions)
        conformation = [_kinematics(self.reference, step, self.mass) for step in positions]
        com = np.asarray([row[0] for row in conformation])
        yaw = np.unwrap([row[1] for row in conformation])
        residuals = np.asarray([row[2] for row in conformation])
        mask = (times >= start_seconds - 1e-9) & (times > 0.)
        dt = np.diff(times)
        node_velocity = np.diff(positions, axis=0) / dt[:, None, None]
        node_speed = np.linalg.norm(node_velocity, axis=-1)
        node_accel = np.diff(node_velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None, None]
        yaw_rate = np.diff(yaw) / dt
        com_steps = np.linalg.norm(np.diff(com, axis=0), axis=1)
        coverage = STATIC_SECTOR.contains_xy(positions[..., :2]).mean(axis=1)
        duration = np.maximum(0., times[1:] - np.maximum(times[:-1], start_seconds))
        # Trapezoid rule on the measured binary reachability mask.
        reachable = (coverage >= .2).astype(float)
        dwell = float(duration @ ((reachable[:-1] + reachable[1:]) / 2))
        table_exit = False
        if self.table_min is not None:
            table_exit = bool(np.any(positions[..., :2] < self.table_min)
                              or np.any(positions[..., :2] > self.table_max)
                              or np.any(positions[..., 2] < self.table_top_z - .01))
        def peak(values):
            return float(np.max(values)) if len(values) else 0.
        force_metrics = dict(zip((
            "shape_acceleration_rms_m_s2", "rigid_translation_acceleration_rms_m_s2",
            "rigid_rotation_acceleration_rms_m_s2", "rigid_shape_hold_acceleration_rms_m_s2",
            "internal_bend_torque_rms_nm",
        ), (_rms(values[mask]) for values in np.asarray(self.forces).T), strict=True))
        middle = node_speed.shape[1] // 4
        return {
            "samples": int(mask.sum()),
            "com_path_length_m": float(com_steps[mask[1:]].sum()),
            "com_displacement_rms_m": _rms(np.linalg.norm(com[mask] - com[0], axis=1)),
            "com_displacement_max_m": peak(np.linalg.norm(com[mask] - com[0], axis=1)),
            "com_speed_rms_m_s": _rms((com_steps / dt)[mask[1:]]),
            "node_speed_rms_m_s": _rms(node_speed[mask[1:]]),
            "node_speed_p90_m_s": float(np.quantile(node_speed[mask[1:]], .90)) if np.any(mask) else 0.,
            "mid50_node_speed_rms_m_s": _rms(node_speed[mask[1:], middle:node_speed.shape[1]-middle]),
            "node_accel_rms_m_s2": _rms(np.linalg.norm(node_accel[mask[2:]], axis=-1)),
            "vel_autocorr_time_s": _autocorrelation_time(node_velocity[mask[1:]], times[mask]),
            "yaw_rate_rms_rad_s": _rms(yaw_rate[mask[1:]]),
            "yaw_autocorr_time_s": _autocorrelation_time(yaw_rate[mask[1:]], times[mask]),
            "rigid_rotation_rms_rad": _rms(yaw[mask]),
            "rigid_rotation_max_rad": peak(np.abs(yaw[mask])),
            "shape_change_rms_m": _rms(residuals[mask]),
            "shape_change_max_m": peak(residuals[mask]),
            "sector_dwell_time_s": dwell,
            "sector_coverage_mean": float(coverage[mask].mean()) if np.any(mask) else 0.,
            "sector_coverage_min": float(coverage[mask].min()) if np.any(mask) else 0.,
            "table_exit_rate": float(table_exit),
            **force_metrics,
        }


def diagnose_scenario(
    scenario: ScenarioConfig,
    *,
    seed: int,
    seconds: float,
    sample_hz: float,
    robot: str | None = None,
    replay_bank_dir: Path | None = None,
    control_pipeline: str | None = None,
    trajectory_root: Path | None = None,
) -> dict[str, Any]:
    scenario = scenario.sample_for_episode(seed)
    converged = scenario.cable_motion_version is not None
    robot = robot or ("nero" if converged else "panda")
    pipeline = control_pipeline or (DEFAULT_CONTROL_PIPELINE if converged else None)
    if converged and pipeline == "legacy":
        raise ValueError(f"{scenario.name} requires an enhanced control pipeline")
    config = env_config_for_scenario(scenario, seed=seed, episode_seconds=seconds, robot=robot)
    config.replay_bank_dir = str(replay_bank_dir) if replay_bank_dir else None
    if converged:
        config.replay_seed_fallback = "error"
    if pipeline is not None:
        apply_env_pipeline(config, pipeline)
        config.__post_init__()
    env = CableGraspEnv(config)
    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    states, state_times, cable_positions, drive_rms, applied_actions = [], [], [], [], []
    def capture(observation, info):
        state = np.empty(mujoco.mj_stateSize(env.model, state_spec))
        mujoco.mj_getState(env.model, env.data, state, state_spec)
        states.append(state)
        state_times.append(float(observation["time"]))
        cable_positions.append(observation["cable_positions"].copy())
        drive_rms.append([info[key] for key in (
            "shape_acceleration_rms", "rigid_translation_acceleration_rms",
            "rigid_rotation_acceleration_rms", "internal_bend_torque_rms_nm",
        )])

    try:
        observation, initial_info = env.reset(seed=seed)
        table_top = float(env.data.geom_xpos[env.table_geom_id, 2] + env.model.geom_size[env.table_geom_id, 2])
        tracker = MotionTracker(observation["cable_positions"], env.cable_mass,
                                env.table_xy_min + env.cable_radius, env.table_xy_max - env.cable_radius, table_top)
        if trajectory_root is not None:
            episode_dir = trajectory_root / scenario.name / str(seed)
            episode_dir.mkdir(parents=True, exist_ok=False)
            capture(observation, initial_info)
        control_hz = 1.0 / (env.model.opt.timestep * env.config.frame_skip)
        sample_every = max(1, int(round(control_hz / sample_hz)))
        steps = int(math.ceil(seconds * control_hz))
        unlock = float(config.arm_motion_start_delay)
        unlock_speed = unlock_com = None
        info = initial_info
        for step in range(steps):
            observation, _, _, truncated, info = env.step(env.ready_ctrl)
            time = float(observation["time"])
            if (step + 1) % sample_every == 0 or truncated or step + 1 == steps:
                tracker.record(time, observation["cable_positions"], info)
            if unlock_speed is None and time >= unlock - 1e-9:
                velocities = np.asarray([env.body_linear_velocity(body)[:2] for body in env.cable_ids])
                unlock_speed = float(np.linalg.norm(np.average(velocities, axis=0, weights=env.cable_mass)))
                unlock_com = np.average(observation["cable_positions"][:, :2], axis=0, weights=env.cable_mass).tolist()
            if trajectory_root is not None:
                capture(observation, info)
                applied_actions.append(env.data.ctrl.copy())
            if truncated:
                break
        row = {
            "scenario_name": scenario.name, "scenario_id": scenario.scenario_id,
            "scenario_hash": scenario.scenario_hash, "split": scenario.split.value,
            "motion_type": scenario.motion_type.value, "regularity": scenario.regularity.value,
            "cable_motion_version": scenario.cable_motion_version,
            "amplitude_level": scenario.amplitude_level.value,
            "frequency_level": scenario.frequency_level.value,
            "seed": seed, "motion_profile_hash": initial_info["motion_profile_hash"],
            "elapsed_seconds": float(env.data.time), "termination_reason": info["termination_reason"],
            "unlock_com_speed_m_s": unlock_speed, "unlock_com_xy_m": unlock_com,
            "nominal_l1_speed_m_s": config.rigid_motion_nominal_speed if env._uses_l12_motion else None,
            "robot_base_xyzm": env.data.xpos[env.model.body(env.robot_spec.base_body_name).id].tolist(),
            **tracker.summary(unlock if converged else 0.),
            **{f"full_{key}": value for key, value in tracker.summary().items()},
        }
        if trajectory_root is not None:
            model_key = hashlib.sha256(json.dumps({
                "robot": robot, "pipeline": pipeline,
                "scenario": None if converged else scenario.name,
                "discretization": config.cable_discretization,
                "table_half_size": config.table_half_size,
                "physical_scales": [getattr(config, f"cable_{key}_scale")
                                    for key in ("length", "density", "stiffness", "damping", "friction")],
            }, sort_keys=True).encode()).hexdigest()
            model_dir = trajectory_root / "models"
            model_dir.mkdir(exist_ok=True)
            model_path = model_dir / f"{model_key}.mjb"
            if not model_path.exists():
                temporary = model_dir / f".{model_key}.{os.getpid()}.tmp"
                try:
                    mujoco.mj_saveModel(env.model, str(temporary), None)
                    os.replace(temporary, model_path)
                finally:
                    temporary.unlink(missing_ok=True)
            trajectory_path = episode_dir / "trajectory.npz"
            np.savez_compressed(
                trajectory_path, state_spec=np.int64(int(state_spec)), states=np.asarray(states),
                state_times=np.asarray(state_times), cable_positions=np.asarray(cable_positions),
                applied_actions=np.asarray(applied_actions), requested_action=env.ready_ctrl,
                drive_rms=np.asarray(drive_rms), drive_rms_fields=np.asarray([
                    "shape_acceleration_rms", "rigid_translation_acceleration_rms",
                    "rigid_rotation_acceleration_rms", "internal_bend_torque_rms_nm",
                ]),
            )
            row["trajectory"] = str(trajectory_path.relative_to(trajectory_root))
            row["compiled_model"] = str(model_path.relative_to(trajectory_root))
            metadata = {
                **row, "scenario_config": scenario.asdict(),
                "control_pipeline_config": env.control_pipeline_configuration(),
                "robot": robot, "robot_execution_layout": env.robot_execution_layout(),
                "initial_target_body_id": int(initial_info["target_body_id"]),
                "model_state_format": "mujoco_mjSTATE_FULLPHYSICS",
            }
            (episode_dir / "episode.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return row
    finally:
        env.close()


def validate_force_decomposition(rows: list[dict[str, Any]]) -> list[str]:
    """检查四类场景的设计分量是否精确开关。"""

    errors: list[str] = []
    tolerance = 1e-10
    for row in rows:
        motion_type = str(row["motion_type"])
        shape = float(row["internal_bend_torque_rms_nm"] if row.get("regularity") in INTERNAL_BEND_REGULARITIES
                      else row["shape_acceleration_rms_m_s2"])
        rigid = math.hypot(
            float(row["rigid_translation_acceleration_rms_m_s2"]),
            float(row["rigid_rotation_acceleration_rms_m_s2"]),
        )
        rigid = math.hypot(
            rigid,
            float(row.get("rigid_shape_hold_acceleration_rms_m_s2", 0.0)),
        )
        expects_shape = motion_type in {"shape", "combined"}
        expects_rigid = motion_type in {"rigid", "combined"}
        if expects_shape != (shape > tolerance):
            errors.append(f"{row['scenario_name']}: shape component mismatch")
        if expects_rigid != (rigid > tolerance):
            errors.append(f"{row['scenario_name']}: rigid component mismatch")
    return errors


def validate_core_motion_semantics(rows: list[dict[str, Any]]) -> list[str]:
    """用保守阈值检查正式L1/L2场景的实际响应，而不只检查施力标签。"""

    errors: list[str] = []
    for row in rows:
        name = str(row["scenario_name"])
        com_max = float(row["com_displacement_max_m"])
        rotation_max = float(row["rigid_rotation_max_rad"])
        shape_rms = float(row["shape_change_rms_m"])
        motion_type = str(row["motion_type"])
        converged = row.get("cable_motion_version") is not None
        if motion_type == "static":
            if com_max >= 0.002 or rotation_max >= 0.02 or shape_rms >= 0.002:
                errors.append(f"{name}: actual motion exceeds static tolerance")
        elif motion_type == "shape":
            if shape_rms < 0.02:
                errors.append(f"{name}: actual shape change is too small")
        elif motion_type == "rigid":
            if float(row["com_speed_rms_m_s"]) < 0.10:
                errors.append(f"{name}: L1/L2 translation is still too slow")
            if not converged and rotation_max < 0.25:
                errors.append(f"{name}: commanded L1/L2 rotation is too small")
            if shape_rms >= 0.002:
                errors.append(f"{name}: fixed-shape rigid motion deforms too much")
        elif motion_type == "combined":
            if float(row["com_speed_rms_m_s"]) < 0.10:
                errors.append(f"{name}: combined L1/L2 translation is too slow")
            if not converged and rotation_max < 0.25:
                errors.append(f"{name}: combined L1/L2 rotation is too small")
            if shape_rms < 0.02:
                errors.append(f"{name}: combined L1/L2 lacks actual shape change")
            if float(row.get(
                "rigid_shape_hold_acceleration_rms_m_s2", 0.0
            )) > 1e-10:
                errors.append(f"{name}: shape hold must be disabled in combined motion")
    return errors


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--suite", choices=SCENARIO_SUITE_NAMES, default="core")
    selection.add_argument("--scenarios", nargs="+")
    selection.add_argument("--scene-family", choices=tuple(ACTIVE_SCENARIO_FAMILIES))
    parser.add_argument("--replay-bank-dir", type=Path)
    parser.add_argument("--control-pipeline", choices=CONTROL_PIPELINES)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--trajectory-root", type=Path, help="optional separate root for original episodes")
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--seeds", type=int, default=1,
        help="number of consecutive seeds evaluated for every scenario",
    )
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--sample-hz", type=float)
    parser.add_argument(
        "--robot", choices=tuple(sorted(ROBOT_SPECS)),
        help="robot model used by the MuJoCo environment",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DIAGNOSTIC_OUTPUT_ROOT / "runs",
    )
    args = parser.parse_args()
    names = args.scenarios or (ACTIVE_SCENARIO_FAMILIES[args.scene_family] if args.scene_family else None)
    args.selected_scenarios = tuple(get_scenario(name) for name in names) if names else list_suite_scenarios(args.suite)
    converged = any(scenario.cable_motion_version for scenario in args.selected_scenarios)
    if args.robot is None:
        args.robot = "nero" if converged else "panda"
    if args.control_pipeline is None and converged:
        args.control_pipeline = DEFAULT_CONTROL_PIPELINE
    if args.seconds is None:
        args.seconds = CABLE_MOTION_EPISODE_SECONDS if converged else 4.
    if args.sample_hz is None:
        args.sample_hz = 50. if converged else 10.
    if args.seed is None:
        args.seed = 20260804 if converged else DEFAULT_EVALUATION_SEED
    if args.seconds <= 0.0 or args.sample_hz <= 0.0 or min(args.seeds, args.workers) < 1:
        parser.error("--seconds, --sample-hz, --seeds and --workers must be positive")
    return args


def _diagnostic_job(job, **kwargs):
    scenario, seed = job
    return diagnose_scenario(scenario, seed=seed, **kwargs)


def main() -> None:
    args = parse_args()
    scenarios = args.selected_scenarios
    seeds = [args.seed + index for index in range(args.seeds)]
    output = create_unique_run_dir(args.output)
    trajectory_root = None
    if args.seeds * len(scenarios) < 500 or args.trajectory_root is not None:
        trajectory_root = (args.trajectory_root / output.name if args.trajectory_root else output / "trajectories")
        trajectory_root.mkdir(parents=True)
    worker = partial(_diagnostic_job, seconds=args.seconds, sample_hz=args.sample_hz, robot=args.robot,
                     replay_bank_dir=args.replay_bank_dir, control_pipeline=args.control_pipeline,
                     trajectory_root=trajectory_root)
    jobs = [(scenario, seed) for scenario in scenarios for seed in seeds]
    print(f"motion_diagnostics_output={output.resolve()}", flush=True)
    def collect(results):
        rows = []
        for row in results:
            rows.append(row)
            if len(rows) % 10 == 0 or len(rows) == len(jobs):
                print(f"completed_episodes={len(rows)}/{len(jobs)}", flush=True)
        return rows

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = collect(pool.map(worker, jobs))
    else:
        rows = collect(map(worker, jobs))
    force_errors = validate_force_decomposition(rows)
    motion_errors = validate_core_motion_semantics(rows)
    _write_csv(output / "motion_metrics.csv", rows)
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "suite": args.suite if not (args.scenarios or args.scene_family) else None,
        "scene_family": args.scene_family,
        "control_pipeline": args.control_pipeline,
        "trajectory_root": str(trajectory_root.resolve()) if trajectory_root else None,
        "replay_bank_dir": str((args.replay_bank_dir or output_path("motion_banks")).resolve()),
        "banks": {name: _sha256((args.replay_bank_dir or output_path("motion_banks")) / f"{name}.npz")
                  for scene in scenarios for name in (scene.initial_shape_bank, scene.replay_bank)
                  if name is not None},
        "scenario_names": [scenario.name for scenario in scenarios],
        "scenario_configs": [scenario.asdict() for scenario in scenarios],
        "seed": args.seed,
        "seeds": seeds,
        "seconds": args.seconds,
        "sample_hz": args.sample_hz,
        "robot": args.robot,
        "force_decomposition_valid": not force_errors,
        "force_decomposition_errors": force_errors,
        "core_motion_semantics_valid": not motion_errors,
        "core_motion_semantics_errors": motion_errors,
        "source_xml": str(XML_PATH.resolve()),
        "source_xml_sha256": _sha256(XML_PATH),
        "robot_xml": str(ROBOT_SPECS[args.robot].xml_path.resolve()),
        "robot_xml_sha256": _sha256(ROBOT_SPECS[args.robot].xml_path),
        "panda_xml": str(PANDA_XML_PATH.resolve()),
        "panda_xml_sha256": _sha256(PANDA_XML_PATH),
        "menagerie_panda_assets": (
            str(resolve_menagerie_panda_dir())
            if args.robot == "panda" else None
        ),
        "source_files": {
            name: {
                "path": str(path.resolve()),
                "sha256": _sha256(path),
            }
            for name, path in {
                "motion_diagnostics": Path(__file__),
                "base_environment": ROOT / "src" / "panda_cable_grasp" / "env" / "environment.py",
                "scenario_registry": ROOT / "src" / "panda_cable_grasp" / "scenarios" / "registry.py",
                "bounded_walk": ROOT / "src" / "panda_cable_grasp" / "env" / "bounded_random_walk.py",
                "wave_drive": ROOT / "src" / "panda_cable_grasp" / "env" / "two_wave_drive.py",
            }.items()
        },
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "rows": rows,
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"{len(rows)} episodes, {len(force_errors)} force errors, {len(motion_errors)} motion errors", flush=True)
    print(f"motion_diagnostics_output={output.resolve()}", flush=True)
    if force_errors or motion_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
