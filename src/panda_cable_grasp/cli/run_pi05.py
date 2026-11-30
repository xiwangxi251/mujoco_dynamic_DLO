"""Evaluate a served OpenPI pi0.5 policy on the Panda cable benchmark."""

from __future__ import annotations
from ..env.control_pipeline import env_pipeline_kwargs

import argparse
from datetime import datetime
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..runtime import configure_mujoco_runtime

configure_mujoco_runtime()

import mujoco

from ..dynamicvla.adapter import DynamicVLAAdapterConfig, DynamicVLATaskSpaceAdapter
from ..env.factory import build_env_config
from ..evaluation.protocol import episode_outcome, warmup_transitions
from ..env.environment import (
    CableGraspEnv,
    EnvConfig,
    PANDA_XML_PATH,
    ROBOT_SPECS,
    XML_PATH,
    resolve_menagerie_panda_dir,
)
from ..evaluation.benchmark import base_row, git_text, sha256_file, summarize, write_csv
from ..evaluation.defaults import DEFAULT_EVALUATION_SEED, DEFAULT_VIDEO_FPS
from ..evaluation.human_recording import HumanEpisodeRecorder as EpisodeRecorder
from ..paths import output_path
from ..scenarios.registry import CORE_SCENARIO_NAMES, ScenarioConfig, get_scenario, list_scenario_names


CORE_SCENARIOS = CORE_SCENARIO_NAMES
DEFAULT_INSTRUCTION = "Grasp and lift the blue cable."


def _env_config(
    scenario: ScenarioConfig,
    *,
    seed: int,
    episode_seconds: float,
    robot: str,
    controller_profile: str = "enhanced7_continuous_v1",
    table_execution_guard_enabled: bool = False,
    control_pipeline: str | None = None,
    control_pipeline_overrides: dict | None = None,
    control_pipeline_config: dict | None = None,
    initial_shape_bank_dir: Path | None = None,
) -> EnvConfig:
    config = build_env_config(
        scenario, robot=robot, seed=seed, episode_seconds=episode_seconds,
        controller_profile=controller_profile, record_cameras=True, target_selection="middle",
        table_execution_guard_enabled=table_execution_guard_enabled,
        initial_shape_bank_dir=initial_shape_bank_dir,
    )
    if control_pipeline is not None:
        from ..env.control_pipeline import apply_env_pipeline
        apply_env_pipeline(config, control_pipeline, dict(controller_profile=controller_profile,
            table_execution_guard_enabled=table_execution_guard_enabled,
            **{k:v for k,v in (control_pipeline_overrides or {}).items()
               if k not in ('controller_profile', 'table_execution_guard_enabled')}),
            saved=control_pipeline_config)
        config.__post_init__()
    return config


def _observation(env: CableGraspEnv, instruction: str) -> dict:
    """Build the six-state/two-camera schema used by LeRobotCableDataConfig."""

    images = env.dynamicvla_camera_rgb()
    rotation = env.data.xmat[env.hand_id].reshape(3, 3)
    euler_xyz = Rotation.from_matrix(rotation).as_euler("xyz", degrees=False)
    state = np.concatenate((env.hand_position, euler_xyz)).astype(np.float32)
    return {
        "observation/image": images["opst_cam"],
        "observation/wrist_image": images["wrist_cam"],
        "observation/state": state,
        "prompt": instruction,
    }


def _model_action_to_wire(action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert pi0.5's absolute xyz/euler/gripper action to xyz/quat/gripper."""

    value = np.asarray(action, dtype=np.float64)
    if value.shape == (1, 7):
        value = value[0]
    if value.shape != (7,):
        raise ValueError(f"Expected pi0.5 action shape (7,), got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError("pi0.5 action contains non-finite values")
    quaternion = Rotation.from_euler("xyz", value[3:6], degrees=False).as_quat(
        scalar_first=True
    )
    wire = np.concatenate((value[:3], quaternion, value[6:7]))
    return value, wire


def _model_actions_to_wire(
    actions: np.ndarray,
    execute_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one predicted action chunk and keep its executable prefix.

    The cable checkpoint predicts a sequence of absolute xyz/Euler/gripper
    actions.  The evaluator executes only the requested prefix before asking
    the policy for a fresh observation, while preserving the full per-step
    action stream in the recording.
    """

    value = np.asarray(actions, dtype=np.float64)
    if value.ndim == 3 and value.shape[0] == 1:
        value = value[0]
    if value.ndim == 1:
        value = value[None, :]
    if value.ndim != 2 or value.shape[1] != 7:
        raise ValueError(
            f"Expected pi0.5 action chunk shape (T, 7), got {value.shape}"
        )
    if value.shape[0] == 0:
        raise ValueError("pi0.5 returned an empty action chunk")
    if not np.all(np.isfinite(value)):
        raise ValueError("pi0.5 action chunk contains non-finite values")

    value = value[:execute_steps]
    quaternions = Rotation.from_euler("xyz", value[:, 3:6], degrees=False).as_quat(
        scalar_first=True
    )
    wire = np.concatenate((value[:, :3], quaternions, value[:, 6:7]), axis=1)
    return value, wire


def _run_episode(
    *,
    policy,
    scenario: ScenarioConfig,
    episode: int,
    seed: int,
    args: argparse.Namespace,
    run_dir: Path,
) -> dict:
    env = CableGraspEnv(_env_config(
        scenario,
        seed=seed,
        episode_seconds=args.episode_seconds,
        robot=args.robot,
        controller_profile=getattr(args, "controller_profile", "enhanced7_continuous_v1"),
        **env_pipeline_kwargs(args),
        table_execution_guard_enabled=getattr(args, "table_execution_guard", False),
        initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None),
    ))
    adapter = DynamicVLATaskSpaceAdapter(env, DynamicVLAAdapterConfig())
    model_path = run_dir / "models" / (
        f"{scenario.name}_seed_{seed}.mjb" if scenario.requires_per_episode_model
        else f"{scenario.name}.mjb")
    try:
        if scenario.requires_per_episode_model:
            import mujoco
            mujoco.mj_saveModel(env.model, str(model_path), None)
        _, initial_info = env.reset(seed=seed)
        adapter.reset()
        episode_index = env.trial_index
        episode_dir = (
            run_dir / "episodes" / "pi05" / scenario.name / f"seed_{seed}"
        )
        recorder = EpisodeRecorder(env, episode_dir, video_fps=args.video_fps, record_wrist=getattr(args, "record_wrist", False))
        recorder.capture_initial()
        model_actions = 0
        policy_result = "running"
        termination_reason: str | None = None
        min_target_distance = float("inf")
        inference_ms: list[float] = []
        position_clipped: list[bool] = []
        quaternion_repaired: list[bool] = []
        previous_model_action: np.ndarray | None = None
        step_count = 0
        terminated = False
        truncated = False
        warmup_observations = []
        for action, (_, reward, terminated, truncated, step_info) in warmup_transitions(
            env, lambda: warmup_observations.append(_observation(env, args.instruction)),
        ):
            step_count += 1
            termination_reason = step_info.get("termination_reason")
            recorder.record_step(
                action, reward, terminated, truncated, step_info,
                extras={
                    "pose_command": adapter.last_pose_command,
                    "wire_action": np.full(8, np.nan),
                    "model_action": np.full(7, np.nan),
                    "inference_ms": np.asarray(np.nan),
                },
            )
        observe_history = getattr(policy, "observe_history", None)
        if callable(observe_history):
            observe_history(warmup_observations)
        while not terminated and not truncated:
            start = time.perf_counter()
            response = policy.infer(_observation(env, args.instruction))
            elapsed_ms = 1000.0 * (time.perf_counter() - start)
            inference_ms.append(elapsed_ms)
            model_action_chunk, wire_action_chunk = _model_actions_to_wire(
                np.asarray(response["actions"]),
                args.execute_steps,
            )
            model_actions += 1
            for chunk_index, (model_action, wire_action) in enumerate(
                zip(model_action_chunk, wire_action_chunk, strict=True)
            ):
                adapter.set_model_action(wire_action)
                actuator_action = adapter.action()
                _, reward, terminated, truncated, step_info = env.step(actuator_action, ik_command=adapter.ik_command)
                diagnostics = adapter.diagnostics()
                step_count += 1
                position_clipped.append(bool(diagnostics["position_clipped"]))
                quaternion_repaired.append(bool(diagnostics["quaternion_repaired"]))
                recorder.record_step(
                    actuator_action,
                    reward,
                    terminated,
                    truncated,
                    step_info,
                    extras={
                        "pose_command": diagnostics["pose_command"],
                        "wire_action": wire_action,
                        "model_action": model_action,
                        "inference_ms": np.asarray(
                            elapsed_ms if chunk_index == 0 else np.nan,
                            dtype=np.float64,
                        ),
                    },
                )
                min_target_distance = min(
                    min_target_distance,
                    float(np.linalg.norm(env.target_position() - env.hand_position)),
                )
                if previous_model_action is not None:
                    # The metric is kept in the manifest through the recorded action
                    # stream; retaining this variable documents the intended pairing.
                    _ = float(np.linalg.norm(model_action - previous_model_action))
                previous_model_action = model_action
                termination_reason = step_info.get("termination_reason")
                if not terminated and not truncated and step_count >= int(args.max_steps):
                    truncated = True
                    termination_reason = "pi05_eval_step_guard"
                if terminated or truncated:
                    break

        info = env.info()
        if termination_reason is not None:
            info["termination_reason"] = termination_reason
        info = episode_outcome(info, terminated, truncated)
        if terminated:
            policy_result = "success"
        elif model_actions == 0:
            policy_result = "failed_no_model_action"
        elif termination_reason == "rigid_motion_boundary_crossed":
            policy_result = "failed_motion_boundary"
        else:
            policy_result = "failed_timeout"
        row = base_row(
            "pi05_lora",
            episode_index,
            seed,
            scenario,
            initial_info,
            info,
            env.grasp_break_history,
        )
        row.update({
            "steps": step_count,
            "sim_time": float(env.data.time),
            "episode_return": np.nan,
            "min_target_distance": min_target_distance,
            "policy_result": policy_result,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "model_action_messages": model_actions,
            "model_action_received": model_actions > 0,
            "position_clip_frames": int(np.count_nonzero(position_clipped)),
            "quaternion_repair_frames": int(np.count_nonzero(quaternion_repaired)),
            "policy_inference_mean_ms": float(np.mean(inference_ms)) if inference_ms else np.nan,
            "policy_inference_p95_ms": float(np.quantile(inference_ms, 0.95)) if inference_ms else np.nan,
            "compiled_model": str(model_path.relative_to(run_dir)),
        })
        artifacts = recorder.finish(row)
        row.update(artifacts.relative_to(run_dir))
        print(
            f"scenario={scenario.name} seed={seed} result={policy_result} "
            f"steps={step_count} infer_ms={row['policy_inference_mean_ms']:.1f}",
            flush=True,
        )
        return row
    except BaseException:
        # EpisodeRecorder.close() is idempotent and prevents a half-open video
        # writer if the websocket or model returns an invalid action.
        if "recorder" in locals():
            recorder.close()
        raise
    finally:
        env.close()


def run(args: argparse.Namespace) -> Path:
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    scenarios = [get_scenario(name) for name in args.scenarios]
    run_dir = Path(args.output) / (args.run_name or datetime.now().strftime("pi05_core_pilot_%Y%m%d_%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "models").mkdir()
    pipeline_contracts = {}
    for scenario in scenarios:
        env = CableGraspEnv(_env_config(
            scenario,
            seed=args.seed,
            episode_seconds=args.episode_seconds,
            robot=args.robot,
            controller_profile=getattr(args, "controller_profile", "enhanced7_continuous_v1"),
            **env_pipeline_kwargs(args),
            table_execution_guard_enabled=getattr(args, "table_execution_guard", False),
            initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None),
        ))
        try:
            # Match _run_episode: adapter initialization registers the actual
            # strategy input and adapter parameters in the pipeline contract.
            DynamicVLATaskSpaceAdapter(env, DynamicVLAAdapterConfig())
            pipeline_contracts[scenario.name] = env.control_pipeline_configuration()
            mujoco.mj_saveModel(env.model, str(run_dir / "models" / f"{scenario.name}.mjb"), None)
        finally:
            env.close()

    print(f"connecting_policy=ws://{args.policy_host}:{args.policy_port}", flush=True)
    policy = WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
    metadata = policy.get_server_metadata()
    print(f"policy_metadata={metadata}", flush=True)
    rows: list[dict] = []
    for scenario in scenarios:
        for episode in range(1, args.trials + 1):
            rows.append(_run_episode(
                policy=policy,
                scenario=scenario,
                episode=episode,
                seed=args.seed + episode - 1,
                args=args,
                run_dir=run_dir,
            ))

    episodes_path = run_dir / "episodes.csv"
    summary_path = run_dir / "summary.json"
    manifest_path = run_dir / "manifest.json"
    write_csv(episodes_path, rows)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "episode_physics": [
            {key: row.get(key) for key in (
                "actual_episode_seed", "scenario_id", "cable_length_scale", "cable_stiffness_scale",
                "cable_damping_scale", "cable_density_scale", "cable_friction_scale",
                "two_wave_torque_nm", "two_wave_frequencies_hz", "rigid_motion_nominal_speed",
                "compiled_model")}
            for row in rows
        ],
        "controller_profile": getattr(args, "controller_profile", "enhanced7_continuous_v1"),
        "control_pipeline_configs": pipeline_contracts,
        "table_execution_guard": getattr(args, "table_execution_guard", False),
        "grasp_judgement_version": "physical_holding_v3_no_aperture",
        "schema_version": 4,
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "method": "pi05_lora",
        "policy": {
            "config": args.policy_config,
            "checkpoint": args.checkpoint,
            "host": args.policy_host,
            "port": args.policy_port,
            "instruction": args.instruction,
            "metadata": metadata,
            "action_format": "absolute_xyz_euler_xyz_gripper_to_xyz_quaternion_wxyz_gripper",
            "delta_action_training_dims": 6,
            "execute_steps": args.execute_steps,
        },
        "scenarios": [scenario.asdict() for scenario in scenarios],
        "seeds": [args.seed + index for index in range(args.trials)],
        "trials_per_scenario": args.trials,
        "recording": {
            "enabled": True,
            "schema_version": 1,
            "video_fps": args.video_fps,
            "cameras": ["opst_cam"] + (["wrist_cam"] if getattr(args, "record_wrist", False) else []),
        },
        "artifacts": {
            "episodes_csv": str(episodes_path.resolve()),
            "summary": str(summary_path.resolve()),
            "model_files": {
                scenario.name: {
                    "path": str((run_dir / "models" / f"{scenario.name}.mjb").resolve()),
                    "sha256": sha256_file(run_dir / "models" / f"{scenario.name}.mjb"),
                }
                for scenario in scenarios
            },
        },
        "source_files": {
            name: {"path": str(path.resolve()), "sha256": sha256_file(path)}
            for name, path in {
                "runner": Path(__file__),
                "adapter": Path(__file__).resolve().parents[1] / "dynamicvla" / "adapter.py",
                "environment": Path(__file__).resolve().parents[1] / "env" / "environment.py",
                "scenario_registry": Path(__file__).resolve().parents[1] / "scenarios" / "registry.py",
            }.items()
        },
        "robot": args.robot,
        "source_xml": {"path": str(XML_PATH.resolve()), "sha256": sha256_file(XML_PATH)},
        "robot_xml": {"path": str(args.robot_xml.resolve()), "sha256": sha256_file(args.robot_xml)},
        "panda_xml": {"path": str(PANDA_XML_PATH.resolve()), "sha256": sha256_file(PANDA_XML_PATH)},
        "menagerie_panda_assets": str(resolve_menagerie_panda_dir()) if args.robot == "panda" else None,
        "git_commit": git_text("rev-parse", "HEAD"),
        "git_dirty": bool(git_text("status", "--porcelain=v1")),
        "python": platform.python_version(),
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "summary": summary,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    total = len(rows)
    successes = sum(bool(row["task_success"]) for row in rows)
    print(f"episodes={episodes_path.resolve()}", flush=True)
    print(f"summary={summary_path.resolve()}", flush=True)
    print(f"completed={total} successes={successes} rate={successes / total:.1%}", flush=True)
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a served pi0.5 policy on Panda cable scenarios")
    parser.add_argument("--scenarios", nargs="+", choices=list_scenario_names(), default=list(CORE_SCENARIOS))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_EVALUATION_SEED)
    parser.add_argument("--episode-seconds", type=float, default=6.3)
    parser.add_argument("--initial-shape-bank-dir", type=Path)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument(
        "--execute-steps",
        type=int,
        default=8,
        help="number of predicted actions to execute before replanning",
    )
    parser.add_argument("--robot", choices=tuple(sorted(ROBOT_SPECS)), default="nero")
    from ..env.control import add_controller_arguments
    add_controller_arguments(parser)
    parser.add_argument("--record-wrist", action="store_true", help="also record the wrist camera")
    parser.add_argument("--video-fps", type=float, default=50.0)
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--policy-host", default="10.1.114.130")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--policy-config", default="pi05_cable_lora_pilot")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=output_path("pi05", "evaluation"))
    parser.add_argument("--run-name")
    args = parser.parse_args()
    from ..env.control_pipeline import resolve_cli_pipeline
    import sys
    try:
        resolve_cli_pipeline(args, sys.argv[1:])
    except ValueError as error:
        parser.error(str(error))
    args.robot_xml = ROBOT_SPECS[args.robot].xml_path
    if (
        args.trials < 1
        or args.episode_seconds <= 0.0
        or args.video_fps <= 0.0
        or args.max_steps < 1
        or args.execute_steps < 1
    ):
        parser.error(
            "trials, episode-seconds, video-fps, max-steps and execute-steps "
            "must be positive"
        )
    if not args.instruction.strip():
        parser.error("instruction must be non-empty")
    return args


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
