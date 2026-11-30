"""Evaluate a low-dimensional Diffusion Policy, optionally recording videos."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    from ..scenarios.registry import list_scenario_names

    parser = argparse.ArgumentParser(description="Evaluate low-dimensional Diffusion Policy")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scenario", choices=list_scenario_names(), required=True)
    parser.add_argument("--robot", choices=("panda", "nero"), default="nero")
    from ..env.control import add_controller_arguments
    add_controller_arguments(parser)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20280804)
    parser.add_argument("--episode-seconds", type=float, default=6.3)
    parser.add_argument("--initial-shape-bank-dir", type=Path)
    parser.add_argument("--record-wrist", action="store_true", help="also record the wrist camera")
    parser.add_argument("--video-fps", type=float, default=50.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--inference-steps",
        type=int,
        help="Override checkpoint inference steps for evaluation only",
    )
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-name")
    args = parser.parse_args()
    from ..env.control_pipeline import resolve_cli_pipeline
    import sys
    try:
        resolve_cli_pipeline(args, sys.argv[1:])
    except ValueError as error:
        parser.error(str(error))
    if not args.model.is_file():
        parser.error(f"checkpoint not found: {args.model}")
    if args.trials < 1 or args.episode_seconds <= 0.0 or args.video_fps <= 0.0:
        parser.error("trials, episode duration, and video FPS must be positive")
    if args.inference_steps is not None and args.inference_steps < 1:
        parser.error("--inference-steps must be positive")
    return args


def env_config_from_args(args, seed=None):
    from ..env.factory import build_env_config
    from ..env.control_pipeline import configure_env_from_args
    from ..scenarios.registry import get_scenario

    config = build_env_config(
        get_scenario(args.scenario), seed=args.seed if seed is None else seed,
        episode_seconds=args.episode_seconds, robot=args.robot,
        record_cameras=bool(args.record_video), initial_shape_bank_dir=getattr(args, "initial_shape_bank_dir", None),
        target_selection="middle",
    )
    configure_env_from_args(config, args)
    return config


def run(args: argparse.Namespace) -> Path:
    import mujoco
    import numpy as np

    from ..diffusion_policy.lowdim import LowDimPolicyRunner
    from ..env.environment import CableGraspEnv
    from ..evaluation.benchmark import base_row, sha256_file, summarize, write_csv
    from ..evaluation.human_recording import HumanEpisodeRecorder as EpisodeRecorder
    from ..scenarios.registry import get_scenario

    scenario = get_scenario(args.scenario)
    from ..dynamicvla.adapter import DynamicVLATaskSpaceAdapter
    from ..evaluation.protocol import episode_outcome
    config = env_config_from_args(args)
    env = CableGraspEnv(config)
    run_name = args.run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_seed{args.seed}"
    run_dir = args.output_dir.expanduser().resolve() / run_name
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite {run_dir}")
    run_dir.mkdir(parents=True)
    model_dir = run_dir / "models"
    model_dir.mkdir()
    compiled_model = model_dir / f"{scenario.name}.mjb"
    mujoco.mj_saveModel(env.model, str(compiled_model), None)
    rows: list[dict] = []
    try:
        policy = LowDimPolicyRunner(
            env,
            args.model,
            device=args.device,
            deterministic=args.deterministic,
            inference_steps=args.inference_steps,
        )
        for trial_offset in range(args.trials):
            seed = args.seed + trial_offset
            if scenario.requires_per_episode_model:
                if trial_offset:
                    env.close()
                    config = env_config_from_args(args, seed=seed)
                    env = CableGraspEnv(config)
                    policy.env = env
                    policy.adapter = DynamicVLATaskSpaceAdapter(env)
                    if policy.keypoints is not None:
                        from ..diffusion_policy.lowdim import _keypoint_indices
                        policy.keypoints = _keypoint_indices(len(env.cable_ids), policy.config.num_keypoints)
                compiled_model = model_dir / f"{scenario.name}_seed_{seed}.mjb"
                mujoco.mj_saveModel(env.model, str(compiled_model), None)
            _, initial_info = env.reset(seed=seed)
            policy.reset(seed=seed)
            recorder = None
            if args.record_video:
                recorder = EpisodeRecorder(
                    env,
                    run_dir / "episodes" / scenario.name / f"seed_{seed}",
                    video_fps=args.video_fps,
                    record_wrist=getattr(args, "record_wrist", False),
                )
                recorder.capture_initial()
            terminated = False
            truncated = False
            steps = 0
            episode_return = 0.0
            min_target_distance = float(initial_info.get("target_distance", np.inf))
            info = dict(initial_info)
            try:
                while not terminated and not truncated:
                    action = policy.action()
                    _, reward, terminated, truncated, info = env.step(action, ik_command=policy.adapter.ik_command)
                    episode_return += float(reward)
                    steps += 1
                    min_target_distance = min(
                        min_target_distance,
                        float(np.linalg.norm(env.target_position() - env.hand_position)),
                    )
                    if recorder is not None:
                        recorder.record_step(action, reward, terminated, truncated, info)
            except BaseException:
                if recorder is not None:
                    recorder.close()
                raise
            info = episode_outcome(info, terminated, truncated)
            policy.result = "success" if terminated else (
                "failed_motion_boundary"
                if info.get("termination_reason") == "rigid_motion_boundary_crossed"
                else "failed_timeout"
            )
            row = base_row(
                "diffusion_policy_lowdim", trial_offset + 1, seed, scenario,
                initial_info, info, env.grasp_break_history,
            )
            row.update({
                "steps": steps,
                "sim_time": float(env.data.time),
                "episode_return": episode_return,
                "min_target_distance": min_target_distance,
                "policy_result": policy.result,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "diffusion_policy_model": str(args.model.expanduser().resolve()),
                "diffusion_inference_steps": policy.config.inference_steps,
                "compiled_model": str(compiled_model.relative_to(run_dir)),
                **policy.policy_info(),
            })
            if recorder is not None:
                row.update(recorder.finish(row).relative_to(run_dir))
            else:
                row.update({
                    "episode_dir": None, "trajectory": None, "metadata": None,
                    "global_video": None, "wrist_video": None,
                })
            rows.append(row)
            print(
                f"trial={trial_offset + 1}/{args.trials} seed={seed} result={policy.result} "
                f"steps={steps} diffusion_inferences={policy.policy_info()['diffusion_inference_count']}",
                flush=True,
            )
    finally:
        env.close()

    episodes_path = run_dir / "episodes.csv"
    summary_path = run_dir / "summary.json"
    write_csv(episodes_path, rows)
    summary = summarize(rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "controller_profile": getattr(args, "controller_profile", "enhanced7_continuous_v1"),
        "control_pipeline_config": env.control_pipeline_configuration(),
        "table_execution_guard": getattr(args, "table_execution_guard", False),
        "grasp_judgement_version": "physical_holding_v3_no_aperture",
        "schema_version": 1,
        "method": "diffusion_policy_lowdim",
        "checkpoint": str(args.model.expanduser().resolve()),
        "checkpoint_sha256": sha256_file(args.model),
        "scenario": scenario.asdict(),
        "episode_physics": [
            {key: row.get(key) for key in (
                "actual_episode_seed", "scenario_id", "cable_length_scale", "cable_stiffness_scale",
                "cable_damping_scale", "cable_density_scale", "cable_friction_scale",
                "two_wave_torque_nm", "two_wave_frequencies_hz", "rigid_motion_nominal_speed",
                "compiled_model")}
            for row in rows
        ],
        "seeds": [args.seed + index for index in range(args.trials)],
        "recording": bool(args.record_video),
        "camera_input": {
            "keys": ["opst_cam", "wrist_cam"],
            "resolution": [480, 360],
            "fps": args.video_fps,
        } if args.record_video else None,
        "state_input": (
            "ee_xyz_euler (6D DynamicVLA state)"
            if policy.config.observation_dim == 6
            else "ee_xyz_euler_gripper + 16 DLO keypoints relative to EE + relative target"
        ),
        "action": "pi05_delta_xyz_euler_plus_absolute_gripper_then_dynamicvla_ik",
        "action_target": policy.policy_info()["action_target"],
        "action_normalization": policy.policy_info()["action_normalization"],
        "observation_pose_normalization": policy.policy_info()["observation_pose_normalization"],
        "inference_steps": policy.config.inference_steps,
        "episodes_csv": str(episodes_path.relative_to(run_dir)),
        "summary": str(summary_path.relative_to(run_dir)),
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"lowdim_eval_output={run_dir}", flush=True)
    return run_dir


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
