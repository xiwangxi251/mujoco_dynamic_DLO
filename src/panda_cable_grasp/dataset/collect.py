"""Collect paired-camera 25 Hz demonstrations using the shared environment."""
from __future__ import annotations

import argparse
import hashlib
import os
import uuid
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from ..env.factory import build_env_config
from ..env.environment import CableGraspEnv
from ..env.kinematics import rotation_to_quat
from ..evaluation.protocol import episode_outcome
from ..policies.scripted import DynamicCableGraspPolicy
from ..scenarios.registry import get_scenario, list_scenario_names


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scripted(config, checkpoint):
    del checkpoint
    env = CableGraspEnv(config)
    policy = DynamicCableGraspPolicy(env)
    return env, policy


def _ppo(config, checkpoint):
    if checkpoint is None:
        raise ValueError("PPO collection requires --model")
    from stable_baselines3 import PPO
    from ..rl.environment import make_rl_env
    from ..rl.evaluate import checkpoint_action_mode, evaluation_rl_config
    eval_args = argparse.Namespace(model=checkpoint, disable_singularity_avoidance=False)
    env = make_rl_env(env_config=config, action_mode=checkpoint_action_mode(checkpoint),
                      rl_config=evaluation_rl_config(eval_args))
    model = PPO.load(checkpoint, device="cpu")
    if hasattr(model.observation_space, "spaces"):
        from ..rl.pointcloud import DLOPointCloudObservation, PointCloudObservationConfig
        from ..rl.target_defaults import checkpoint_configuration
        settings = dict(checkpoint_configuration(checkpoint).get("pointcloud") or {})
        settings.update(camera_update_steps=1, sensor_delay_steps=0)
        env = DLOPointCloudObservation(env, PointCloudObservationConfig(**settings))
    return env, model


def _rule_v2(config, mode):
    from ..rl.environment import make_rl_env
    from ..policies.rule_v2 import RuleV2Policy
    env = make_rl_env(env_config=config, action_mode="task_space_vertical_down",
                      control_pipeline="enhanced7_continuous_v1",
                      table_finger_collision_filter_enabled=False)
    return env, RuleV2Policy(env, mode or "geom_timing")


POLICY_FACTORIES = {"scripted": _scripted, "ppo": _ppo, "rule_v2": _rule_v2}


def _collect_one(job):
    scene = get_scenario(job["scenario"])
    seed = job["seed"]
    episode_dir = Path(job["output"]) / "episodes" / f"{scene.name}_seed_{seed}"
    result_file = episode_dir / "result.json"
    model_path = job.get("model")
    model_sha256 = _sha256_file(model_path) if model_path is not None else None
    if result_file.exists():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        for key, expected in (("scenario", scene.name), ("seed", seed),
                              ("policy", job["policy"]), ("robot", job["robot"]),
                              ("model_sha256", model_sha256),
                              ("rule_mode", job.get("rule_mode") if job["policy"] == "rule_v2" else None)):
            if result.get(key) != expected:
                raise ValueError(f"resume identity mismatch for {result_file}: {key}")
        return result
    # Preserve an interrupted attempt before retrying the same seed.
    if episode_dir.exists():
        interrupted = Path(job["output"]) / "interrupted"
        interrupted.mkdir(parents=True, exist_ok=True)
        episode_dir.rename(interrupted / f"{episode_dir.name}_{uuid.uuid4().hex}")
    episode_dir.mkdir(parents=True, exist_ok=False)
    config = build_env_config(scene, seed=seed, robot=job["robot"],
                              episode_seconds=6.3, record_cameras=True,
                              target_selection="middle", initial_shape_bank_dir=job.get("initial_shape_bank_dir"))
    env, policy = POLICY_FACTORIES[job["policy"]](config, job.get("rule_mode") if job["policy"] == "rule_v2" else job.get("model"))
    base = getattr(env, "base_env", env)
    writers = []
    try:
        mujoco.mj_saveModel(base.model, str(episode_dir / "model.mjb"), None)
        observation, initial = env.reset(seed=seed)
        if job["policy"] in ("scripted", "rule_v2"):
            policy.reset()
        for camera in ("opst", "wrist"):
            writer = cv2.VideoWriter(str(episode_dir / f"{camera}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 25.0,
                                     (config.dynamicvla_camera_width, config.dynamicvla_camera_height))
            if not writer.isOpened():
                raise RuntimeError(f"cannot create {camera} training video")
            writers.append(writer)
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        size = mujoco.mj_stateSize(base.model, spec)
        fields = {name: [] for name in (
            "times", "states", "hand_position", "hand_quaternion", "cable_positions",
            "cable_velocities", "target_body_ids", "target_positions", "target_velocities",
            "requested_actions", "applied_actions", "policy_actions", "phase_names",
            "grasped_body_ids", "grasped_positions", "policy_filtered_target",
            "policy_target_body_ids", "environment_target_body_ids",
            "locked_segment_indices", "transition_end_times", "rewards")}
        terminated = truncated = False
        info = dict(initial)
        while not (terminated or truncated):
            if job["policy"] == "scripted" and policy.finished:
                break
            if job["policy"] == "rule_v2":
                action = policy.action()
            elif job["policy"] == "scripted":
                action = policy.action() if base.policy_ready else base.ready_ctrl.copy()
            else:
                action = (policy.predict(observation, deterministic=True)[0] if base.policy_ready
                          else np.zeros(env.action_space.shape, dtype=np.float32))
            frames = base.dynamicvla_camera_rgb()
            for writer, camera in zip(writers, ("opst_cam", "wrist_cam")):
                writer.write(cv2.cvtColor(frames[camera], cv2.COLOR_RGB2BGR))
            state = np.empty(size, dtype=np.float64)
            mujoco.mj_getState(base.model, base.data, state, spec)
            fields["times"].append(float(base.data.time))
            fields["states"].append(state)
            fields["hand_position"].append(base.hand_position.copy())
            fields["hand_quaternion"].append(rotation_to_quat(base.data.xmat[base.hand_id].reshape(3, 3)))
            fields["cable_positions"].append(base.data.xpos[base.cable_ids].copy())
            fields["cable_velocities"].append(np.stack([base.body_linear_velocity(i) for i in base.cable_ids]))
            policy_target = getattr(policy, "selected_target_body_id", None)
            target = base.target_body_id if policy_target is None else policy_target
            fields["policy_target_body_ids"].append(-1 if policy_target is None else policy_target)
            fields["environment_target_body_ids"].append(base.target_body_id)
            fields["target_body_ids"].append(target)
            fields["target_positions"].append(base.data.xpos[target].copy())
            fields["target_velocities"].append(base.body_linear_velocity(target))
            fields["policy_actions"].append(np.asarray(action).copy())
            phase = getattr(policy, "phase", None)
            fields["phase_names"].append(str(getattr(phase, "name", phase) or "unavailable"))
            fields["policy_filtered_target"].append(np.asarray(
                getattr(policy, "filtered_target", np.full(3, np.nan))).copy())
            locked = getattr(policy, "locked_segment_index", None)
            fields["locked_segment_indices"].append(-1 if locked is None else locked)
            observation, reward, terminated, truncated, info = (base.step(action, ik_command=policy.ik_command)
                if job["policy"] == "rule_v2" else env.step(action))
            fields["transition_end_times"].append(float(base.data.time))
            fields["requested_actions"].append(base._last_requested_action.copy())
            fields["applied_actions"].append(base._last_applied_action.copy())
            grasp = base.grasp_state
            fields["grasped_body_ids"].append(grasp.body_id if grasp is not None else -1)
            fields["grasped_positions"].append(base.data.xpos[grasp.body_id].copy()
                                                if grasp is not None else np.full(3, np.nan))
            fields["rewards"].append(float(reward))
        info = episode_outcome(info, terminated, truncated)
        if not fields["times"]:
            raise RuntimeError("episode has no transitions")
        arrays = {key: np.asarray(value) for key, value in fields.items()}
        arrays.update(schema_version=np.int64(2), collection_schema=np.asarray("benchmark_v2_demo_v1"),
                      state_spec=np.int64(int(spec)), seed=np.int64(seed),
                      scenario_name=np.asarray(scene.name), model_file=np.asarray("model.mjb"),
                      opst_video_file=np.asarray("opst.mp4"), wrist_video_file=np.asarray("wrist.mp4"))
        np.savez_compressed(episode_dir / f"episode_{seed}.npz", **arrays)
        result = {"scenario": scene.name, "seed": seed, "policy": job["policy"],
                  "robot": job["robot"], "model_sha256": model_sha256,
                  "rule_mode": job.get("rule_mode") if job["policy"] == "rule_v2" else None,
                  "compiled_model_sha256": _sha256_file(episode_dir / "model.mjb"),
                  "source_commit": os.environ.get("BENCHMARK_SOURCE_COMMIT"),
                  "source_dirty": (os.environ.get("BENCHMARK_SOURCE_DIRTY", "").lower() in ("1", "true")),
                  "source_hash_manifest": os.environ.get("BENCHMARK_SOURCE_HASH_MANIFEST"),
                  "control_pipeline_config": base.control_pipeline_configuration(),
                  "physics": {key: getattr(config, key) for key in (
                      "cable_length_scale", "cable_stiffness_scale", "cable_damping_scale",
                      "cable_density_scale", "cable_friction_scale", "two_wave_torque_nm",
                      "two_wave_frequencies_hz")},
                  "success": bool(info.get("success", False)),
                  "steps": len(fields["times"]), "directory": str(episode_dir.relative_to(Path(job["output"])))}
        for writer in writers:
            writer.release()
        writers.clear()
        result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        for writer in writers:
            writer.release()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=tuple(POLICY_FACTORIES), required=True)
    parser.add_argument("--rule-mode", choices=("mid_immediate", "geom_immediate", "geom_timing"), default="geom_timing")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--scenario", choices=list_scenario_names(), required=True)
    parser.add_argument("--robot", choices=("nero", "panda"), default="nero")
    parser.add_argument("--initial-shape-bank-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20280804)
    parser.add_argument("--successes", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.successes, args.max_attempts, args.workers) < 1:
        parser.error("successes, max-attempts and workers must be positive")
    if args.policy == "ppo" and (args.model is None or not args.model.is_file()):
        parser.error("a valid --model is required for PPO")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [dict(scenario=args.scenario, seed=args.seed + i, robot=args.robot,
                 policy=args.policy, model=args.model, rule_mode=args.rule_mode, output=args.output,
                 initial_shape_bank_dir=args.initial_shape_bank_dir)
            for i in range(args.max_attempts)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(jobs), args.workers):
            rows.extend(pool.map(_collect_one, jobs[start:start + args.workers]))
            (args.output / "manifest.json").write_text(json.dumps({
                "schema": "benchmark_v2_demo_v1", "episodes": rows,
                "success_count": sum(row["success"] for row in rows),
            }, indent=2), encoding="utf-8")
            if sum(row["success"] for row in rows) >= args.successes:
                break
    if sum(row["success"] for row in rows) < args.successes:
        raise SystemExit("success quota not reached; retained attempts may be resumed")


if __name__ == "__main__":
    main()
