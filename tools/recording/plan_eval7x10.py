"""Freeze all evaluation cases before any policy rollout."""
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get('VIDEO_RUN_OUT',str(SOURCE.parent.parent/'outputs/targetnode_e7_scratch20m_eval7x10_20261105')))
os.environ.update(VIDEO_RUN_OUT=str(OUT), MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                  MUJOCO_EGL_DEVICE_ID=os.environ.get('MUJOCO_EGL_DEVICE_ID','0'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
sys.path.insert(0, str(Path(__file__).parent))
import record_eval7x10 as recording

plan = recording.read(OUT/'recording_input.json')
assert not plan['jobs'], 'Preserve a previously frozen plan'
policy = recording.load_policy()
assert policy.target_selection_state['phase'] == 2
cases, audits = [], []
for scene in plan['scene_catalog']:
    env = recording.create(plan['seeds'][0], scene['name'], cameras=False)
    try:
        actual = env.execution_configuration()
        for seed in plan['seeds']:
            observation, info = env.reset(seed=seed)
            assert env.data.time == 0 and np.isfinite(observation).all()
            target = int(env.goal.index)
            state = np.empty(recording.mujoco.mj_stateSize(env.model, recording.mujoco.mjtState.mjSTATE_INTEGRATION))
            recording.mujoco.mj_getState(env.model, env.data, state, recording.mujoco.mjtState.mjSTATE_INTEGRATION)
            plan['initial_state_sha256'][f"{scene['name']}/{seed}"] = hashlib.sha256(state.tobytes()).hexdigest()
            cases.append([seed, scene['name'], target])
            audits.append(dict(scene=scene['name'], seed=seed, target=target,
                               candidates=[int(x) for x in env.goal.candidates],
                               motion_difficulty=float(info['motion_curriculum_difficulty']),
                               compiled_hashes=actual['compiled_hashes'],
                               robot_execution_layout=actual['robot_execution_layout']))
    finally:
        env.close()
        del env
        gc.collect()
assert len(cases) == 70 and len({(scene, seed) for seed, scene, target in cases}) == 70
plan['jobs'] = cases
plan['frozen_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
plan['source_commit'] = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
plan['configuration_sha256'] = recording.sha(OUT/'inputs/wide_rl_config.json')
plan['bank_sha256'] = recording.sha(OUT/'inputs/banks/replay_src_shape_fixed080_collision_v1.npz')
recording.save(OUT/'recording_input.json', plan)
recording.save(OUT/'plan_physics_audit.json', audits)
smoke = OUT/'smoke'
smoke.mkdir(exist_ok=True)
smoke_jobs = [next(j for j in cases if j[1] == plan['scene_catalog'][-1]['name']), cases[0]]
recording.save(smoke/'recording_input.json', dict(plan, jobs=smoke_jobs, planned_episodes=2, planned_videos=4))
print(json.dumps(dict(cases=70, per_scene=10, physics_audits=len(audits),
                     source_commit=plan['source_commit'], bank_sha256=plan['bank_sha256'])))
