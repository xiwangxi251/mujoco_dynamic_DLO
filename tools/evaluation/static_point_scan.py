"""Paired static initial states with exhaustive legal material targets."""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE/'tools/recording'))
import numpy as np
import record_eval7x10 as recording

OUT = recording.OUT
SCENES = (
    'dev_static_x075_fixed080_collision_v1',
    'dev_static_midshape_v1_x075_fixed080_collision_v1',
)
LABELS = dict(zip(SCENES, ('静态', '复杂静态')))
MODEL = None


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def state_hash(env):
    spec = recording.mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(recording.mujoco.mj_stateSize(env.model, spec))
    recording.mujoco.mj_getState(env.model, env.data, state, spec)
    return hashlib.sha256(state.tobytes()).hexdigest()


def geometry(env, seed, scene):
    positions = env.data.xpos[env.base_env.cable_ids].copy()
    lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    tcp = env._grasp_center_position()
    result = {}
    for node in env.goal.candidates:
        node = int(node)
        lo, hi = max(0, node-1), min(len(positions)-1, node+1)
        tangent = positions[hi]-positions[lo]
        tangent /= max(np.linalg.norm(tangent), 1e-12)
        curvature = None
        if 0 < node < len(positions)-1:
            before = positions[node]-positions[node-1]
            after = positions[node+1]-positions[node]
            cosine = np.dot(before, after)/max(np.linalg.norm(before)*np.linalg.norm(after),1e-12)
            curvature = float(np.arccos(np.clip(cosine,-1,1)) / max(.5*(lengths[node-1]+lengths[node]),1e-12))
        clearances = []
        for segment in range(len(positions)-1):
            if min(abs(segment-node), abs(segment+1-node)) <= 5:
                continue
            start, vector = positions[segment], positions[segment+1]-positions[segment]
            fraction = np.clip(np.dot(positions[node]-start,vector)/max(np.dot(vector,vector),1e-12),0,1)
            clearances.append(np.linalg.norm(positions[node]-(start+fraction*vector)))
        result[str(node)] = dict(seed=seed, scene=scene, goal_node=node,
            node_u=node/(len(positions)-1), arc_u=float(cumulative[node]/cumulative[-1]),
            xyz=positions[node].tolist(), tangent=tangent.tolist(),
            initial_tcp_distance_m=float(np.linalg.norm(positions[node]-tcp)),
            tangent_yaw_deg=float(np.degrees(np.arctan2(tangent[1],tangent[0])) % 180),
            curvature_per_m=curvature, nonlocal_clearance_m=float(min(clearances)) if clearances else None)
    return dict(seed=seed, scene=scene, label=LABELS[scene], cable_xyz=positions.tolist(),
                tcp_xyz=tcp.tolist(), node_count=len(positions), candidates=list(result),
                features=result, initial_state_sha256=state_hash(env))


def plan():
    config = recording.read(OUT/'recording_input.json')
    assert not config['jobs'], 'Preserve a frozen plan'
    model = recording.load_policy()
    layouts, hashes, jobs = [], {}, []
    for scene in SCENES:
        env = recording.create(config['seeds'][0], scene, cameras=True)
        recording.apply_progress(env, model, model.penalty_ramp_schedule)
        try:
            for seed in config['seeds']:
                _, info = env.reset(seed=seed)
                assert env.data.time == 0. and info['motion_curriculum_difficulty'] == 0.
                layout = geometry(env, seed, scene)
                layouts.append(layout)
                hashes[f'{scene}/{seed}'] = layout['initial_state_sha256']
                for node in layout['candidates']:
                    jobs.append([seed, scene, int(node)])
        finally:
            env.close()
    assert len(layouts) == 20
    config.update(jobs=jobs, initial_state_sha256=hashes, frozen_at=now(),
                  planned_episodes=len(jobs), scoring_version='any_confirmed_strand_v1')
    recording.save(OUT/'layouts.json', layouts)
    recording.save(OUT/'recording_input.json', config)
    print(json.dumps(dict(planned=len(jobs),scenes={scene:sum(j[1]==scene for j in jobs) for scene in SCENES})),flush=True)


def record_case(job):
    global MODEL
    if MODEL is None:
        MODEL = recording.load_policy()
        recording.load_policy = lambda: MODEL
    return recording.record(tuple(job))


def collect_cases():
    rows = []
    for path in sorted((OUT/'episodes').glob('*/*/result.json')):
        row = recording.read(path)
        assert row['checkpoint_sha256'] == recording.MODEL_SHA
        assert row['target_grasp_scoring_version'] == 'any_confirmed_strand_v1'
        rows.append(row)
    return sorted(rows, key=lambda r:(SCENES.index(r['scene']),r['seed'],r['goal_node']))


def evaluate(scene):
    config = recording.read(OUT/'recording_input.json')
    jobs = [job for job in config['jobs'] if job[1] == scene]
    completed = {(r['seed'],r['scene'],r['goal_node']) for r in collect_cases()}
    pending = [job for job in jobs if tuple(job) not in completed]
    recording.save(OUT/'worker_ready.json',dict(stage='evaluation',scene=scene,planned=len(jobs),pending=len(pending),at=now()))
    context = multiprocessing.get_context('spawn')
    workers = min(int(os.environ.get('SCAN_WORKERS','16')),len(pending) or 1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=context) as pool:
        futures = [pool.submit(record_case,job) for job in pending]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    rows = collect_cases()
    recording.save(OUT/'episodes.json',rows)
    scene_rows = [r for r in rows if r['scene']==scene]
    assert len(scene_rows) == len(jobs)
    recording.save(OUT/(scene+'_complete.json'),dict(at=now(),episodes=len(scene_rows),successes=sum(r['task_success'] for r in scene_rows)))


def select_videos():
    rows = collect_cases()
    config = recording.read(OUT/'recording_input.json')
    assert len(rows) == len(config['jobs'])
    selected = []
    pairs = []
    for scene in SCENES:
        for seed in config['seeds']:
            group = [r for r in rows if r['scene']==scene and r['seed']==seed]
            success = [r for r in group if r['task_success']]
            failure = [r for r in group if not r['task_success']]
            if success and failure:
                good,bad = min(((g,b) for g in success for b in failure),
                              key=lambda pair:(abs(pair[0]['goal_node']-pair[1]['goal_node']),pair[0]['goal_node'],pair[1]['goal_node']))
                chosen = [good,bad]
            else:
                chosen = [group[0],group[-1]] if len(group)>1 else group
            selected.extend(chosen)
            pairs.append(dict(scene=scene,seed=seed,selection='nearest_success_failure_pair' if success and failure else 'legal_target_extremes',
                              goals=[r['goal_node'] for r in chosen]))
    recording.save(OUT/'video_selection.json',dict(at=now(),episodes=selected,pairs=pairs))
    recording.save(OUT/'episodes.json',rows)


def render():
    import render_eval7x10 as renderer
    rows = recording.read(OUT/'video_selection.json')['episodes']
    pending = []
    for row in rows:
        path = OUT/row['directory']/'render_verification.json'
        if path.exists():
            verification = recording.read(path)
            for view in ('global','wrist'):
                assert recording.sha(path.parent/(view+'_annotated.mp4')) == verification['streams'][view]['sha256']
        else:
            pending.append(row)
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in concurrent.futures.as_completed([pool.submit(renderer.render,row) for row in pending]):
            future.result()
    recording.save(OUT/'render_status.json',dict(at=now(),episodes=len(rows),videos=2*len(rows),status='complete'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('plan','evaluate','select','render'))
    parser.add_argument('--scene',choices=SCENES)
    args=parser.parse_args()
    {'plan':plan,'evaluate':lambda:evaluate(args.scene),'select':select_videos,'render':render}[args.stage]()
