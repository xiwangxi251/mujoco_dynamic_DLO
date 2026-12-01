"""Build a representative, paired gallery from completed benchmark recordings.

Only saved physics states and decision records are read; no simulation steps or
video transcoding are performed. The derived page retains the project player.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import mujoco
import numpy as np

from report_rule_v2 import CORE, NAMES, count_close_attempts

MODES = ('mid_immediate', 'geom_immediate', 'geom_timing')
LABELS = {'mid_immediate': '中点＋立即抓', 'geom_immediate': '几何＋立即抓', 'geom_timing': '几何＋时机'}
WIDTH, HEIGHT = 1280, 960


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf-8')


def project(points, data, camera, fovy):
    xyz = (np.asarray(points) - data.cam_xpos[camera]) @ data.cam_xmat[camera].reshape(3, 3)
    depth = -xyz[:, 2]
    f = HEIGHT / (2 * math.tan(math.radians(fovy) / 2))
    result = np.column_stack((WIDTH / 2 + f * xyz[:, 0] / np.maximum(depth, 1e-9),
                              HEIGHT / 2 - f * xyz[:, 1] / np.maximum(depth, 1e-9)))
    return [[round(float(v), 2) for v in p] if d > 1e-9 and np.isfinite(p).all() else None
            for p, d in zip(result, depth, strict=True)]


def workspace(data, model, camera, fovy, definition):
    center = np.asarray(definition['center_xy_m'])
    table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'table')
    top = data.geom_xpos[table, 2] + model.geom_size[table, 2]
    paths = []
    for r0, r1, a0, a1, z0, z1 in definition['cells_r_theta_z']:
        angles = np.linspace(math.radians(a0), math.radians(a1), 48)
        curves = [np.column_stack((center[0] + r * np.cos(angles), center[1] + r * np.sin(angles),
                                   np.full_like(angles, top + z))) for z in (z0, z1) for r in (r0, r1)]
        lines = []
        for low, high in ((curves[0], curves[1]), (curves[2], curves[3])):
            lines.extend([low, high, np.stack((low[0], high[0])), np.stack((low[-1], high[-1]))])
        for a in (0, -1):
            for low, high in ((curves[0], curves[2]), (curves[1], curves[3])):
                lines.append(np.stack((low[a], high[a])))
        for line in lines:
            projected = project(line, data, camera, fovy)
            if any(point is None for point in projected):
                raise ValueError('workspace projection crosses camera plane')
            paths.append(projected)
    return {'paths': paths, 'geometry': definition, 'table_top_m': float(top),
            'camera_name': 'dynamicvla_opst_camera'}


def pick_seeds(rows):
    selected = []
    tests = [lambda v: all(v), lambda v: not any(v),
             lambda v: not v[0] and v[2], lambda v: v[0] and not v[2],
             lambda v: any(v), lambda v: not all(v)]
    for test in tests:
        for seed in sorted(rows[MODES[0]]):
            flags = [rows[m][seed]['task_success'] == 'True' for m in MODES]
            if seed not in selected and test(flags):
                selected.append(seed)
                break
        if len(selected) == 4:
            break
    if not selected:
        raise ValueError('no representative episodes')
    return sorted(selected)


def read_cell(root, mode, scene):
    matches = list(root.glob(f'*_nero_{mode}_{scene}/run_*/episodes.csv'))
    if len(matches) != 1:
        raise ValueError(f'missing completed cell: {mode}/{scene}')
    file = matches[0]
    rows = list(csv.DictReader(file.open(encoding='utf-8', newline='')))
    if len(rows) != 50 or sorted(int(r['actual_episode_seed']) for r in rows) != list(range(20260804, 20260854)):
        raise ValueError(f'wrong seed population: {file}')
    for row in rows:
        with np.load(file.parent / row['trajectory'], allow_pickle=False) as recorded:
            row['_close_attempts'] = count_close_attempts(recorded['extra_rule_raw_action'][:, 4])
    return {int(row['actual_episode_seed']): (row | {'run_dir': file.parent}) for row in rows}


def convert(row, mode, out, definition):
    run = row['run_dir']
    episode = run / row['episode_dir']
    trajectory = episode / 'trajectory.npz'
    model_path = run / row['compiled_model']
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'dynamicvla_opst_camera')
    if camera < 0:
        raise ValueError('named camera missing')
    fovy = float(model.cam_fovy[camera])
    bodies = [i for i in range(model.nbody) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('cableB')]
    body_index = {body: i for i, body in enumerate(bodies)}
    with np.load(trajectory, allow_pickle=False) as a:
        times = a['video_state_times']; states = a['video_states']; spec = int(a['state_spec'])
        decision_t = a['extra_decision_time']; observation_t = a['extra_grasp_observation_time']
        target = a['extra_target_body_id']; target_positions = a['extra_target_position']
        masks = a['extra_confirmed_grasp_mask'].astype(bool)
        positions = a['extra_confirmed_grasp_positions']; phases = a['extra_controller_phase']
        decisions_recorded = a['extra_rule_decision']; rewards = a['rewards'].astype(float)
        frames = []; events = []; ws = None; camera_pose = None
        for t, state in zip(times, states, strict=True):
            mujoco.mj_setState(model, data, state, spec)
            mujoco.mj_forward(model, data)
            pose = np.r_[data.cam_xpos[camera], data.cam_xmat[camera]]
            if camera_pose is None:
                camera_pose = pose.copy()
                ws = workspace(data, model, camera, fovy, definition)
            elif not np.allclose(camera_pose, pose, atol=1e-9, rtol=0):
                raise ValueError('moving camera requires per-frame workspace projection')
            j = max(0, int(np.searchsorted(decision_t, t + 1e-8, side='right') - 1))
            held_j = int(np.searchsorted(observation_t, t + 1e-8, side='right') - 1)
            index = body_index[int(target[j])]
            near = list(range(max(0, index - 2), min(len(bodies), index + 3)))
            pts = project(data.xpos[[bodies[n] for n in near]], data, camera, fovy)
            held = np.flatnonzero(masks[held_j]) if held_j >= 0 else np.empty(0, dtype=int)
            held_xy = project(positions[held_j, held], data, camera, fovy) if len(held) else []
            first = int(held[0]) if len(held) else None
            # The target marker comes from the recorded 25 Hz decision position,
            # not a point reconstructed or inferred from the video state.
            recorded_target_xy = project([target_positions[j]], data, camera, fovy)[0]
            frames.append(dict(t=float(t), tgt=index, txy=recorded_target_xy, tol=pts,
                phase=str(phases[j]), hold=int(bool(len(held))), gnode=first,
                gxy=held_xy[0] if len(held) else None,
                gm=bool(first is not None and abs(first-index) <= 2),
                other_holds=[dict(node=int(i), xy=xy) for i, xy in zip(held[1:], held_xy[1:])]))
        previous = None
        for j, (t, body, dec, phase) in enumerate(zip(decision_t, target, decisions_recorded, phases, strict=True)):
            index = body_index[int(body)]
            if previous is not None and index != previous:
                events.append(dict(t=float(t), start=False, label=f'换点 #{previous}→#{index}', prob=None))
            if dec in ('immediate', 'rule', 'rule_deadline'):
                events.append(dict(t=float(t), start=True, label={'immediate':'立即下探', 'rule':'条件触发下探', 'rule_deadline':'超时下探'}[str(dec)], prob=None))
            if j and phase == 'RECOVER' and phases[j-1] != 'RECOVER':
                events.append(dict(t=float(t), start=False, label='进入恢复', prob=None))
            previous = index
        duration = len(times) / 50.0
        total = float(rewards.sum())
        if abs(total - float(row['episode_return'])) > 1e-7:
            raise ValueError('recorded reward sum mismatch')
        payload = dict(arm_id=mode, duration=duration, episode_return=total,
            reward_cumsum_diff=abs(total-float(row['episode_return'])),
            step_rewards=rewards.tolist(), cumulative_rewards=np.cumsum(rewards).tolist(),
            step_times=observation_t.tolist(), frames=frames, decisions=sorted(events, key=lambda e:e['t']),
            attempts=int(row['rule_attempts']))
    video = episode / 'global.mp4'
    recording = json.loads((episode / 'episode.json').read_text(encoding='utf-8'))['human_recording']
    if recording['cameras'][0]['name'] != 'dynamicvla_opst_camera':
        raise ValueError('unexpected recording camera')
    relative_video = Path('videos') / mode / (row['actual_episode_seed'] + '.mp4')
    destination = out / relative_video
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(video, destination)
    save(out / 'data' / mode / (row['actual_episode_seed'] + '.json'), payload)
    reference = str(run.relative_to(run.parents[3])) + '/' + row['episode_dir']
    meta = dict(strict=row['task_success'] == 'True', pure_lift=False,
        target=frames[-1]['tgt'], attempts=int(row['rule_attempts']), switches=int(row['rule_target_changes']),
        episode_return=total, duration=duration, video=str(relative_video).replace('\\', '/'),
        reference=reference, video_sha256=sha(video), trajectory_sha256=sha(trajectory),
        model_sha256=sha(model_path), recording=recording)
    return meta, ws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--template', type=Path, default=Path(__file__).with_name('rule_v2_gallery_template.html'))
    args = parser.parse_args()
    if json.loads((args.formal/'status.json').read_text()).get('state') != 'complete':
        raise ValueError('cannot publish an incomplete formal run')
    args.output.mkdir(parents=True, exist_ok=False)
    definition = json.loads(args.workspace.read_text(encoding='utf-8'))
    page = args.template.read_text(encoding='utf-8')
    all_rows = {scene: {mode: read_cell(args.formal, mode, scene) for mode in MODES} for scene in CORE}
    summary = []
    for scene, modes in all_rows.items():
        for mode, rows in modes.items():
            rs = list(rows.values())
            summary.append(dict(scene=NAMES[scene], label=LABELS[mode], total=len(rs),
                first=sum(r['task_success']=='True' and r['_close_attempts']==1 for r in rs),
                success=sum(r['task_success']=='True' for r in rs),
                attempts=sum(int(r['rule_attempts']) for r in rs),
                never=sum(int(r['rule_attempts'])==0 for r in rs)))
    for mode in MODES:
        rs = [row for scene in CORE for row in all_rows[scene][mode].values()]
        summary.append(dict(scene='核心场景合计', label=LABELS[mode], total=len(rs),
            first=sum(r['task_success']=='True' and r['_close_attempts']==1 for r in rs),
            success=sum(r['task_success']=='True' for r in rs),
            attempts=sum(int(r['rule_attempts']) for r in rs),
            never=sum(int(r['rule_attempts'])==0 for r in rs)))
    for scene, modes in all_rows.items():
        seeds = pick_seeds(modes)
        for seed in seeds:
            if len({modes[m][seed]['scene_fingerprint'] for m in MODES}) != 1:
                raise ValueError(f'unpaired scene {scene}/{seed}')
        directory = args.output / scene; directory.mkdir()
        metadata = {mode: {} for mode in MODES}; workspaces = []
        for mode in MODES:
            for seed in seeds:
                metadata[mode][str(seed)], ws = convert(modes[mode][seed], mode, directory, definition)
                workspaces.append(ws)
        if any(w != workspaces[0] for w in workspaces):
            raise ValueError('workspace/camera differs across paired recordings')
        arms = [dict(id=m, label=LABELS[m], short=LABELS[m], total=50,
                     strict_count=sum(r['task_success']=='True' for r in modes[m].values())) for m in MODES]
        manifest = dict(scene=scene, scene_label=NAMES[scene], seeds=seeds,
                        arms=arms, episodes=metadata, summary=summary)
        save(directory/'manifest.json', manifest); save(directory/'workspace_3d.json', workspaces[0])
        options = ''.join(f'<option value="../{s}/index.html"'+(' selected' if s == scene else '')+f'>{NAMES[s]}</option>' for s in CORE)
        (directory/'index.html').write_text(page.replace('__SCENE_OPTIONS__', options), encoding='utf-8')
    (args.output/'index.html').write_text(f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url={CORE[0]}/index.html"><a href="{CORE[0]}/index.html">打开规则策略回放</a>', encoding='utf-8')


if __name__ == '__main__':
    main()
