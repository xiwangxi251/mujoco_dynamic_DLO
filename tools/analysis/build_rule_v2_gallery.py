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

from report_rule_v2 import CORE, OOD, NAMES, count_close_attempts

MODES = ('mid_immediate', 'geom_immediate', 'geom_timing')
LABELS = {'mid_immediate': '中点＋立即抓', 'geom_immediate': '几何＋立即抓', 'geom_timing': '几何＋时机'}
OOD_PAIRS = (
    ('ood_s4_length', 'S4 OOD · 长度（低 vs 高）', 'ood_s4_length_low', '长度低（0.55–0.85×）', 'ood_s4_length_high', '长度高（1.15–1.50×）'),
    ('ood_s4_stiffness', 'S4 OOD · 刚度（低 vs 高）', 'ood_s4_stiffness_low', '刚度低', 'ood_s4_stiffness_high', '刚度高'),
    ('ood_s4_speed', 'S4 OOD · 速度（低 vs 高）', 'ood_s4_speed_low', '速度低（0.70×）', 'ood_s4_speed_high', '速度高（1.35×）'),
)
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


def pick_seeds(rows, keys=None):
    arm_keys = tuple(keys or rows.keys())
    first_key, last_key = arm_keys[0], arm_keys[-1]
    selected = []
    tests = [lambda v: all(v), lambda v: not any(v),
             lambda v: not v[0] and v[-1], lambda v: v[0] and not v[-1],
             lambda v: any(v), lambda v: not all(v)]
    common_seeds = sorted(set.intersection(*(set(rows[k]) for k in arm_keys)))
    for test in tests:
        for seed in common_seeds:
            flags = [rows[k][seed]['task_success'] == 'True' for k in arm_keys]
            if seed not in selected and test(flags):
                selected.append(seed)
                break
        if len(selected) == 4:
            break
    for seed in common_seeds:
        if len(selected) == 4:
            break
        if seed not in selected:
            selected.append(seed)
    if len(selected) != 4:
        raise ValueError(f'fewer than four paired episodes for {first_key}/{last_key}')
    return sorted(selected)


def read_cell(root, mode, scene, robot='nero', expected_count=50):
    matches = list(root.glob(f'*_{robot}_{mode}_{scene}/run_*/episodes.csv'))
    if len(matches) != 1:
        raise ValueError(f'missing completed cell: {robot}/{mode}/{scene}')
    file = matches[0]
    rows = list(csv.DictReader(file.open(encoding='utf-8', newline='')))
    if len(rows) != expected_count or sorted(int(r['actual_episode_seed']) for r in rows) != list(range(20260804, 20260804 + expected_count)):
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
            attempts=int(row['rule_attempts']), node_count=len(bodies))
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


def summary_row(scene_label, arm_label, rows):
    rs = list(rows)
    return dict(scene=scene_label, label=arm_label, total=len(rs),
                first=sum(r['task_success'] == 'True' and r['_close_attempts'] == 1 for r in rs),
                success=sum(r['task_success'] == 'True' for r in rs),
                attempts=sum(int(r['rule_attempts']) for r in rs),
                never=sum(int(r['rule_attempts']) == 0 for r in rs))


def build_scene_options(groups, active_slug):
    parts = []
    for group_label, items in groups:
        opts = ''.join(
            f'<option value="../{slug}/index.html"' + (' selected' if slug == active_slug else '') + f'>{label}</option>'
            for slug, label in items
        )
        parts.append(f'<optgroup label="{group_label}">{opts}</optgroup>')
    return ''.join(parts)


def cable_initial_state(row):
    """Extract cable-only state and material target, independent of robot body IDs."""
    run = row['run_dir']
    model = mujoco.MjModel.from_binary_path(str(run / row['compiled_model']))
    bodies = [i for i in range(model.nbody)
              if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('cableB')]
    root_joint = next(j for j in range(model.njnt) if model.jnt_bodyid[j] == bodies[0])
    with np.load(run / row['trajectory'], allow_pickle=False) as recorded:
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, recorded['states'][0], int(recorded['state_spec']))
        mujoco.mj_forward(model, data)
        return (data.qpos[model.jnt_qposadr[root_joint]:].copy(),
                data.qvel[model.jnt_dofadr[root_joint]:].copy(),
                data.xpos[bodies].copy(), bodies.index(int(row['target_body_id'])))


def verify_cross_robot_pair(first, second):
    """Check the actual initial cable state, not robot-dependent body-ID hashes."""
    fields = ('actual_episode_seed', 'scenario_name', 'initial_cable_dx', 'initial_cable_dy',
              'disturbance_phase', 'disturbance_spatial_phase', 'cable_length_scale',
              'cable_stiffness_scale', 'cable_damping_scale', 'cable_density_scale',
              'cable_friction_scale', 'rigid_motion_nominal_speed')
    for field in fields:
        if first[field] != second[field]:
            raise ValueError(f'cross-robot initial condition mismatch: {field}')
    a, b = cable_initial_state(first), cable_initial_state(second)
    if a[3] != b[3] or any(x.shape != y.shape or not np.allclose(x, y, atol=1e-9, rtol=0)
                           for x, y in zip(a[:3], b[:3], strict=True)):
        raise ValueError('cross-robot initial cable state or material target differs')


def publish_page(out_root, slug, scene_label, arm_specs, arm_rows, seeds, summary, summary_title,
                 definition, page_template, option_groups, fingerprint_field=None):
    if fingerprint_field:
        for seed in seeds:
            if fingerprint_field == 'cross_robot_initial_state':
                verify_cross_robot_pair(*(arm_rows[arm_id][seed] for arm_id, _ in arm_specs))
            else:
                fps = {arm_rows[arm_id][seed][fingerprint_field] for arm_id, _ in arm_specs}
                if len(fps) != 1:
                    raise ValueError(f'unpaired scene {slug}/{seed} ({fingerprint_field})')
    directory = out_root / slug
    directory.mkdir()
    metadata = {arm_id: {} for arm_id, _ in arm_specs}
    workspaces = []
    for arm_id, _ in arm_specs:
        for seed in seeds:
            metadata[arm_id][str(seed)], ws = convert(arm_rows[arm_id][seed], arm_id, directory, definition)
            workspaces.append(ws)
    if any(w != workspaces[0] for w in workspaces):
        raise ValueError(f'workspace/camera differs across paired recordings in {slug}')
    arms = [dict(id=arm_id, label=arm_label, short=arm_label, total=len(arm_rows[arm_id]),
                 strict_count=sum(r['task_success'] == 'True' for r in arm_rows[arm_id].values()))
            for arm_id, arm_label in arm_specs]
    manifest = dict(scene=slug, scene_label=scene_label, seeds=seeds,
                    arms=arms, episodes=metadata, summary=summary, summary_title=summary_title)
    save(directory / 'manifest.json', manifest)
    save(directory / 'workspace_3d.json', workspaces[0])
    options = build_scene_options(option_groups, slug)
    (directory / 'index.html').write_text(page_template.replace('__SCENE_OPTIONS__', options), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--template', type=Path, default=Path(__file__).with_name('rule_v2_gallery_template.html'))
    args = parser.parse_args()
    if json.loads((args.formal / 'status.json').read_text()).get('state') != 'complete':
        raise ValueError('cannot publish an incomplete formal run')
    args.output.mkdir(parents=True, exist_ok=False)
    definition = json.loads(args.workspace.read_text(encoding='utf-8'))
    page = args.template.read_text(encoding='utf-8')

    nero_core = {scene: {mode: read_cell(args.formal, mode, scene, robot='nero', expected_count=50) for mode in MODES} for scene in CORE}
    panda_core = {scene: read_cell(args.formal, 'geom_timing', scene, robot='panda', expected_count=20) for scene in CORE}
    nero_ood = {scene: read_cell(args.formal, 'geom_timing', scene, robot='nero', expected_count=50) for scene in OOD}

    core_summary = [summary_row(NAMES[scene], LABELS[mode], nero_core[scene][mode].values())
                    for scene in CORE for mode in MODES]
    core_summary.extend(
        summary_row('核心场景合计', LABELS[mode], [r for scene in CORE for r in nero_core[scene][mode].values()])
        for mode in MODES
    )

    panda_summary = []
    for scene in CORE:
        nero20 = {s: nero_core[scene]['geom_timing'][s] for s in range(20260804, 20260824)}
        panda_summary.append(summary_row(NAMES[scene], 'NERO 几何＋时机（20 种子）', nero20.values()))
        panda_summary.append(summary_row(NAMES[scene], 'Panda 几何＋时机（20 种子）', panda_core[scene].values()))
    panda_summary.append(summary_row('核心场景合计（20 种子）', 'NERO 几何＋时机',
        [nero_core[s]['geom_timing'][seed] for s in CORE for seed in range(20260804, 20260824)]))
    panda_summary.append(summary_row('核心场景合计（20 种子）', 'Panda 几何＋时机',
        [r for s in CORE for r in panda_core[s].values()]))

    ood_summary = [summary_row(NAMES[scene], 'NERO 几何＋时机', nero_ood[scene].values()) for scene in OOD]
    ood_summary.append(summary_row('S4 OOD 合计', 'NERO 几何＋时机', [r for s in OOD for r in nero_ood[s].values()]))

    option_groups = [
        ('NERO 核心 6 场景三档消融（50 种子）', [(s, f'NERO 消融 · {NAMES[s]}') for s in CORE]),
        ('Panda vs NERO 跨本体配对（20 种子）', [(f'panda_vs_nero_{s}', f'Panda vs NERO · {NAMES[s]}') for s in CORE]),
        ('NERO S4 OOD 三轴低/高对比（50 种子）', [(slug, title) for slug, title, *_ in OOD_PAIRS]),
    ]

    for scene in CORE:
        modes = nero_core[scene]
        seeds = pick_seeds(modes, MODES)
        publish_page(args.output, scene, f'NERO 消融 · {NAMES[scene]}',
                     [(m, LABELS[m]) for m in MODES], modes, seeds,
                     core_summary, 'NERO 6 个核心场景三档消融结果（50 种子）',
                     definition, page, option_groups, fingerprint_field='scene_fingerprint')

    for scene in CORE:
        paired = {
            'nero_geom_timing': {s: nero_core[scene]['geom_timing'][s] for s in range(20260804, 20260824)},
            'panda_geom_timing': panda_core[scene],
        }
        seeds = pick_seeds(paired, ('nero_geom_timing', 'panda_geom_timing'))
        publish_page(args.output, f'panda_vs_nero_{scene}', f'Panda vs NERO · {NAMES[scene]}',
                     [('nero_geom_timing', 'NERO 几何＋时机'), ('panda_geom_timing', 'Panda 几何＋时机')],
                     paired, seeds, panda_summary, 'Panda vs NERO 6 个核心场景配对结果（20 种子）',
                     definition, page, option_groups, fingerprint_field='cross_robot_initial_state')

    for slug, title, low_scene, low_label, high_scene, high_label in OOD_PAIRS:
        paired = {low_scene: nero_ood[low_scene], high_scene: nero_ood[high_scene]}
        seeds = pick_seeds(paired, (low_scene, high_scene))
        publish_page(args.output, slug, title,
                     [(low_scene, low_label), (high_scene, high_label)],
                     paired, seeds, ood_summary, 'NERO 6 个 S4 OOD 场景评测结果（50 种子）',
                     definition, page, option_groups, fingerprint_field=None)

    (args.output / 'index.html').write_text(
        f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url={CORE[0]}/index.html">'
        f'<a href="{CORE[0]}/index.html">打开规则策略回放</a>',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
