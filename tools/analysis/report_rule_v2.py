"""Build a Chinese rule-v2 report from completed, recorded benchmark cells."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

CORE = ('cable_static_v1', 'cable_directed_motion_v1', 'cable_random_motion_v1',
        'cable_periodic_deformation_v1', 'cable_two_wave_deformation_v1', 'cable_combined_motion_v1')
OOD = ('ood_s4_length_low', 'ood_s4_length_high', 'ood_s4_stiffness_low',
       'ood_s4_stiffness_high', 'ood_s4_speed_low', 'ood_s4_speed_high')
NAMES = dict(zip(CORE + OOD, ('复杂静态', '复杂形状整体运动 L1', '随机整体运动',
    '周期形变', '双波形变', '形变＋整体运动', '长度低', '长度高', '刚度低', '刚度高', '速度低', '速度高')))


def count_close_attempts(gripper_actions):
    """Count open-to-closed requests using the PPO decoder's hysteresis."""
    attempts = 0
    closed = False
    for grip in gripper_actions:
        if grip <= -.35 and not closed:
            attempts += 1
            closed = True
        elif grip >= .35:
            closed = False
    return attempts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('formal', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gallery', required=True)
    args = parser.parse_args()
    status = json.loads((args.formal / 'status.json').read_text())
    if status.get('state') != 'complete':
        raise ValueError('formal evaluation is not complete')
    receipt = json.loads((args.formal / 'receipt.json').read_text())
    groups = {}
    for robot, mode, scene, count in receipt['plan']:
        cell = list(args.formal.glob(f'*_{robot}_{mode}_{scene}/run_*/episodes.csv'))
        if len(cell) != 1:
            raise ValueError(f'expected exactly one completed CSV for {robot}/{mode}/{scene}')
        csv_path = cell[0]
        rows = list(csv.DictReader(csv_path.open(encoding='utf-8', newline='')))
        if len(rows) != count or sorted(int(r['actual_episode_seed']) for r in rows) != list(range(20260804, 20260804 + count)):
            raise ValueError(f'invalid seed population in {csv_path}')
        times = []
        failures = Counter()
        for row in rows:
            path = csv_path.parent / row['trajectory']
            if not row['global_video'] or not (csv_path.parent / row['global_video']).is_file() or row['wrist_video']:
                raise ValueError(f'missing global video or unexpected wrist video: {csv_path}')
            with np.load(path, allow_pickle=False) as trajectory:
                times = trajectory['state_times']
                decision_times = trajectory['extra_decision_time']
                observation_times = trajectory['extra_grasp_observation_time']
                ids = trajectory['extra_target_body_id']
                changes = trajectory['extra_rule_target_changes']
                confirmed = trajectory['extra_confirmed_grasp_mask'].astype(bool)
                if (len(times) != len(ids) + 1 or
                    not np.allclose(decision_times, times[:-1]) or
                    not np.allclose(observation_times, times[1:]) or
                    not np.isfinite(trajectory['extra_target_position']).all() or
                    not np.isfinite(trajectory['extra_confirmed_grasp_positions'][confirmed]).all() or
                    not np.isfinite(trajectory['policy_actions']).all() or
                    not np.array_equal(np.diff(changes), np.diff(ids) != 0)):
                    raise ValueError(f'incomplete or misaligned decision trajectory: {path}')
                warm = decision_times < .8 - 1e-8
                if (np.count_nonzero(warm) != min(20, len(decision_times)) or
                    not np.all(trajectory['extra_controller_phase'][warm] == 'READY') or
                    not np.all(trajectory['extra_rule_raw_action'][warm] == 0)):
                    raise ValueError(f'warmup contract mismatch: {path}')
                close_attempts = count_close_attempts(trajectory['extra_rule_raw_action'][:, 4])
                row['_close_attempts'] = close_attempts
                mask = confirmed.any(axis=1)
                if row['task_success'] == 'True':
                    if not mask.any() or not close_attempts:
                        raise ValueError(f'success without recorded confirmed grasp: {path}')
                else:
                    failures[row['task_failure_type']] += 1
                if mask.any():
                    times.append(float(trajectory['extra_grasp_observation_time'][np.flatnonzero(mask)[0]]))
        success = sum(r['task_success'] == 'True' for r in rows)
        one_shot = sum(r['task_success'] == 'True' and r['_close_attempts'] == 1 for r in rows)
        groups[robot, mode, scene] = dict(n=count, success=success, one=one_shot,
            time=float(np.mean(times)) if times else None, time_n=len(times), failures=failures, rows=rows)
    for scene in CORE:
        cells = [groups['nero', mode, scene]['rows'] for mode in ('mid_immediate', 'geom_immediate', 'geom_timing')]
        fingerprints = [{int(r['actual_episode_seed']): r['scene_fingerprint'] for r in rows} for rows in cells]
        if not fingerprints[0] == fingerprints[1] == fingerprints[2]:
            raise ValueError(f'paired initial scene fingerprints differ: {scene}')

    def rate(k, field):
        cell = groups[k]
        return f"{cell[field]}/{cell['n']}（{100*cell[field]/cell['n']:.1f}%）"

    lines = ['# benchmark v2 规则策略：正式评测与消融', '',
        f"评测源码提交 `{receipt['source_commit']}`；资产保存 1 级，原始视频与轨迹位于 node130。",
        f"冻结原始 50 形状库 SHA-256：`{receipt['frozen_original_bank_sha256']}`；预烘焙库 SHA-256：`{receipt['baked_bank_sha256']}`。",
        '每场景种子从 20260804 开始；严格禁止缺失种子回退。控制 25 Hz、预热 0–0.80 s、6.3 s 上限；所有回合保留全局高清录像及原始轨迹。',
        'SR 是公共任务成功率；OSSR 是全部回合中成功且仅一次闭爪尝试的比例，闭爪次数由记录的 5D 夹爪动作及 ±0.35 滞回阈值逐步计算。Time-to-Grasp 为所有出现实测确认夹持的回合从仿真开始到首次确认的平均时间（含预热），括号中为样本数；无确认的回合不计入平均。',
        f'代表性配对录像：[统一画廊]({args.gallery})。', '', '## NERO：12 场景 geom_timing', '',
        '| 场景 | SR | OSSR | 首次确认夹持时间（均值，s） | 失败归因（回合数） |', '|---|---:|---:|---:|---|']
    for scene in CORE + OOD:
        key = ('nero', 'geom_timing', scene); c = groups[key]
        t = f"{c['time']:.3f}（n={c['time_n']}）" if c['time'] is not None else '—'
        failures = '、'.join(f'{name}: {n}' for name, n in sorted(c['failures'].items())) or '无'
        lines.append(f"| {NAMES[scene]}（`{scene}`） | {rate(key,'success')} | {rate(key,'one')} | {t} | {failures} |")
    lines += ['', '## NERO：核心场景三档消融', '', '| 场景 | 中点＋立即抓 SR / OSSR | 几何＋立即抓 SR / OSSR | 几何＋时机 SR / OSSR |', '|---|---|---|---|']
    for scene in CORE:
        cells = [('nero', mode, scene) for mode in ('mid_immediate','geom_immediate','geom_timing')]
        values = [rate(k, 'success') + ' / ' + rate(k, 'one') for k in cells]
        lines.append('| ' + NAMES[scene] + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '## Panda：核心场景 geom_timing', '', '| 场景 | SR | OSSR | 首次确认夹持时间（均值，s） |', '|---|---:|---:|---:|']
    for scene in CORE:
        key = ('panda', 'geom_timing', scene); c = groups[key]
        t = f"{c['time']:.3f}（n={c['time_n']}）" if c['time'] is not None else '—'
        lines.append(f"| {NAMES[scene]} | {rate(key,'success')} | {rate(key,'one')} | {t} |")
    lines += ['', '每个消融配对种子的初始场景指纹已逐项核对；Panda 与 NERO 使用各自机器人模型。数据按实际仿真结果汇总，未将新结果替换既有论文表。', '']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
