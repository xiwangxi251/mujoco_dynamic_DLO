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
FAILURES = {
    'never_bilateral_candidate': '未形成双侧夹持候选',
    'bilateral_not_confirmed': '双侧接触未确认',
    'active_open_after_confirmed_grasp': '确认后主动张爪',
    'physical_slip_after_confirmed_grasp': '确认后物理滑脱',
    'open_during_contact_loss_after_confirmed_grasp': '确认后接触丢失期间张爪',
    'confirmed_grasp_but_no_task_success': '已确认夹持但未达任务成功',
}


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
        success_without_confirmation = 0
        for row in rows:
            path = csv_path.parent / row['trajectory']
            if not row['global_video'] or not (csv_path.parent / row['global_video']).is_file() or row['wrist_video']:
                raise ValueError(f'missing global video or unexpected wrist video: {csv_path}')
            with np.load(path, allow_pickle=False) as trajectory:
                state_times = trajectory['state_times']
                decision_times = trajectory['extra_decision_time']
                observation_times = trajectory['extra_grasp_observation_time']
                ids = trajectory['extra_target_body_id']
                changes = trajectory['extra_rule_target_changes']
                confirmed = trajectory['extra_confirmed_grasp_mask'].astype(bool)
                if (len(state_times) != len(ids) + 1 or
                    not np.allclose(decision_times, state_times[:-1]) or
                    not np.allclose(observation_times, state_times[1:]) or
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
                    success_without_confirmation += int(not mask.any())
                else:
                    failures[row['task_failure_type']] += 1
                if mask.any():
                    times.append(float(trajectory['extra_grasp_observation_time'][np.flatnonzero(mask)[0]]))
        success = sum(r['task_success'] == 'True' for r in rows)
        one_shot = sum(r['task_success'] == 'True' and r['_close_attempts'] == 1 for r in rows)
        groups[robot, mode, scene] = dict(n=count, success=success, one=one_shot,
            time=float(np.mean(times)) if times else None, time_n=len(times),
            success_without_confirmation=success_without_confirmation, failures=failures, rows=rows)
    for scene in CORE:
        cells = [groups['nero', mode, scene]['rows'] for mode in ('mid_immediate', 'geom_immediate', 'geom_timing')]
        fingerprints = [{int(r['actual_episode_seed']): r['scene_fingerprint'] for r in rows} for rows in cells]
        if not fingerprints[0] == fingerprints[1] == fingerprints[2]:
            raise ValueError(f'paired initial scene fingerprints differ: {scene}')

    def rate(k, field):
        cell = groups[k]
        return f"{cell[field]}/{cell['n']}（{100*cell[field]/cell['n']:.1f}%）"

    def aggregate(robot, mode, scenes, field):
        return sum(groups[robot, mode, scene][field] for scene in scenes)

    core_scores = [aggregate('nero', mode, CORE, 'success') for mode in ('mid_immediate', 'geom_immediate', 'geom_timing')]
    ood_successes = aggregate('nero', 'geom_timing', OOD, 'success')
    panda_successes = aggregate('panda', 'geom_timing', CORE, 'success')
    lines = ['# benchmark v2 规则策略：正式评测与消融', '',
        f"评测源码提交 `{receipt['source_commit']}`；资产保存 1 级，原始视频与轨迹位于 node130。",
        f"冻结原始 50 形状库 SHA-256：`{receipt['frozen_original_bank_sha256']}`；在 node130 使用该原库与冻结代码的标准烘焙器生成预烘焙库，其 SHA-256：`{receipt['baked_bank_sha256']}`。",
        '每场景种子从 20260804 开始；严格禁止缺失种子回退。NERO 主评测 12×50，NERO 两档消融各 6×50，Panda 6×20，共 1320 回合。',
        '控制 25 Hz、预热 0–0.80 s、6.3 s 上限；五阶段执行器使用竖直向下 5D 解码和 enhanced7 护栏。所有回合保留具名全局相机原生 1280×960、50 fps 的录像及原始轨迹。',
        '几何选点采用沿线至少 0.10 m 的非局部净空、几何代价、工作区掩码和 0.015 代价阈值滞回；时机规则使用净空阈值 0.04307924 m、切向角速度阈值 3.02971838 rad/s 与进入工作区后 2 s 超时。25 Hz 采样时角速度窗口按实际时间计算，离散步长可使窗口超过 0.10 s。',
        'SR 是公共任务成功率；OSSR 是全部回合中成功且仅一次闭爪尝试的比例，闭爪次数由记录的 5D 夹爪动作及 ±0.35 滞回阈值逐步计算。Time-to-Grasp 为所有出现实测确认夹持的回合从仿真开始到首次确认的平均时间（含预热），括号中为样本数；无确认的回合不计入平均。',
        '策略目标以轨迹内逐步记录的策略目标为准；环境用于配对的中点字段不代表每步策略选点。夹持点来自独立确认的接触记录，决策和夹持观测分别使用记录时间戳。',
        f"原始运行及逐回合文件：`{args.formal}`；来源归档 SHA-256：`{receipt['source_tar_sha256']}`。",
        f'代表性配对录像：[统一画廊]({args.gallery})。', '',
        '## 主要观察', '',
        f"- NERO 六个核心场景中，中点＋立即抓、几何＋立即抓、几何＋时机分别成功 {core_scores[0]}/300（{core_scores[0]/3:.1f}%）、{core_scores[1]}/300（{core_scores[1]/3:.1f}%）和 {core_scores[2]}/300（{core_scores[2]/3:.1f}%）。各场景变化并不一致，详见消融表。",
        f"- NERO 六个 S4 OOD 场景的几何＋时机合计成功 {ood_successes}/300（{ood_successes/3:.1f}%）；Panda 六个核心场景合计成功 {panda_successes}/120（{panda_successes/1.2:.1f}%）。这些是描述性结果，不代表显著性检验。",
        '', '## NERO：12 场景 geom_timing', '',
        '| 场景 | SR | OSSR | 首次确认夹持时间（均值，s） | 失败归因（回合数） |', '|---|---:|---:|---:|---|']
    for scene in CORE + OOD:
        key = ('nero', 'geom_timing', scene); c = groups[key]
        t = f"{c['time']:.3f}（n={c['time_n']}）" if c['time'] is not None else '—'
        failures = '、'.join(f'{FAILURES.get(name, name)}: {n}' for name, n in sorted(c['failures'].items())) or '无'
        lines.append(f"| {NAMES[scene]}（`{scene}`） | {rate(key,'success')} | {rate(key,'one')} | {t} | {failures} |")
    lines += ['', '## NERO：核心场景三档消融', '', '| 场景 | 中点＋立即抓 SR / OSSR | 几何＋立即抓 SR / OSSR | 几何＋时机 SR / OSSR |', '|---|---|---|---|']
    for scene in CORE:
        cells = [('nero', mode, scene) for mode in ('mid_immediate','geom_immediate','geom_timing')]
        values = [rate(k, 'success') + ' / ' + rate(k, 'one') for k in cells]
        lines.append('| ' + NAMES[scene] + ' | ' + ' | '.join(values) + ' |')
    lines += ['', '## Panda：核心场景 geom_timing', '',
              'NERO 对照只取与 Panda 相同的前 20 个种子（20260804–20260823）。', '',
              '| 场景 | NERO 配对 20：SR / OSSR | Panda：SR / OSSR | Panda 首次确认夹持时间（均值，s） |', '|---|---|---|---:|']
    for scene in CORE:
        key = ('panda', 'geom_timing', scene); c = groups[key]
        nero = [r for r in groups['nero', 'geom_timing', scene]['rows'] if int(r['actual_episode_seed']) < 20260824]
        if len(nero) != 20:
            raise ValueError(f'missing paired NERO seeds: {scene}')
        n_sr = sum(r['task_success'] == 'True' for r in nero)
        n_one = sum(r['task_success'] == 'True' and r['_close_attempts'] == 1 for r in nero)
        nero_pair = f'{n_sr}/20（{5*n_sr:.1f}%） / {n_one}/20（{5*n_one:.1f}%）'
        t = f"{c['time']:.3f}（n={c['time_n']}）" if c['time'] is not None else '—'
        lines.append(f"| {NAMES[scene]} | {nero_pair} | {rate(key,'success')} / {rate(key,'one')} | {t} |")
    warnings = sum(p.read_text(encoding='utf-8', errors='replace').count('RuntimeWarning: Values in x were outside bounds')
                   for p in (args.formal/'logs').glob('*.log'))
    unconfirmed = sum(c['success_without_confirmation'] for c in groups.values())
    lines += ['', '每个消融配对种子的初始场景指纹已逐项核对；Panda 与 NERO 使用各自机器人模型。数据按实际仿真结果汇总，未将新结果替换既有论文表。',
              f'公共抬升几何判据不要求确认夹持；全部单元中有 {unconfirmed} 个成功回合没有逐步确认夹持记录，这些回合保留为 SR 成功，不计入首次确认夹持时间均值。',
              f'SciPy SLSQP 在评测日志中记录了 {warnings} 条迭代点越界后裁剪的 RuntimeWarning；各单元运行结果和控制恢复事件分别保留，不能将该警告数等同于回合失败数。', '']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
