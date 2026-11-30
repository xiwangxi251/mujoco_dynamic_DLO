"""Real physics continues after substep conflicts; train/eval records agree."""
import csv
import json
from unittest.mock import patch
import numpy as np
import pytest
import mujoco

from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv
from panda_cable_grasp.env.recovery import RecoveryLog
from panda_cable_grasp.evaluation.control_recovery import RecoveryReportWriter, write_recovery_page


@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_conflict_after_partial_step_keeps_time_history_and_episode(robot):
    env = VerticalDownRLCableGraspEnv(robot=robot, control_pipeline='enhanced7_continuous_v1',
                                     scenario_names=('cable_static_v1',))
    try:
        env.reset(seed=17)
        base = env.base_env
        base.data.time = 1.
        env.step(np.zeros(5))
        guard = base._table_execution_guard
        original = guard.geometry.points
        calls, times, targets = [], [], []
        original_physics = base._physics_step
        def conflict():
            calls.append(float(base.data.time))
            if len(calls) >= 3:
                return [(0, .001, np.zeros(7), -.2)]
            return original()
        def physics():
            targets.append(base.data.ctrl[:7].copy())
            result = original_physics()
            times.append(base.data.time)
            return result
        start = base.data.time
        with patch.object(guard.geometry, 'points', conflict), patch.object(base, '_physics_step', physics):
            obs, reward, terminated, truncated, info = env.step(np.zeros(5))
        assert len(times) == base.config.frame_skip and base.data.time == pytest.approx(start+base.control_dt)
        assert not terminated and not truncated and not info['control_failure']
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert info['control_recovery_min_violation_steps'] == base.config.frame_skip - 2
        assert info['control_recovery_max_table_residual_m_s'] > 0.
        np.testing.assert_allclose(guard.position, targets[-1], atol=1e-12)
        assert np.isfinite(np.diff(targets, axis=0)/.002).all()
        assert not env.step(np.zeros(5))[3]
        env.reset(seed=18)
        assert not base.info()['control_recovery_used']
        assert not guard.recovering
    finally:
        env.close()


def test_csv_summary_resume_and_page_keep_recovery_distinct(tmp_path):
    log = RecoveryLog()
    log.observe('ik_feasible_backup', 1., 1.02, 'retry_recovered')
    report = RecoveryReportWriter(tmp_path)
    report.observe(log.info(), True, timesteps=20)
    report.close()
    report = RecoveryReportWriter(tmp_path)
    result = report.observe({}, False, timesteps=40)
    report.close()
    assert result['episodes'] == 2
    assert result['groups']['normal']['success_rate'] == 0.
    assert result['groups']['with_recovery']['success_rate'] == 1.
    with (tmp_path/'control_recovery_episodes.csv').open() as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 2
    assert rows[0]['control_recovery_ik_steps'] == '1'
    rows[0].update(global_video='one.mp4', wrist_video='two.mp4')
    write_recovery_page(tmp_path, [rows[0]])
    html = (tmp_path/'control_recovery.html').read_text(encoding='utf-8')
    assert 'one.mp4' in html and 'ik_feasible_backup' in html
    assert 'slider.oninput' in html and 'start_s<=t' in html
    assert json.loads((tmp_path/'control_recovery_summary.json').read_text()) == result


def test_invalid_ik_history_is_repaired_once_then_normal_solver_can_continue():
    env = VerticalDownRLCableGraspEnv(
        robot='nero', control_pipeline='enhanced7_continuous_v1',
        scenario_names=('cable_static_v1',),
        rl_config=RLConfig(
            arm_acceleration_limits_enabled=True,
            ik_acceleration_constraints_enabled=True,
        ),
    )
    try:
        env.reset(seed=17)
        env.data.time = 1.
        env.base_env._last_applied_action[:7] = 100.
        obs, reward, terminated, truncated, info = env.step(np.zeros(5))
        assert not terminated and not truncated
        assert info['control_recovery_reference_repairs'] == 1
        assert info['ik_solver_diagnostics']['old_reference'] == [100.]*7
        for _ in range(3):
            obs, reward, terminated, truncated, info = env.step(np.zeros(5))
            assert not terminated and not truncated
        assert info['control_recovery_reference_repairs'] == 1
        assert np.isfinite(obs).all() and np.isfinite(reward)
    finally:
        env.close()


class EvaluationRecoveryEnv(VerticalDownRLCableGraspEnv):
    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.data.time = 1.
        self.inject_once = True
        return observation, info

    def _convert_action(self, action):
        if self.inject_once:
            from panda_cable_grasp.env.control import IKSolveError
            self.inject_once = False
            raise IKSolveError('evaluation recovery smoke', {'test': True})
        return super()._convert_action(action)


class RecoveryWorkerEnv(EvaluationRecoveryEnv):
    def __init__(self):
        super().__init__(robot='nero', control_pipeline='enhanced7_continuous_v1',
                         scenario_names=('cable_static_v1',), episode_seconds=1.24)


def test_real_ppo_callback_reports_worker_recovery_without_early_episode_end(tmp_path):
    from stable_baselines3.common.vec_env import VecMonitor
    from panda_cable_grasp.rl.async_rollouts import FixedQuotaPPO, FixedQuotaVecEnv
    from panda_cable_grasp.rl.metrics import TrainingMetricsCallback
    raw = FixedQuotaVecEnv([RecoveryWorkerEnv, RecoveryWorkerEnv], start_method='spawn')
    env = VecMonitor(raw)
    try:
        model = FixedQuotaPPO('MlpPolicy', env, n_steps=8, batch_size=8, n_epochs=1,
                             policy_kwargs=dict(net_arch=[16,16]), device='cpu', seed=17)
        callback = TrainingMetricsCallback(tmp_path/'training_metrics.csv')
        model.learn(total_timesteps=16, callback=callback)
        assert model._n_updates == 1
        assert all(process.is_alive() for process in raw.processes)
    finally:
        env.close()
    summary = json.loads((tmp_path/'control_recovery_summary.json').read_text())
    assert summary['episodes'] == summary['affected_episodes'] == 2
    assert summary['counts']['ik_reference_repair'] == 2
    with (tmp_path/'training_metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(int(row['episode_length']) == 6 for row in rows)


@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_real_joint_motion_brakes_while_recovery_keeps_integrating(robot):
    env = VerticalDownRLCableGraspEnv(robot=robot, control_pipeline='enhanced7_continuous_v1',
                                     scenario_names=('cable_static_v1',))
    try:
        env.reset(seed=17)
        base = env.base_env
        env.data.time = 1.
        env.step(np.zeros(5))
        env.data.qvel[base.arm_dof_adr[0]] = .2
        mujoco.mj_forward(env.model, env.data)
        guard = base._table_execution_guard
        start = env.data.time
        with patch.object(guard.geometry, 'points', lambda:[(0,.001,np.zeros(7),-.2)]):
            for _ in range(5):
                _, reward, terminated, truncated, info = env.step(np.zeros(5))
                assert not terminated and not truncated and np.isfinite(reward)
        assert env.data.time == pytest.approx(start + 5 * base.control_dt)
        assert abs(env.data.qvel[base.arm_dof_adr[0]]) < .2
        assert info['control_recovery_min_violation_steps'] == 5 * base.config.frame_skip
    finally:
        env.close()


def test_train_and_video_evaluation_persist_complete_recovery_reports(tmp_path, monkeypatch):
    import sys
    import cv2
    from panda_cable_grasp.rl import train, evaluate
    monkeypatch.setattr(train, 'plot_training_curves', lambda *a, **k: None)
    first = tmp_path/'train'
    monkeypatch.setattr(sys, 'argv', ['train', '--output', str(first), '--workers', '2',
        '--n-steps', '2', '--batch-size', '2', '--n-epochs', '1', '--timesteps', '8',
        '--episode-seconds', '.04', '--training-scenarios', 'cable_static_v1',
        '--curriculum-stage-steps', '0'])
    train.main()
    training = json.loads((first/'control_recovery_summary.json').read_text())
    assert training['episodes'] > 0
    assert training['groups']['normal']['episodes'] == training['episodes']
    def evaluation_env(**kwargs):
        kwargs.pop('action_mode')
        return EvaluationRecoveryEnv(**kwargs)
    monkeypatch.setattr(evaluate, 'make_rl_env', evaluation_env)
    videos = tmp_path/'videos'
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--model', str(first/'final_model.zip'),
        '--headless', '--episodes', '2', '--episode-seconds', '1.16', '--scenario', 'cable_static_v1',
        '--video-dir', str(videos), '--video-fps', '10'])
    evaluate.main()
    output = next(videos.iterdir())
    manifest = json.loads((output/'run_manifest.json').read_text())
    summary = manifest['summary']['control_recovery']
    assert summary['episodes'] == 2 and summary['affected_episodes'] == 2
    assert summary['counts']['ik_reference_repair'] == 2
    assert (output/'control_recovery.html').is_file()
    with (output/'episodes.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert all(int(row['control_recovery_reference_repairs']) == 1 for row in rows)
    assert all(row['truncated'] == 'True' for row in rows)  # Only the normal episode time limit.
    for path in output.glob('*_states.npz'):
        with np.load(path) as trajectory:
            assert json.loads(str(trajectory['control_recovery_events_json']))
            assert len(trajectory['rewards']) == 4
    clips = list(output.glob('*.mp4'))
    assert len(clips) == 4
    for path in clips:
        capture = cv2.VideoCapture(str(path))
        ok, frame = capture.read()
        capture.release()
        assert ok and frame.shape[0] > 0
