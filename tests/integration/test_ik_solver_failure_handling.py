"""Real environments and spawned vector workers survive typed IK failures."""
import csv
import json
from unittest.mock import patch

import numpy as np
import pytest
from stable_baselines3.common.vec_env import VecMonitor

from panda_cable_grasp.env.control import IKSolveError
from panda_cable_grasp.env.recovery import RECOVERY_FIELDS
from panda_cable_grasp.rl.async_rollouts import FixedQuotaVecEnv
from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv


ACTION = np.array([.5, .2, -.2, .3, 1.])


def fail_solver(*args, **kwargs):
    raise IKSolveError('injected unrecoverable IK failure', {'status': 'failed', 'test': True})


@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_failure_continues_physics_normal_reward_and_records_recovery(robot):
    env = VerticalDownRLCableGraspEnv(robot=robot, control_pipeline='enhanced7_continuous_v1',
        scenario_names=('cable_two_wave_deformation_v1',))
    try:
        env.reset(seed=17)
        base = env.base_env
        base.data.time = 1.
        total_return = env._episode_return
        with patch('panda_cable_grasp.rl.environment.solve_bounded_full6', fail_solver):
            for _ in range(3):
                before = base.data.time
                obs, reward, terminated, truncated, info = env.step(ACTION)
                assert not terminated and not truncated
                assert base.data.time == pytest.approx(before+base.control_dt)
                assert np.isfinite(reward)
                total_return += reward
        assert np.isfinite(obs).all() and env.observation_space.contains(obs)
        assert not info['control_failure']
        assert info['episode_return'] == pytest.approx(total_return)
        assert info['control_recovery_reference_repairs'] == 3
        assert info['control_recovery_execution_steps'] == 3 * base.config.frame_skip
        assert info['control_recovery_seconds'] == pytest.approx(3 * base.control_dt)
        failure = json.loads(info['ik_solver_last_recovery_json'])
        assert failure['solver']['test']
        assert env.step(ACTION)[3] is False  # No reset needed after recovery.
        _, reset_info = env.reset(seed=18)
        assert not reset_info['control_failure']
        assert not reset_info['control_recovery_used']
        assert not env.step(ACTION)[4]['control_failure']
    finally:
        env.close()


def test_feasible_unconverged_command_executes_and_is_logged():
    from types import SimpleNamespace
    env = VerticalDownRLCableGraspEnv(robot='nero', control_pipeline='enhanced7_continuous_v1',
        scenario_names=('cable_two_wave_deformation_v1',),
        rl_config=RLConfig(arm_acceleration_limits_enabled=True,
                           ik_acceleration_constraints_enabled=True,
                           ik_acceleration_constraint_mode='soft'))
    try:
        env.reset(seed=17)
        env.base_env.data.time = 1.
        with patch('panda_cable_grasp.env.control.minimize', lambda f, x, **kw:
                SimpleNamespace(success=False, message='injected nonconvergence', x=x.copy())):
            _, _, _, _, info = env.step(ACTION)
        assert env.base_env.data.time > 1.
        assert not info['control_failure']
        assert info['ik_solver_recoveries'] == 1
        assert json.loads(info['ik_solver_last_recovery_json'])['status'] == 'accepted_feasible_iterate'
    finally:
        env.close()


def test_unrelated_runtime_error_is_not_hidden():
    env = VerticalDownRLCableGraspEnv(robot='nero', control_pipeline='enhanced7_continuous_v1',
        scenario_names=('cable_two_wave_deformation_v1',))
    try:
        env.reset(seed=17)
        env.base_env.data.time = 1.
        with patch('panda_cable_grasp.rl.environment.solve_bounded_full6',
                side_effect=RuntimeError('unrelated defect')):
            with pytest.raises(RuntimeError, match='unrelated defect'):
                env.step(ACTION)
    finally:
        env.close()


class FailOnceEnv(VerticalDownRLCableGraspEnv):
    def __init__(self):
        super().__init__(robot='nero', control_pipeline='enhanced7_continuous_v1',
            scenario_names=('cable_two_wave_deformation_v1',), episode_seconds=1.12)
        self.inject_once = True

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.base_env.data.time = 1.
        return observation, info

    def _convert_action(self, action):
        if self.inject_once:
            self.inject_once = False
            with patch('panda_cable_grasp.rl.environment.solve_bounded_full6', fail_solver):
                return super()._convert_action(action)
        return super()._convert_action(action)


def test_spawned_training_worker_continues_same_episode_and_persists_recovery(tmp_path):
    raw = FixedQuotaVecEnv([FailOnceEnv], start_method='spawn')
    env = VecMonitor(raw, filename=str(tmp_path/'monitor.csv'), info_keywords=(
        'control_failure', 'ik_solver_recoveries', 'ik_solver_last_recovery_json',
        'control_failure_diagnostics_json', *RECOVERY_FIELDS))
    try:
        env.reset()
        pid = raw.processes[0].pid
        obs, rewards, dones, infos = env.step(ACTION[None, :])
        assert not dones[0] and not infos[0]['control_failure']
        assert infos[0]['control_recovery_reference_repairs'] == 1
        assert 'terminal_observation' not in infos[0]
        obs, rewards, dones, infos = env.step(ACTION[None, :])
        assert np.isfinite(obs).all() and np.isfinite(rewards).all()
        assert not infos[0]['control_failure']
        assert raw.processes[0].is_alive() and raw.processes[0].pid == pid
        for _ in range(10):
            if dones[0]: break
            obs, rewards, dones, infos = env.step(ACTION[None, :])
        assert dones[0] and not infos[0]['control_failure']
    finally:
        env.close()
    with (tmp_path/'monitor.csv').open(encoding='utf-8') as stream:
        next(stream)  # Monitor metadata comment.
        rows = list(csv.DictReader(stream))
    assert rows[0]['control_failure'] == 'False'
    assert rows[0]['control_recovery_reference_repairs'] == '1'
    assert len(json.loads(rows[0]['control_recovery_events_json'])) > 0
