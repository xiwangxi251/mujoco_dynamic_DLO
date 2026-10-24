"""Real environments and spawned vector workers survive typed IK failures."""
import csv
import json
from unittest.mock import patch

import numpy as np
import pytest
from stable_baselines3.common.vec_env import VecMonitor

from panda_cable_grasp.env.control import IKSolveError
from panda_cable_grasp.rl.async_rollouts import FixedQuotaVecEnv
from panda_cable_grasp.rl.environment import VerticalDownRLCableGraspEnv


ACTION = np.array([.5, .2, -.2, .3, 1.])


def fail_solver(*args, **kwargs):
    raise IKSolveError('injected unrecoverable IK failure', {'status': 'failed', 'test': True})


@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_failure_truncates_without_physics_reward_or_command_history_change(robot):
    env = VerticalDownRLCableGraspEnv(robot=robot, control_pipeline='enhanced7_continuous_v1',
        scenario_names=('dev_static_x075_v1',))
    try:
        env.reset(seed=17)
        base = env.base_env
        base.data.time = 1.
        qpos, qvel, ctrl = base.data.qpos.copy(), base.data.qvel.copy(), base.data.ctrl.copy()
        history = base._last_applied_action.copy()
        velocity = base._previous_arm_command_velocity.copy()
        total_return = env._episode_return
        with patch('panda_cable_grasp.rl.environment.solve_bounded_full6', fail_solver):
            obs, reward, terminated, truncated, info = env.step(ACTION)
        assert np.isfinite(obs).all() and env.observation_space.contains(obs)
        assert reward == 0. and not terminated and truncated
        assert info['termination_reason'] == 'ik_control_failure'
        assert info['control_failure'] and not info['success'] and not info['task_success']
        assert not info['physics_advanced'] and base.data.time == 1.
        assert info['episode_return'] == total_return
        for actual, expected in ((base.data.qpos, qpos), (base.data.qvel, qvel),
                (base.data.ctrl, ctrl), (base._last_applied_action, history),
                (base._previous_arm_command_velocity, velocity)):
            np.testing.assert_array_equal(actual, expected)
        failure = json.loads(info['control_failure_diagnostics_json'])
        assert failure['solver']['test'] and failure['qpos'] == qpos.tolist()
        with pytest.raises(RuntimeError, match='reset'):
            env.step(ACTION)
        _, reset_info = env.reset(seed=18)
        assert not reset_info['control_failure']
        assert json.loads(reset_info['control_failure_diagnostics_json']) == {}
        assert not env.step(ACTION)[4]['control_failure']
    finally:
        env.close()


def test_feasible_unconverged_command_executes_and_is_logged():
    from types import SimpleNamespace
    env = VerticalDownRLCableGraspEnv(robot='nero', control_pipeline='enhanced7_continuous_v1',
        scenario_names=('dev_static_x075_v1',))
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
        scenario_names=('dev_static_x075_v1',))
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
            scenario_names=('dev_static_x075_v1',))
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


def test_spawned_training_worker_autoresets_and_persists_failure(tmp_path):
    raw = FixedQuotaVecEnv([FailOnceEnv], start_method='spawn')
    env = VecMonitor(raw, filename=str(tmp_path/'monitor.csv'), info_keywords=(
        'control_failure', 'ik_solver_recoveries', 'ik_solver_last_recovery_json',
        'control_failure_diagnostics_json'))
    try:
        env.reset()
        pid = raw.processes[0].pid
        obs, rewards, dones, infos = env.step(ACTION[None, :])
        assert dones[0] and infos[0]['control_failure']
        assert infos[0]['TimeLimit.truncated']
        assert np.isfinite(infos[0]['terminal_observation']).all()
        assert not raw.reset_infos[0]['control_failure']
        obs, rewards, dones, infos = env.step(ACTION[None, :])
        assert np.isfinite(obs).all() and np.isfinite(rewards).all()
        assert not infos[0]['control_failure']
        assert raw.processes[0].is_alive() and raw.processes[0].pid == pid
    finally:
        env.close()
    with (tmp_path/'monitor.csv').open(encoding='utf-8') as stream:
        next(stream)  # Monitor metadata comment.
        rows = list(csv.DictReader(stream))
    assert rows[0]['control_failure'] == 'True'
    assert json.loads(rows[0]['control_failure_diagnostics_json'])['solver']['test']
