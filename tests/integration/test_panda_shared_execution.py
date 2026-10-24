"""Robot adaptation contracts: same task, Panda geometry and native actuation."""
import json
import csv
import sys
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig, ROBOT_SPECS
from panda_cable_grasp.env.table_execution_guard import TableExecutionGuard
from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv
from panda_cable_grasp.rl.train import parse_args, make_configured_env, rl_config_from_args
from panda_cable_grasp.rl.workspace import WORKSPACE_SCENE_FAMILIES

PROFILE = 'enhanced7_continuous_v1'


@pytest.mark.parametrize('selector', [['--robot', 'panda'], ['--execution-profile', 'panda']])
def test_panda_shares_training_defaults(selector):
    with patch.object(sys, 'argv', ['train', *selector]):
        args = parse_args()
    assert args.robot == 'panda' and args.action_mode == 'task_space_vertical_down'
    assert args.controller_profile == PROFILE and args.table_execution_guard
    assert args.disable_table_finger_collision_filter and args.action_workspace
    assert args.rollout_ability_curriculum and args.ordinary_family_curriculum
    assert args.rollout_gate_profile == 'fast'
    assert args.timesteps == 20_000_000 and args.workers == 48
    assert args.eval_freq == args.eval_workers == 0
    assert tuple(args.training_scenario_names) == WORKSPACE_SCENE_FAMILIES['cable_x075_v1']
    assert rl_config_from_args(args).ordinary_reward_profile == 'session_height_v1'
    assert rl_config_from_args(args).arm_acceleration_limits_enabled is True
    assert rl_config_from_args(args).ik_acceleration_constraints_enabled is True
    assert rl_config_from_args(args).lift_only_mode_enabled is True


def test_panda_optional_ik_and_lift_only_modes_work_together():
    with patch.object(sys, 'argv', ['train', '--robot', 'panda',
                                    '--ik-acceleration-constraints', '--lift-only-mode']):
        args = parse_args()
    env = make_configured_env(args, seed=20260804,
                              scenario_names=('dev_static_x075_v1',))
    try:
        observation, info = env.reset(seed=20260804)
        assert info['ik_acceleration_constraints_enabled']
        assert info['lift_only_mode_enabled']
        for _ in range(60):
            observation, reward, _, _, info = env.step(np.array([.05, 0., -.1, .1, -1.]))
            assert np.isfinite(observation).all() and np.isfinite(reward)
        assert env.base_env._table_execution_guard.steps == 600
        assert info['tcp_orientation_error_rad'] < .1
    finally:
        env.close()


@pytest.fixture(scope='module')
def panda():
    env = VerticalDownRLCableGraspEnv(robot='panda', controller_profile=PROFILE,
        table_execution_guard_enabled=True, table_finger_collision_filter_enabled=False,
        rl_config=RLConfig(arm_acceleration_limits_enabled=True))
    yield env
    env.close()


def test_base_ready_pose_axes_and_native_actuation(panda):
    panda.reset(seed=71)
    b = panda.base_env
    legacy = CableGraspEnv(EnvConfig(robot='panda', controller_profile='legacy'))
    nero = CableGraspEnv(EnvConfig(robot='nero', controller_profile=PROFILE))
    try:
        np.testing.assert_allclose(b.data.xpos[b.model.body('link0').id], [.35, 0, 0], atol=1e-12)
        np.testing.assert_allclose(b.hand_position, nero.hand_position, atol=1e-8)
        r = panda._desired_hand_rotation
        np.testing.assert_allclose(r @ b.gripper_approach_axis_local, [0, 0, -1], atol=1e-10)
        np.testing.assert_allclose(r @ b.gripper_closing_axis_local, [0, 1, 0], atol=1e-6)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-10)
        assert np.linalg.det(r) == pytest.approx(1)
        for attr in ('actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange',
                     'actuator_ctrlrange', 'jnt_range', 'dof_damping'):
            np.testing.assert_array_equal(getattr(b.model, attr), getattr(legacy.model, attr))
        np.testing.assert_array_equal(b._arm_velocity_limits, legacy._arm_velocity_limits)
        assert b.config.arm_acceleration_limit_enabled and b._gravity_ff_enabled
        # Historical Panda models retain their original task frame and ready pose.
        np.testing.assert_allclose(legacy.data.xpos[legacy.model.body('link0').id], [0, 0, 0])
        np.testing.assert_array_equal(legacy.READY_ARM_QPOS, ROBOT_SPECS['panda'].ready_arm_qpos)
        before = b.model.actuator_gainprm.copy()
        b.configure_controller_profile(PROFILE)
        np.testing.assert_array_equal(b.model.actuator_gainprm, before)
        audit = panda.execution_configuration()
        assert audit['robot_execution_layout']['base_offset_m'] == [.35, 0., 0.]
        json.dumps(audit)
    finally:
        legacy.close()
        nero.close()


def test_panda_tcp_jacobian_and_gravity_match_physics(panda):
    panda.reset(seed=72)
    b = panda.base_env
    jp, _ = b._hand_jacobian()
    probe = mujoco.MjData(b.model)
    probe.qpos[:] = b.data.qpos
    for j, adr in enumerate(b.arm_qpos_adr):
        probe.qpos[adr] += 1e-7
        mujoco.mj_forward(b.model, probe)
        tcp = probe.xpos[b.hand_id] + probe.xmat[b.hand_id].reshape(3, 3) @ b.GRASP_CENTER_LOCAL
        np.testing.assert_allclose((tcp-b.hand_position)/1e-7, jp[:, b.arm_dof_adr[j]], atol=2e-7)
        probe.qpos[adr] -= 1e-7
    probe.qvel[:] = 0
    mujoco.mj_forward(b.model, probe)
    np.testing.assert_allclose(b._gravity_bias_for_qpos(probe.qpos),
                               probe.qfrc_bias[b.arm_dof_adr], atol=1e-10)


def test_panda_guard_includes_every_collision_pad_and_projects_only_targets(panda):
    panda.reset(seed=73)
    b = panda.base_env
    guard = TableExecutionGuard(b)
    monitored = {g for g, _ in guard.geometry.meshes}
    bodies = {b.hand_id, b.left_finger_id, b.right_finger_id, int(b.model.body_parentid[b.hand_id])}
    expected = {g for g in range(b.model.ngeom) if b.model.geom_bodyid[g] in bodies
                and (b.model.geom_contype[g] or b.model.geom_conaffinity[g])}
    assert monitored == expected and len(monitored) == 14
    assert sum(b.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in monitored) == 10
    qpos, qvel = b.data.qpos.copy(), b.data.qvel.copy()
    request = b.ready_ctrl.copy()
    request[0] -= .1
    normal = np.eye(7)[0]
    projected = guard.project(request, [(0, .002, normal, -.2)])
    assert projected[0] > request[0] and guard.feedback_steps == 1
    np.testing.assert_array_equal(b.data.qpos, qpos)
    np.testing.assert_array_equal(b.data.qvel, qvel)
    assert projected[7] == request[7]
    json.dumps(guard.summary())


@pytest.mark.parametrize('scenario', WORKSPACE_SCENE_FAMILIES['cable_x075_v1'])
def test_seven_scenes_ready_freeze_and_finite_steps(scenario):
    with patch.object(sys, 'argv', ['train', '--robot', 'panda']):
        args = parse_args()
    env = make_configured_env(args, seed=20260804, scenario_names=(scenario,))
    try:
        observation, info = env.reset(seed=20260804)
        assert observation.shape == (99,) and env.action_space.shape == (5,)
        assert info['scenario_name'] == scenario
        assert env.base_env._arm_motion_start_time() == pytest.approx(.82)
        desired = env._desired_hand_rotation.copy()
        for _ in range(41):
            observation, reward, _, _, info = env.step(np.array([1., -1., 1., 1., -1.]))
            assert np.isfinite(observation).all() and np.isfinite(reward)
            assert not env._gripper_closed
            np.testing.assert_allclose(env._desired_hand_rotation, desired, atol=1e-12)
        assert env.base_env.finger_aperture > .075
        for _ in range(14):
            observation, reward, _, _, info = env.step(np.array([.05, 0., -.1, .1, -1.]))
            assert np.isfinite(observation).all() and np.isfinite(reward)
        assert env._gripper_closed
        assert info['table_execution_guard']['guard_steps'] == 550
        assert not info['table_finger_collision_avoidance_enabled']
        assert info['tcp_orientation_error_rad'] < .1
        env.reset(seed=20260804)
        assert env._last_ik_task_residual == 0
        np.testing.assert_array_equal(env._last_ik_target_position, env.base_env.hand_position)
    finally:
        env.close()


def test_panda_spawned_ppo_updates_save_and_resume(tmp_path, monkeypatch):
    from panda_cable_grasp.rl import train
    from panda_cable_grasp.rl.async_rollouts import FixedQuotaPPO
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    def forbidden(*args, **kwargs):
        raise AssertionError('Independent evaluation must remain disabled')

    monkeypatch.setattr(train, 'make_eval_worker', forbidden)
    monkeypatch.setattr(train, 'plot_training_curves', lambda *a, **k: None)
    common = ['--workers', '2', '--torch-threads', '1', '--n-steps', '128',
              '--batch-size', '128', '--n-epochs', '2', '--episode-seconds', '1.2',
              '--timesteps', '512']
    first = tmp_path / 'first'
    monkeypatch.setattr(sys, 'argv', ['train', '--robot', 'panda', '--output', str(first), *common])
    train.main()
    second = tmp_path / 'resumed'
    monkeypatch.setattr(sys, 'argv', ['train', '--resume', str(first/'final_model.zip'),
                                    '--output', str(second), *common])
    train.main()
    for output, expected_samples in ((first, 512), (second, 1024)):
        config = json.loads((output/'training_config.json').read_text())
        assert config['robot'] == 'panda' and config['controller_profile'] == PROFILE
        assert config['robot_execution_layout']['base_offset_m'] == [.35, 0., 0.]
        assert config['arm_acceleration_limit_enabled']
        assert config['actual_eval_workers'] == config['eval_freq'] == 0
        assert config['rollout_ability_curriculum'] and config['rollout_gate_profile'] == 'fast'
        model = FixedQuotaPPO.load(output/'final_model.zip', device='cpu')
        assert model.num_timesteps == expected_samples and model._n_updates >= 4
        assert all(np.isfinite(p.detach().numpy()).all() for p in model.policy.parameters())
        with (output/'training_metrics.csv').open(newline='') as source:
            episodes = list(csv.DictReader(source))
        assert len(episodes) >= 8
        events = list((output/'tensorboard').glob('**/events.out.tfevents.*'))
        assert events
        for event in events:
            accumulator = EventAccumulator(str(event)).Reload()
            assert 'control/tcp_rot_error_rad_mean' in accumulator.Tags()['scalars']
        with patch.object(sys, 'argv', ['train', '--resume', str(output/'final_model.zip'), *common]):
            args = parse_args()
        env = make_configured_env(args, seed=73, scenario_names=(args.training_scenario_names[0],))
        try:
            obs, _ = env.reset(seed=73)
            action, _ = model.predict(obs, deterministic=True)
            assert action.shape == (5,) and np.isfinite(action).all()
            assert env.base_env.robot_execution_layout() == config['robot_execution_layout']
        finally:
            env.close()


def test_replay_remapping_requires_material_identity_and_same_timing():
    from panda_cable_grasp.env.replay_bank import ReplayBank
    bank = ReplayBank.__new__(ReplayBank)
    bank.positions_xy = np.zeros((1, 2, 3, 2))
    bank.cable_ids = np.array([11, 12, 13])
    bank.control_dt = .02
    target_ids = np.array([12, 13, 14])
    with pytest.raises(ValueError):
        bank.check_compatible(target_ids, .02)
    names = ('cable_B_first', 'cable_B_1', 'cable_B_last')
    bank.check_compatible(target_ids, .02, node_names=names, bank_node_names=names)
    with pytest.raises(ValueError):
        bank.check_compatible(target_ids, .02, node_names=names, bank_node_names=names[::-1])
    with pytest.raises(ValueError):
        bank.check_compatible(target_ids, .04, node_names=names, bank_node_names=names)
