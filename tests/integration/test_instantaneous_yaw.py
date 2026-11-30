"""Decode current requests without historical yaw debt; preserve old manifests."""
from argparse import Namespace
from dataclasses import asdict
import json
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from panda_cable_grasp.env.control import solve_bounded_full6
from panda_cable_grasp.rl.environment import (
    RLConfig, VerticalDownRLCableGraspEnv, action_interface_version,
)
from panda_cable_grasp.rl.evaluate import evaluation_rl_config
from panda_cable_grasp.rl.resume_config import restored_action_values
from panda_cable_grasp.rl.train import rl_config_from_args


@pytest.fixture(params=['nero', 'panda'])
def env(request):
    value = VerticalDownRLCableGraspEnv(robot=request.param,
        controller_profile='enhanced7_continuous_v1',
        table_execution_guard_enabled=True, table_finger_collision_filter_enabled=False,
        scenario_names=('cable_two_wave_deformation_v1',), episode_seconds=.2)
    value.reset(seed=17)
    value.data.time = 1.
    yield value
    value.close()


def captured_twist(env, action):
    with patch('panda_cable_grasp.rl.environment.solve_bounded_full6',
               wraps=solve_bounded_full6) as solve:
        result = env._convert_action(np.array(action, dtype=float))
    assert np.all(np.isfinite(result))
    return np.r_[solve.call_args.args[1], solve.call_args.args[2]]


def test_current_action_has_no_yaw_history_and_keeps_tilt_feedback(env):
    # Hold the same real state while issuing requests: past yaw must not matter.
    positive = captured_twist(env, [0., 0., 0., .25, 0.])
    for _ in range(20):
        np.testing.assert_allclose(captured_twist(env, [0., 0., 0., .25, 0.]), positive)
    zero = captured_twist(env, [0., 0., 0., 0., 0.])
    negative = captured_twist(env, [0., 0., 0., -.25, 0.])
    assert positive[5] == pytest.approx(1.)
    assert zero[5] == pytest.approx(0., abs=1e-10)
    assert negative[5] == pytest.approx(-1.)
    np.testing.assert_allclose(positive[3:5], zero[3:5])
    np.testing.assert_allclose(negative[3:5], zero[3:5])


def test_full_action_range_and_tilt_correction(env):
    twist = captured_twist(env, [1., 1., 1., 0., 0.])
    assert np.linalg.norm(twist[:3]) == pytest.approx(.9)
    rotation = env._vertical_down_rotation()
    tilted = Rotation.from_rotvec([.1, 0., 0.]).as_matrix() @ rotation
    omega = env._instantaneous_yaw_velocity(tilted, .08, .02)
    np.testing.assert_allclose(omega, [-5., 0., 4.], atol=1e-10)
    # Exactly upside-down must also produce a finite transverse correction.
    inverted = Rotation.from_rotvec([np.pi, 0., 0.]).as_matrix() @ rotation
    correction = env._instantaneous_yaw_velocity(inverted, 0., .02)
    assert np.all(np.isfinite(correction))
    assert np.linalg.norm(correction) == pytest.approx(50*np.pi)
    assert correction[2] == pytest.approx(0., abs=1e-10)


def test_old_manifest_restores_original_scales_and_yaw(tmp_path):
    path = tmp_path / 'training_config.json'
    path.write_text(json.dumps({'rl_config': {'arm_velocity_limit_scale': 1.}}))
    restored = evaluation_rl_config(Namespace(model=tmp_path/'model.zip'))
    assert restored.translation_delta_scale == .010
    assert restored.yaw_delta_scale == .020
    assert restored.yaw_control_mode == 'accumulated_target'
    args = Namespace(resume=tmp_path/'model.zip', rl_config_file=None,
                     _resume_rl_config={}, target_reward_profile=None)
    config = rl_config_from_args(args)
    assert config.yaw_control_mode == 'accumulated_target'
    assert config.translation_delta_scale == .010 and config.yaw_delta_scale == .020
    fresh = RLConfig()
    path.write_text(json.dumps({'rl_config': asdict(fresh)}))
    assert evaluation_rl_config(Namespace(model=tmp_path/'model.zip')) == fresh
    assert action_interface_version('task_space_vertical_down', fresh) != \
        action_interface_version('task_space_vertical_down', restored)
    assert restored_action_values({'yaw_delta_scale': .04})['yaw_delta_scale'] == .04


def test_legacy_decoder_still_accumulates_target(env):
    from dataclasses import replace
    env.rl_config = replace(env.rl_config, yaw_control_mode='accumulated_target',
                            translation_delta_scale=.010, yaw_delta_scale=.020)
    a = captured_twist(env, [0., 0., 0., 1., 0.])
    b = captured_twist(env, [0., 0., 0., 1., 0.])
    assert b[5] > a[5]
    assert captured_twist(env, [0., 0., 0., 0., 0.])[5] > 0.


def test_short_physical_episode(env):
    # The scripted request sequence exercises decoding and all real substeps.
    env.data.time = 0.
    actions = [[.1, 0., 0., .05, 1.]]*3 + [[0., 0., 0., 0., 1.]]*3 \
        + [[-.1, 0., 0., -.05, -1.]]*4
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(np.array(action))
        assert np.all(np.isfinite(observation)) and np.isfinite(reward)
        assert np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel))
        assert info['yaw_control_mode'] == 'instantaneous'
        if terminated or truncated:
            break
    assert env.data.time >= .19
    assert env.base_env._table_execution_guard.steps >= 90


def test_invalid_yaw_contract_is_rejected():
    with pytest.raises(ValueError, match='yaw_control_mode'):
        RLConfig(yaw_control_mode='unknown')


def test_warm_start_rejects_old_yaw_contract_before_loading_weights(tmp_path):
    from panda_cable_grasp.rl.target_node import warm_start_policy
    checkpoint = tmp_path / 'old.zip'
    checkpoint.touch()
    (tmp_path / 'training_config.json').write_text(json.dumps({
        'action_mode': 'task_space_vertical_down',
        'rl_interface_version': action_interface_version('task_space_vertical_down'),
    }))
    attributes = dict(action_mode='task_space_vertical_down', rl_config=RLConfig())
    vector = Namespace(get_attr=lambda name: [attributes[name]])
    destination = Namespace(get_env=lambda: vector)
    with pytest.raises(ValueError, match='action interface differs'):
        warm_start_policy(destination, checkpoint)
