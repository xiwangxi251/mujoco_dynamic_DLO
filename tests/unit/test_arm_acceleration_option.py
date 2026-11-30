import json
import sys
import numpy as np
import pytest
from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv
from panda_cable_grasp.rl import train


def test_enhanced_acceleration_ramp_reverse_reset_and_profile():
    env = VerticalDownRLCableGraspEnv(robot='nero',
        controller_profile='enhanced7_continuous_v1',
        scenario_names=('cable_two_wave_deformation_v1',),
        rl_config=RLConfig(arm_acceleration_limits_enabled=True))
    try:
        base = env.base_env
        for seed in (17, 18):
            env.reset(seed=seed)
            base.configure_controller_profile('enhanced7_continuous_v1')
            assert base.config.arm_acceleration_limit_enabled
            base.data.time = 1.
            dt = base.model.opt.timestep * base.config.frame_skip
            for sign in (1., 1., -1., -1.):
                previous = base._previous_arm_command_velocity.copy()
                command = base._last_applied_action.copy()
                command[:7] += sign * .05
                base._limit_robot_action(command)
                delta = base._previous_arm_command_velocity - previous
                assert np.all(np.abs(delta) <= base._arm_acceleration_limits * dt + 1e-10)
            env.reset(seed=seed)
            np.testing.assert_array_equal(base._previous_arm_command_velocity, np.zeros(7))
    finally:
        env.close()


def test_cli_reference_and_archived_missing_field(monkeypatch, tmp_path):
    reference = tmp_path / 'rl.json'
    reference.write_text(json.dumps({'rl_config': {'arm_acceleration_limits_enabled': True}}))
    monkeypatch.setattr(sys, 'argv', ['train', '--rl-config-file', str(reference)])
    assert train.rl_config_from_args(train.parse_args()).arm_acceleration_limits_enabled is True
    monkeypatch.setattr(sys, 'argv', ['train', '--rl-config-file', str(reference), '--no-arm-acceleration-limits'])
    assert train.rl_config_from_args(train.parse_args()).arm_acceleration_limits_enabled is False
    monkeypatch.setattr(sys, 'argv', ['train', '--arm-acceleration-limits'])
    assert train.rl_config_from_args(train.parse_args()).arm_acceleration_limits_enabled is True
    assert RLConfig().arm_acceleration_limits_enabled is None
    for bad in (1, 'true'):
        with pytest.raises(ValueError):
            RLConfig(arm_acceleration_limits_enabled=bad)
