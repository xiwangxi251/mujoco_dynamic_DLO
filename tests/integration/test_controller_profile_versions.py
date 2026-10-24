"""Named controllers isolate archived execution from the new default stack."""
import argparse
from unittest.mock import patch

import numpy as np
import pytest

from panda_cable_grasp.env.control import DEFAULT_CONTROLLER_PROFILE, add_controller_arguments
from panda_cable_grasp.env.environment import (
    CableGraspEnv, EnvConfig, NERO_AMPLIFIED_KP, NERO_AMPLIFIED_KD,
    NERO_REFERENCE_KP, NERO_REFERENCE_KD,
)
from panda_cable_grasp.env.execution_reference import ContinuousExecutionGuard
from panda_cable_grasp.env.table_execution_guard import TableExecutionGuard
from panda_cable_grasp.rl.environment import VerticalDownRLCableGraspEnv
from panda_cable_grasp.rl.train import parse_args, rl_config_from_args

OLD = 'enhanced6_bounded_dls_v1'
NEW = 'enhanced7_continuous_v1'


def test_default_and_explicit_cli_profiles():
    parser = argparse.ArgumentParser()
    add_controller_arguments(parser)
    assert DEFAULT_CONTROLLER_PROFILE == EnvConfig().controller_profile == NEW
    assert parser.parse_args([]).controller_profile == NEW
    assert parser.parse_args(['--controller-profile', OLD]).controller_profile == OLD
    assert parser.parse_args(['--controller-profile', 'legacy']).controller_profile == 'legacy'


@pytest.mark.parametrize('robot', ['nero', 'panda'])
@pytest.mark.parametrize('profile', [OLD, NEW])
def test_profile_selects_whole_execution_contract(robot, profile):
    env = VerticalDownRLCableGraspEnv(robot=robot, controller_profile=profile,
        scenario_names=('dev_static_x075_v1',), table_execution_guard_enabled=True)
    try:
        env.reset(seed=20283215)
        base = env.base_env
        modern = profile == NEW
        assert base._uses_continuous_execution_reference() is modern
        assert env.rl_config.yaw_control_mode == ('instantaneous' if modern else 'accumulated_target')
        assert env.rl_config.translation_delta_scale == (.018 if modern else .010)
        assert env.rl_config.ik_acceleration_constraints_enabled is modern
        if robot == 'nero':
            ids = base.arm_actuator_ids
            np.testing.assert_array_equal(base.model.actuator_gainprm[ids, 0],
                                          NERO_REFERENCE_KP if modern else NERO_AMPLIFIED_KP)
            np.testing.assert_array_equal(-base.model.actuator_biasprm[ids, 2],
                                          NERO_REFERENCE_KD if modern else NERO_AMPLIFIED_KD)
        base.data.time = 1.
        env.step(np.array([.2, -.1, .1, .2, 1.]))
        assert base._last_arm_command_execution_mode == ('ik_checked' if modern else 'common_limiter')
        assert type(base._table_execution_guard) is (ContinuousExecutionGuard if modern else TableExecutionGuard)
    finally:
        env.close()


@pytest.mark.parametrize('robot', ['nero', 'panda'])
@pytest.mark.parametrize('profile', [OLD, NEW])
def test_fresh_training_uses_selected_action_and_ik_defaults(robot, profile):
    with patch('sys.argv', ['train', '--robot', robot, '--controller-profile', profile]):
        args = parse_args()
    config = rl_config_from_args(args)
    modern = profile == NEW
    assert args.controller_profile == profile
    assert config.yaw_control_mode == ('instantaneous' if modern else 'accumulated_target')
    assert config.ik_acceleration_constraints_enabled is modern
    assert config.ik_acceleration_constraint_mode == ('soft' if modern else 'hard')


def test_panda_actuation_is_identical_across_enhanced_versions():
    old = CableGraspEnv(EnvConfig(robot='panda', controller_profile=OLD))
    new = CableGraspEnv(EnvConfig(robot='panda', controller_profile=NEW))
    try:
        for name in ('actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange', 'body_mass'):
            np.testing.assert_array_equal(getattr(old.model, name), getattr(new.model, name))
        np.testing.assert_array_equal(old.ready_ctrl, new.ready_ctrl)
    finally:
        old.close()
        new.close()
