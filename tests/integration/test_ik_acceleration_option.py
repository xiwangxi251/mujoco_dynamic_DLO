"""The new decoder is opt-in, including archived, resumed and evaluated models."""
import json
import sys
import zipfile
import numpy as np
import pytest

from panda_cable_grasp.rl import train, evaluate
from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv


FIELD = 'ik_acceleration_constraints_enabled'


def saved_config(tmp_path, value):
    checkpoint = tmp_path/'model.zip'
    with zipfile.ZipFile(checkpoint, 'w') as z:
        z.writestr('data', json.dumps({'rl_interface_version': 'baseline_v6_task_space_vertical_down'}))
    values = {'ordinary_reward_profile': 'legacy', 'arm_acceleration_limits_enabled': True}
    if value != 'missing':
        values[FIELD] = value
    config = dict(robot='nero', action_mode='task_space_vertical_down',
        rl_interface_version='baseline_v6_task_space_vertical_down',
        controller_profile='enhanced6_bounded_dls_v1', table_execution_guard_enabled=True,
        table_finger_collision_filter_enabled=False, rl_config=values,
        eval_freq=0, eval_workers=0, ordinary_family_curriculum=False,
        rollout_ability_curriculum=False)
    path = tmp_path/'training_config.json'
    path.write_text(json.dumps(config))
    return checkpoint, path


@pytest.mark.parametrize('options', [[], ['--future-geometry'], ['--target-node-task']])
def test_fresh_default_off_keeps_existing_acceleration_on(monkeypatch, options):
    monkeypatch.setattr(sys, 'argv', ['train', *options])
    config = train.rl_config_from_args(train.parse_args())
    assert config.ik_acceleration_constraints_enabled is False
    assert config.arm_acceleration_limits_enabled is True


@pytest.mark.parametrize('saved', ['missing', False, True])
@pytest.mark.parametrize('override', [None, False, True])
@pytest.mark.parametrize('mode', ['reference', 'resume', 'evaluate'])
def test_serialized_restore_and_explicit_override(monkeypatch, tmp_path, saved, override, mode):
    checkpoint, reference = saved_config(tmp_path, saved)
    options = [] if override is None else [
        '--ik-acceleration-constraints' if override else '--no-ik-acceleration-constraints']
    if mode == 'evaluate':
        monkeypatch.setattr(sys, 'argv', ['evaluate', '--model', str(checkpoint), *options])
        config = evaluate.evaluation_rl_config(evaluate.parse_args())
    else:
        entry = ['--rl-config-file', str(reference)] if mode == 'reference' else ['--resume', str(checkpoint)]
        monkeypatch.setattr(sys, 'argv', ['train', *entry, *options])
        config = train.rl_config_from_args(train.parse_args())
    expected = (False if saved == 'missing' else saved) if override is None else override
    assert config.ik_acceleration_constraints_enabled is expected
    assert config.arm_acceleration_limits_enabled is True


@pytest.mark.parametrize('enabled', [False, True])
def test_fresh_cli_explicit_switch(monkeypatch, enabled):
    option = '--ik-acceleration-constraints' if enabled else '--no-ik-acceleration-constraints'
    monkeypatch.setattr(sys, 'argv', ['train', option])
    args = train.parse_args()
    assert train.rl_config_from_args(args).ik_acceleration_constraints_enabled is enabled


def test_default_off_uses_original_post_ik_acceleration_path():
    env = VerticalDownRLCableGraspEnv(robot='nero',
        controller_profile='enhanced6_bounded_dls_v1',
        scenario_names=('dev_static_x075_v1',),
        rl_config=RLConfig(arm_acceleration_limits_enabled=True))
    try:
        _, info = env.reset(seed=20260804)
        assert info[FIELD] is False
        base = env.base_env; base.data.time = 1.
        previous = base._previous_arm_command_velocity.copy()
        requested = env._convert_action(np.array([1., 0., 1., 1., -1.]))
        applied = base._limit_robot_action(requested)
        assert np.max(np.abs(applied[:7]-requested[:7])) > 1e-4
        assert base._last_motion_limit_flags['acceleration']
        assert np.all(abs(base._previous_arm_command_velocity-previous)
                      <= base._arm_acceleration_limits*.02+1e-9)
    finally:
        env.close()


@pytest.mark.parametrize('profile,acceleration,velocity', [
    ('legacy', True, True), ('enhanced6_bounded_dls_v1', False, True),
    ('enhanced6_bounded_dls_v1', True, False)])
def test_unsupported_execution_combination_rejected(profile, acceleration, velocity):
    with pytest.raises(ValueError, match='require enhanced6'):
        VerticalDownRLCableGraspEnv(robot='nero', controller_profile=profile,
            rl_config=RLConfig(arm_acceleration_limits_enabled=acceleration,
                              arm_velocity_limits_enabled=velocity,
                              ik_acceleration_constraints_enabled=True))


@pytest.mark.parametrize('value', [None, 1, 'true'])
def test_switch_requires_boolean(value):
    with pytest.raises(ValueError, match='must be boolean'):
        RLConfig(**{FIELD: value})
